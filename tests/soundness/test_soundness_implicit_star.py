"""Soundness and precision of ImplicitStar (`n2v/sets/implicit_star.py`), the
star that stores its layers and computes bounds by going back through them.

Three oracles:

* The set itself. By its definition every entry of a step is
  sum_j W x_j + b + r e with |e| <= 1. The largest value of a linear function
  over that set is computed here with fractions, without any rounding, and must
  lie below the bound. The random sets cover zero input width, where nothing
  but rounding is left, joins of branches, and coefficients that cancel.
* The layers. For exact points x of the box the exact output y is computed with
  60 digits, and linear functions of the pair (x, y) must keep their bounds.
* The Star. Without the cut to the interval of a rule, both sets hold the same
  lines and errors, so their interval estimates agree up to rounding.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn

import n2v.sets.implicit_star as implicit
from n2v.errors import UnsupportedError
from n2v.nn import NeuralNetwork
from n2v.reachability.registry import RULES
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import ImplicitStar, Star
from n2v.sets._structured_maps import DiagonalMap, GroupedMap, SelectMap, identity
from n2v.utils.ns_certificate import _gamma
from tests.cell_support import replay_onnx
from tests.soundness.test_soundness_band import MP, _INPUTS, _OPS, _star

BAND = RuleOptions(smooth_method='band')
_BOXES = [name for name, (_, _, row) in _INPUTS.items() if row is None]


def _exact_y(f, x):
    """f(x) with 60 digits, as fractions of any size: far out GELU is 1e-206."""
    values = f([MP.mpf(v.numerator) / MP.mpf(v.denominator) for v in x])
    parts = [v._mpf_ for v in values]                   # sign, mantissa >= 0, exponent, bits
    return [(-1) ** int(sign) * Fraction(int(man)) * Fraction(2) ** int(exp) for sign, man, exp, _ in parts]


def _fractions(M):
    return np.vectorize(Fraction, otypes=[object])(np.asarray(M, dtype=np.float64))


# --------------------------------------------------------------------------- #
# The maps                                                                      #
# --------------------------------------------------------------------------- #
def _maps(rng):
    matrices = rng.normal(size=(3, 2, 4)) * 10.0 ** rng.integers(-3, 4, (3, 1, 1))
    places = rng.permutation(14)[:12].reshape(3, 2, 2)
    return {
        "identity": identity(6),
        "signs": DiagonalMap(rng.choice([-1.0, 0.0, 1.0], 6)),
        "diagonal": DiagonalMap(rng.normal(size=6)),
        "permutation": SelectMap(rng.permutation(6), 6),
        "selection": SelectMap([4, 1, 4, 4, 0], 6),
        "selection into places": SelectMap([2, 5, 2], 6, [3, 0, 6], 8),
        "one matrix, copies": GroupedMap(rng.normal(size=(1, 3, 5)), copies=4),
        "matrices": GroupedMap(matrices),
        "matrices, copies": GroupedMap(matrices, copies=2),
        "groups": GroupedMap(matrices, places, rng.integers(0, 9, (3, 2, 4)) % 3 * 4 + np.arange(4), shape=(14, 12)),
    }


@pytest.mark.parametrize("name", list(_maps(np.random.default_rng(0))))
def test_a_map_is_its_matrix_up_to_the_stated_rounding(name):
    """back(G) is G W with an error of at most gamma(back_terms) |G| |W| in
    exact arithmetic, and absolute(v) is |W| v in the same way."""
    rng = np.random.default_rng(1)
    for _ in range(5):
        W = _maps(rng)[name]
        G = rng.normal(size=(3, W.shape[0])) * 10.0 ** rng.integers(-5, 6, (3, W.shape[0]))
        v = np.abs(rng.normal(size=W.shape[1]))
        dense, g, x = _fractions(W.dense()), _fractions(G), _fractions(v)
        assert dense.shape == W.shape and W.back(G).shape == (3, W.shape[1])
        for computed, exact, size, terms in (
                (W.back(G), g @ dense, abs(g) @ abs(dense), W.back_terms),
                (W.absolute(v), abs(dense) @ x, abs(dense) @ x, W.forward_terms)):
            room = Fraction(float(_gamma(terms))) if terms else Fraction(0)
            assert np.all(abs(_fractions(computed) - exact) <= room * size)


def test_maps_that_name_an_entry_twice_are_refused():
    with pytest.raises(ValueError, match="two groups"):
        GroupedMap(np.ones((2, 1, 2)), rows=np.zeros((2, 1, 1), dtype=int))
    with pytest.raises(ValueError, match="twice"):
        GroupedMap(np.ones((1, 1, 2)), columns=np.array([[[3, 3]]]), shape=(1, 4))
    with pytest.raises(ValueError, match="place of its own"):
        SelectMap([0, 1], 3, [2, 2], 4)
    with pytest.raises(ValueError, match="shape"):
        ImplicitStar.from_box(np.zeros(3), np.ones(3)).mapped(identity(4))


# --------------------------------------------------------------------------- #
# The set                                                                       #
# --------------------------------------------------------------------------- #
def _exact_bounds(s, G):
    """The least and the largest value of G x over the set, as fractions."""
    low, high = [], []
    for row in _fractions(G):
        center, spread, waiting = Fraction(0), Fraction(0), {s._step.number: (s._step, row)}
        while waiting:
            step, g = waiting.pop(max(waiting))
            center += g @ _fractions(step.constant)
            spread += abs(g) @ _fractions(step.error)
            if step.kept is not None:
                g = np.where(step.kept, g, Fraction(0))
            for source, W in step.terms:
                back = g @ _fractions(W.dense())
                waiting[source.number] = (source, back + waiting[source.number][1] if source.number in waiting else back)
        low.append(center - spread)
        high.append(center + spread)
    return low, high


def _random_set(rng, half, kinds=8):
    """Six entries after nine random steps on a box of the half width `half`,
    with a sum over two branches now and then. With 7 kinds no step has an
    interval of its own."""
    center = rng.normal(size=6) * 10.0 ** rng.integers(-2, 3, 6)
    sets = [ImplicitStar.from_box(center - half, center + half)]
    for _ in range(9):
        s, kind = sets[-1], rng.integers(kinds)
        if kind <= 1:
            s = s.affine_map(rng.normal(size=(6, 6)), rng.normal(size=6))
        elif kind == 2:
            s = s.mapped(DiagonalMap(rng.normal(size=6)), rng.normal(size=6))
        elif kind == 3:
            s = s.mapped(GroupedMap(rng.normal(size=(2, 2, 3)), rng.permutation(6)[:4].reshape(2, 1, 2),
                                    np.array([[rng.permutation(6)[:3]] for _ in range(2)]), shape=(6, 6)), rng.normal(size=6))
        elif kind == 4:
            s = s.plus(sets[rng.integers(len(sets))], rng.choice([-1.0, 1.0]))
        elif kind == 5:
            s = ImplicitStar.stacked([s, sets[rng.integers(len(sets))]]).selected(rng.integers(0, 12, 6))
        elif kind == 6:
            f, t = rng.normal(size=(2, 6))
            s = s.scaled(f, t, np.abs(f) * half, np.abs(t) * half)
        else:
            low, high = (np.asarray(end) for end in s.ranges())
            error = rng.choice([0.0, 0.1, 2.0], 6) * (high - low)
            s = s.within_band(error, low - 0.5 * half, high + 0.5 * half)
        sets.append(s)
    return sets[-1]


def _check(s, G):
    """How many of the bounds of G x do not hold, and the largest excess over
    the exact ones relative to the largest number in any step."""
    low, high = s.function_bounds(G)
    least, most = _exact_bounds(s, G)
    steps, waiting = {}, [s._step]
    while waiting:
        step = waiting.pop()
        steps[step.number] = np.max(step.size)
        waiting += [source for source, _ in step.terms if source.number not in steps]
    size = np.abs(G).sum(axis=1) * max(steps.values()) + 1e-300
    count = sum((Fraction(a) > p) + (Fraction(b) < q) for a, b, p, q in zip(low, high, least, most))
    return count, max(max(float(Fraction(b) - q), float(p - Fraction(a))) / z
                      for a, b, p, q, z in zip(low, high, least, most, size))


def _random_sets(half):
    for seed in range(40):
        rng = np.random.default_rng(seed)
        yield _random_set(rng, half), np.vstack([np.eye(6)[:2], rng.normal(size=(2, 6))])


def _many_branches():
    """One entry read 60 times, with coefficients that nearly cancel: their
    sum is rounded 59 times, and nothing else is."""
    rng = np.random.default_rng(0)
    for _ in range(5):
        G = rng.normal(size=(1, 60))
        G[0, -1] = -np.sum(G[0, :-1])
        yield ImplicitStar.stacked([ImplicitStar.from_box([1.1], [1.1])] * 60), G


def _many_shifts():
    """200 shifts and then 1. The pass starts at the end, with 1, and every
    shift is lost when it is added."""
    s = ImplicitStar.from_box([0.0], [0.0])
    for shift in [0.9 * 2.0 ** -53] * 200 + [1.0]:
        s = s.mapped(identity(1), np.array([shift]))
    yield s, np.ones((1, 1))


def _long_sums():
    """The sum of 3000 entries around 0 with their widths: no center, and a
    spread that is off by many units in the last place."""
    rng = np.random.default_rng(0)
    half = rng.uniform(0.1, 1.0, 3000)
    yield ImplicitStar.from_box(-half, half), rng.normal(size=(20, 3000))


@pytest.mark.parametrize("half", [0.0, 1e-9, 1e-3, 1.0])
def test_the_bounds_hold_the_exact_set(half):
    found = [_check(*given) for given in _random_sets(half)]
    assert sum(count for count, _ in found) == 0
    assert max(excess for _, excess in found) < 1e-9


@pytest.mark.parametrize("sets", [_many_branches, _many_shifts, _long_sums])
def test_sums_over_many_steps_keep_their_rounding(sets):
    for given in sets():
        count, excess = _check(*given)
        assert count == 0 and excess < 1e-12


@pytest.mark.parametrize("name, sets", [("_gamma", lambda: _random_sets(0.0)), ("_U", _many_branches),
                                        ("_U", _many_shifts)], ids=["maps", "branches", "shifts"])
def test_the_exact_set_shows_a_missing_rounding_term(name, sets, monkeypatch):
    """Without the rounding of the maps (_gamma), or that of the sums of
    coefficients and of centers (_U), the sets above fail."""
    monkeypatch.setattr(implicit, name, 0.0 if name == "_U" else lambda n: 0.0)
    assert sum(_check(*given)[0] for given in sets()) > 0


@pytest.mark.parametrize("half", [0.0, 1e-3, 1.0])
def test_the_size_of_a_step_holds_its_values(half):
    """The size enters the rounding of every map that reads the step. Sets
    with an interval of a rule are left out: their sizes use it, and the exact
    set does not know it. The input box has one as well, its own ends, which
    middle and half width pass by a unit in the last place: hence 2^-50."""
    for seed in range(8):
        s = _random_set(np.random.default_rng(seed), half, kinds=7)
        waiting, seen = [s._step], set()
        while waiting:
            step = waiting.pop()
            if step.number in seen:
                continue
            seen.add(step.number)
            waiting += [source for source, _ in step.terms]
            least, most = _exact_bounds(ImplicitStar(step), np.eye(6)[:3] if step.dim == 6 else np.eye(step.dim)[-3:])
            size = step.size[:3] if step.dim == 6 else step.size[-3:]
            assert all(max(-p, q) <= Fraction(v) * (1 + Fraction(1, 2 ** 50)) for p, q, v in zip(least, most, size))


def test_a_factor_and_an_offset_that_are_not_known_exactly():
    """s x + t for every s and t within their errors, at the ends of both."""
    rng = np.random.default_rng(5)
    for _ in range(20):
        c, f, t = rng.normal(size=(3, 6))
        h, df, dt = np.abs(rng.normal(size=(3, 6))) * 0.1
        low, high = ImplicitStar.from_box(c - h, c + h).scaled(f, t, df, dt).ranges()
        for a in (-1, 1):
            for b in (-1, 1):
                for x in (c - h, c + h):
                    y = (_fractions(f) + a * _fractions(df)) * _fractions(x) + _fractions(t) + b * _fractions(dt)
                    assert np.all(_fractions(low) <= y) and np.all(y <= _fractions(high))


def test_what_cancels_costs_only_rounding():
    """x - x, and M x - M x over two branches: the bounds are about the rounding
    of the numbers, although the box is wide."""
    rng = np.random.default_rng(3)
    s = ImplicitStar.from_box(-np.ones(6), np.ones(6))
    M = rng.normal(size=(6, 6))
    for zero in (s.plus(s, -1.0), s.affine_map(M).plus(s.affine_map(M), -1.0)):
        low, high = zero.ranges()
        assert np.all(low <= 0.0) and np.all(high >= 0.0) and np.max(high - low) < 1e-13


def test_a_box_that_is_none_is_refused():
    for lb, ub in (([0.0], [np.inf]), ([1.0], [0.0]), ([0.0, 0.0], [1.0]), ([np.nan], [1.0])):
        with pytest.raises(ValueError):
            ImplicitStar.from_box(lb, ub)


# --------------------------------------------------------------------------- #
# The layers                                                                    #
# --------------------------------------------------------------------------- #
def _reached(op, given):
    """The box and the image under a layer, and the exact ends of the box."""
    center, half, _ = _INPUTS[given]
    box = ImplicitStar.from_box(center - half, center + half)
    (out,) = _OPS[op][0](box, BAND)
    return box, out, center - half, center + half


@pytest.mark.parametrize("given", _BOXES)
@pytest.mark.parametrize("op", list(_OPS))
def test_a_layer_holds_every_input_with_its_output(op, given):
    """Every entry of y, and linear functions of x and y together: a set that
    lost the tie between the two, or has it with a wrong sign, fails there."""
    box, out, l, u = _reached(op, given)
    rng = np.random.default_rng(0)
    C = np.vstack([np.eye(6 + out.dim), rng.normal(size=(20, 6 + out.dim))])
    low, high = ImplicitStar.stacked([box, out]).function_bounds(C)
    least, most = out.ranges()
    T = np.vstack([np.zeros((1, 6)), np.ones((1, 6)), rng.integers(0, 2, (10, 6)), rng.integers(0, 9, (10, 6)) / 8.0])
    for t in T:
        x = [Fraction(a) + Fraction(w) * (Fraction(b) - Fraction(a)) for a, b, w in zip(l, u, t)]
        y = _exact_y(_OPS[op][1], x)
        assert all(Fraction(a) <= v <= Fraction(b) for a, v, b in zip(least, y, most))
        values = _fractions(C) @ np.array(x + y, dtype=object)
        assert all(Fraction(a) <= v <= Fraction(b) for a, v, b in zip(low, values, high)), (op, given)


@pytest.mark.parametrize("given", [name for name in _BOXES if name != "a point"])
@pytest.mark.parametrize("op", list(_OPS))
def test_the_bounds_are_the_estimate_of_the_star(op, given, monkeypatch):
    """The same lines and errors as in the Star, read back instead of
    multiplied out, so they are never wider. They may be narrower by the
    rounding that the Star carries. With the cut to the interval of the rule
    they are never wider either."""
    center, half, _ = _INPUTS[given]
    (star,) = _OPS[op][0](_star(center, half, None), BAND)
    lo, hi = (np.ravel(end) for end in star.estimate_bounds())
    cut_low, cut_high = _reached(op, given)[1].ranges()
    monkeypatch.setattr(implicit, "_CUT_TO_INTERVAL", False)
    low, high = _reached(op, given)[1].ranges()
    size = 1.0 + np.abs(lo) + np.abs(hi)
    less, more = 1e-9 * (hi - lo) + 1e-11 * size, 1e-13 * size
    assert np.all(low >= lo - more) and np.all(high <= hi + more)
    assert np.all(low <= lo + less) and np.all(high >= hi - less)
    assert np.all(cut_low >= lo - more) and np.all(cut_high <= hi + more)


@pytest.mark.parametrize("given", _BOXES)
def test_relu(given):
    center, half, _ = _INPUTS[given]
    box = ImplicitStar.from_box(center - half, center + half)
    (out,) = RULES[('ReLU', ImplicitStar, 'approx')](nn.ReLU(), [box], NodeInputs(shapes=((6,),)), BAND)
    C = np.vstack([np.eye(12), np.random.default_rng(0).normal(size=(20, 12))])
    low, high = ImplicitStar.stacked([box, out]).function_bounds(C)
    for t in np.random.default_rng(1).integers(0, 5, (30, 6)) / 4.0:
        x = [Fraction(a) + Fraction(w) * (Fraction(b) - Fraction(a)) for a, b, w in zip(center - half, center + half, t)]
        values = _fractions(C) @ np.array(x + [max(v, Fraction(0)) for v in x], dtype=object)
        assert all(Fraction(a) <= v <= Fraction(b) for a, v, b in zip(low, values, high))


def test_a_layer_without_a_rule_and_ranges_by_lp_are_refused():
    box = ImplicitStar.from_box(np.zeros(6), np.ones(6))
    with pytest.raises(UnsupportedError, match="LP"):
        _OPS["Tanh"][0](box, RuleOptions(smooth_method='band', ranges='lp'))
    with pytest.raises((UnsupportedError, NotImplementedError)):
        NeuralNetwork(nn.Sequential(nn.MaxPool1d(2))).reach(box, method='approx')


# --------------------------------------------------------------------------- #
# A transformer                                                                 #
# --------------------------------------------------------------------------- #
class _Block(nn.Module):
    """Attention with two heads and a GELU layer, both with a residual sum and a norm."""

    def __init__(self, d=8):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.first, self.last, self.up, self.down = nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.Linear(2 * d, d)

    def forward(self, x):
        q, k, v = (m(x).reshape(1, 3, 2, 4).transpose(1, 2) for m in (self.q, self.k, self.v))
        a = torch.softmax(q @ k.transpose(2, 3) / 2.0, -1) @ v
        x = self.first(x + self.o(a.transpose(1, 2).reshape(1, 3, 8)))
        return self.last(x + self.down(nn.functional.gelu(self.up(x))))


@pytest.fixture(scope="module")
def transformer(tmp_path_factory):
    torch.manual_seed(0)
    model, path = nn.Sequential(_Block(), _Block()).eval(), tmp_path_factory.mktemp("t") / "m.onnx"
    x = torch.randn(1, 3, 8)
    torch.onnx.export(model, (x,), str(path), opset_version=17, dynamo=False)
    onnx.checker.check_model(str(path))
    return NeuralNetwork.from_onnx(str(path)), path, x.numpy().astype(np.float64).ravel()


@pytest.mark.parametrize("eps", [1e-4, 1e-2, 0.1])
def test_a_transformer(transformer, eps, monkeypatch):
    """Outputs of onnxruntime at points of the box lie inside (they carry
    float32 rounding, about 1e-6), and the bounds are those of the Star."""
    net, path, c = transformer
    l, u = c - eps, c + eps
    (cut,) = net.reach(ImplicitStar.from_box(l, u), method='approx')
    low, high = cut.ranges()
    rng = np.random.default_rng(0)
    points = np.vstack([l, u, c, np.where(rng.random((60, c.size)) < 0.5, l, u), rng.uniform(l, u, (20, c.size))])
    y = np.asarray(replay_onnx(path, points, (1, 3, 8))).reshape(len(points), -1)
    assert np.all(y >= low - 2e-5) and np.all(y <= high + 2e-5)
    (star,) = net.reach(Star.from_bounds(l.reshape(-1, 1), u.reshape(-1, 1)), method='approx', smooth_method='band')
    lo, hi = (np.ravel(end) for end in star.estimate_bounds())
    assert np.all(low >= lo - 1e-9) and np.all(high <= hi + 1e-9)
    monkeypatch.setattr(implicit, "_CUT_TO_INTERVAL", False)
    (plain,) = net.reach(ImplicitStar.from_box(l, u), method='approx')
    assert np.allclose(plain.ranges(), (lo, hi), rtol=1e-9, atol=1e-10)
