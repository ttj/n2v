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
* The Star. Without the cut to the interval of a rule and without the joint
  bounds of products, both sets hold the same lines and errors, so their
  interval estimates agree up to rounding.

Products of two entries and the rest of the softmax are bounded by functions
of their own, which are tested at exact points and where the bound is attained.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn

import n2v
import n2v.sets.implicit_star as implicit
from n2v.errors import UnsupportedError
from n2v.nn import NeuralNetwork
from n2v.reachability.layers._band import _softmax_rest, _softmax_slopes
from n2v.reachability.registry import RULES
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import ImplicitStar, Star
from n2v.sets.structured_maps import DiagonalMap, GroupedMap, SelectMap, identity
from n2v.sets.implicit_star import product_rest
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
    monkeypatch.setattr(implicit, "_JOINT_PRODUCTS", False)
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


@pytest.mark.parametrize("left, right", [
    ((3, 4), (4, 2)), ((2, 3, 4), (4, 5)), ((3, 4), (2, 4, 5)), ((2, 3, 4), (2, 4, 5)), ((1, 3, 4), (2, 4, 5)),
    ((2, 1, 3, 4), (3, 4, 2)), ((1, 2, 3, 4), (1, 1, 4, 2)), ((2, 3, 4), (1, 4, 1)), ((3, 1, 1, 4), (2, 4, 4)),
])
def test_a_product_with_a_constant_is_that_of_numpy(left, right):
    """The matrix of the map, entry for entry: x is each unit vector in turn, on
    the left and on the right of the constant."""
    rng = np.random.default_rng(0)
    rule = RULES[("MatMul", ImplicitStar, "approx")]
    for position, (own, other) in enumerate(((left, right), (right, left))):
        n, W = int(np.prod(own)), rng.normal(size=other)
        product = (lambda x: x @ W) if position == 0 else (lambda x: W @ x)
        (out,) = rule(None, [ImplicitStar.from_box(-np.ones(n), np.ones(n))],
                      NodeInputs(operands=(W,), position=position, shapes=(own, other)), BAND)
        want = np.stack([product(unit.reshape(own)).ravel() for unit in np.eye(n)], axis=1)
        assert np.array_equal(out._step.terms[0][1].dense(), want)


def test_a_product_with_a_vector_or_a_wrong_shape_is_refused():
    rule, box = RULES[("MatMul", ImplicitStar, "approx")], ImplicitStar.from_box(-np.ones(6), np.ones(6))
    for W, shapes, error in ((np.ones(3), ((2, 3), (3,)), UnsupportedError), (np.ones((3, 2)), (), UnsupportedError),
                             (np.ones((2, 3)), ((2, 3), (2, 3)), ValueError),
                             (np.full((3, 2), np.nan), ((2, 3), (3, 2)), ValueError)):
        with pytest.raises(error):
            rule(None, [box], NodeInputs(operands=(W,), position=0, shapes=shapes), BAND)


def test_the_public_functions_take_it():
    """n2v.reach, the bounds of its result and check_support, as for any set."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(3, 6), nn.LayerNorm(6), nn.GELU(), nn.Linear(6, 2)).double().eval()
    lb, ub = np.array([0.1, -0.2, 0.3]), np.array([0.2, -0.1, 0.4])
    result = n2v.reach(net, ImplicitStar.from_box(lb, ub), "approx")
    with torch.no_grad():
        y = net(torch.from_numpy(np.random.default_rng(0).uniform(lb, ub, (500, 3)))).numpy()
    for low, high in (result.bounds(), result.estimate_bounds(), result[0].bounds(lp_solver="highs")):
        assert low.shape == high.shape == (2,)
        assert np.all(low <= y.min(0)) and np.all(y.max(0) <= high) and np.all(high - low < 2 * np.ptp(y, axis=0))
    assert n2v.check_support(net, set_type=ImplicitStar).supported
    assert not n2v.check_support(nn.Sequential(nn.Conv2d(1, 1, 3)), set_type=ImplicitStar).supported


def test_a_layer_without_a_rule_and_ranges_by_lp_are_refused():
    box = ImplicitStar.from_box(np.zeros(6), np.ones(6))
    with pytest.raises(UnsupportedError, match="LP"):
        _OPS["Tanh"][0](box, RuleOptions(smooth_method='band', ranges='lp'))
    with pytest.raises((UnsupportedError, NotImplementedError)):
        NeuralNetwork(nn.Sequential(nn.MaxPool1d(2))).reach(box, method='approx')


# --------------------------------------------------------------------------- #
# Products                                                                      #
# --------------------------------------------------------------------------- #
def _exact_values(s, e, known=None):
    """The entries of a set for the values e(step) of its errors, as fractions."""
    known = {} if known is None else known
    step = s._step if isinstance(s, ImplicitStar) else s
    if step.number not in known:
        value = _fractions(step.constant) + _fractions(step.error) * e(step)
        for source, W in step.terms:
            part = _fractions(W.dense()) @ _exact_values(source, e, known)
            value = value + (part if step.kept is None else np.where(step.kept, part, Fraction(0)))
        known[step.number] = value
    return known[step.number]


def _signs(rng):
    """Values of the errors: the ends of all, or sixteenths."""
    values, ends = {}, rng.random() < 0.7

    def e(step):
        if step.number not in values:
            v = rng.choice([-16, 16], step.dim) if ends else rng.integers(-16, 17, step.dim)
            values[step.number] = np.array([Fraction(int(n), 16) for n in v], dtype=object)
        return values[step.number]
    return e


def _with_ranges(s, shift):
    """A number near the middle of every entry and a bound of the distance from it."""
    low, high = s.ranges()
    q = 0.5 * low + 0.5 * high + shift * (high - low)
    return q, np.nextafter(np.maximum(high - q, q - low), np.inf)


@pytest.mark.parametrize("off", [0.0, 0.01])
@pytest.mark.parametrize("half", [0.0, 1e-9, 1e-3, 1.0])
@pytest.mark.parametrize("I, J, K", [(1, 1, 1), (2, 3, 2), (2, 1, 10), (1, 2, 40)])
def test_a_product_holds_its_exact_values(I, J, K, half, off):
    """Two random sets over one box, and sums of products of their entries
    around numbers beside the middle. 40 terms are left to the ellipsoids alone."""
    for seed in range(6):
        rng = np.random.default_rng([seed, K])
        center = rng.normal(size=6)
        box = ImplicitStar.from_box(center - half, center + half)
        a, b = (box.affine_map(rng.normal(size=(6, 6)), rng.normal(size=6)) for _ in range(2))
        low, high = (np.asarray(end) for end in a.ranges())
        a = a.within_band(0.2 * (high - low), low - (high - low), high + (high - low)).affine_map(rng.normal(size=(12, 6)))
        # Entries of very different size: a bound of one product that is used for another shows.
        b = b.plus(a.selected(np.arange(6))).affine_map(rng.normal(size=(12, 6)) * 10.0 ** rng.integers(-4, 5, (12, 1)))
        (q, r), (k, s) = _with_ranges(a, off * rng.normal(size=12)), _with_ranges(b, off * rng.normal(size=12))
        L, R = rng.integers(0, 12, (3, I, K)), rng.integers(0, 12, (3, J, K))
        least, most = product_rest(a, q, r, b, k, s, L, R)
        assert least.shape == (3, I, J)
        for _ in range(12):
            e, known = _signs(rng), {}
            x, y = (_exact_values(v, e, known) - _fractions(m) for v, m in ((a, q), (b, k)))
            exact = np.einsum('cik,cjk->cij', x[L], y[R])
            assert np.all(_fractions(least) <= exact) and np.all(exact <= _fractions(most))


@pytest.mark.parametrize("K", [1, 3, 10, 40])
@pytest.mark.parametrize("half", [0.0, 0.01])
def test_a_product_around_a_point_beside_the_set(half, K):
    """x is near 1 and y near 3, q = 1/2 and k = 11/4. For half = 0 nothing
    varies, and the distances 1/2 and 1/4 are the whole deviations."""
    x = ImplicitStar.from_box([1.0 - half, 3.0 - half], [1.0 + half, 3.0 + half])
    q = np.array([0.5, 2.75])
    r = np.array([0.5, 0.25]) + 1.0001 * half
    zero, one = np.zeros((1, 1, K), dtype=int), np.ones((1, 1, K), dtype=int)
    for L, R in ((zero, one), (one, zero)):
        (((low,),),), (((high,),),) = product_rest(x, q, r, x, q, r, L, R)
        assert low <= K * (0.5 - half) * (0.25 - half) and high >= K * (0.5 + half) * (0.25 + half)
        assert high <= 1.01 * K * r[0] * r[1]


@pytest.mark.parametrize("K", [1, 40])
def test_a_product_of_entries_that_are_rounding_only(K):
    """z_1 w_1 - z_2 w_2 is about 2^-30, and the pass computes it from numbers
    of size 1. The entry is one point, and its distance from the computed
    middle is the rounding of products that cancel."""
    rng = np.random.default_rng(0)
    seen = 0
    for _ in range(40):
        z = rng.uniform(1.0, 2.0, 2)
        s = ImplicitStar.from_box(z, z).affine_map(np.array([[z[1] * (1.0 + 2.0 ** -30), -z[0]]]))
        q, r = _with_ranges(s, 0.0)
        at = np.zeros((1, 1, K), dtype=int)
        low, high = product_rest(s, q, r, s, q, r, at, at)
        exact = K * (Fraction(z[0]) * Fraction(z[1] * (1.0 + 2.0 ** -30)) - Fraction(z[0]) * Fraction(z[1]) - Fraction(q[0])) ** 2
        assert Fraction(low[0, 0, 0]) <= exact <= Fraction(high[0, 0, 0])
        seen += exact > Fraction(1, 10 ** 36)
    assert seen > 10


@pytest.mark.parametrize("K", [1, 10, 40])
@pytest.mark.parametrize("sizes", [(-160, -160), (-160, 150), (-310, 0), (-310, -310), (100, 100), (150, 150), (-200, 100)])
def test_a_product_of_very_small_or_large_entries(sizes, K):
    """Ranges whose inverses, squares or products leave the range of float64,
    also beside entries of size 1 in the same sum."""
    for seed in range(4):
        rng = np.random.default_rng([seed, K])
        box = ImplicitStar.from_box(-np.ones(4), np.ones(4))
        scales = [np.where(rng.random(8) < 0.7, 10.0 ** size, 1.0) for size in sizes]
        a, b = (box.affine_map(scale[:, None] * rng.normal(size=(8, 4))) for scale in scales)
        (q, r), (k, s) = _with_ranges(a, 0.0), _with_ranges(b, 0.0)
        L, R = rng.integers(0, 8, (3, 2, K)), rng.integers(0, 8, (3, 2, K))
        least, most = product_rest(a, q, r, b, k, s, L, R)
        assert not np.any(np.isnan(least)) and not np.any(np.isnan(most))
        for _ in range(8):
            e, known = _signs(rng), {}
            x, y = (_exact_values(v, e, known) - _fractions(m) for v, m in ((a, q), (b, k)))
            exact = np.einsum('cik,cjk->cij', x[L], y[R])
            for bound, value, sign in ((least, exact, 1), (most, exact, -1)):
                for p, v in zip(bound.ravel(), value.ravel()):
                    assert np.isinf(p) or sign * Fraction(float(p)) <= sign * v


@pytest.mark.parametrize("K", [1, 3, 10, 40])
def test_a_product_reaches_its_bounds(K):
    """x y for y = x, y = -x, y = 3 x, and x, y of different variables. The
    ends of the exact range are attained, and the bounds pass them by rounding only."""
    c, h = np.array([0.7, -0.3]), np.array([0.3, 0.1])
    x = ImplicitStar.from_box(c - h, c + h)
    q, r = _with_ranges(x, 0.0)
    L, R, one = np.zeros((1, 1, K), dtype=int), np.ones((1, 1, K), dtype=int), K * Fraction(r[0]) ** 2
    for factor in (1.0, -1.0, 3.0):
        y = x.mapped(DiagonalMap(np.full(2, factor)))
        low, high = product_rest(x, q, r, y, factor * q, abs(factor) * r, L, L)
        least, most = sorted([Fraction(0), Fraction(factor) * one])
        room = Fraction(1, 10 ** 12)
        assert least - room <= Fraction(low[0, 0, 0]) or K > implicit._PAIRS_UP_TO
        assert Fraction(high[0, 0, 0]) <= most + room or K > implicit._PAIRS_UP_TO
        assert Fraction(low[0, 0, 0]) <= least * (1 - room / 10 ** 3) and Fraction(high[0, 0, 0]) >= most * (1 - room / 10 ** 3)
    low, high = product_rest(x, q, r, x, q, r, L, R)
    end = K * Fraction(r[0]) * Fraction(r[1])
    assert -end * (1 + room) <= Fraction(low[0, 0, 0]) <= -end * (1 - room / 10 ** 3)
    assert end * (1 - room / 10 ** 3) <= Fraction(high[0, 0, 0]) <= end * (1 + room)


def test_products_of_unrelated_vectors_gain_with_their_length():
    """The sum of r s grows like K. The two bounds together are below half of
    it for K = 10 and below a third for K = 40, on dense random coefficients."""
    rng = np.random.default_rng(0)
    box = ImplicitStar.from_box(-np.ones(100), np.ones(100))
    for K, share in ((1, 0.6), (10, 0.55), (40, 0.35)):
        a, b = (box.affine_map(rng.normal(size=(K, 100))) for _ in range(2))
        (q, r), (k, s) = _with_ranges(a, 0.0), _with_ranges(b, 0.0)
        at = np.arange(K).reshape(1, 1, K)
        low, high = product_rest(a, q, r, b, k, s, at, at)
        assert max(-low[0, 0, 0], high[0, 0, 0]) < share * (r @ s)


# --------------------------------------------------------------------------- #
# The second-order rest of the softmax                                          #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n", [2, 3, 7])
@pytest.mark.parametrize("size", [1e-6, 1e-2, 1.0, 6.0])
def test_the_rest_of_the_softmax(n, size):
    """A(c + t) - A(c) - J(c) t with 60 digits at corners and other points of
    the box, for logits near each other and for one that is far above. At small
    sizes the bound is at most 4 times what the corners reach. (Not for two
    classes: near p = 1/2 the two parts of the rest cancel, which the bound
    does not use.)"""
    for seed in range(8):
        rng = np.random.default_rng([seed, n])
        c = rng.normal(size=n) + 8.0 * (seed % 2) * (np.arange(n) == 1)
        h = size * rng.uniform(0.0, 1.0, n)
        x = _fractions(c)

        def value(t):
            z = [MP.mpf(v.numerator) / MP.mpf(v.denominator) for v in x + t]
            top = max(z)
            powers = [MP.exp(v - top) for v in z]
            return np.array([p / sum(powers) for p in powers], dtype=object)
        at_c = value(np.full(n, Fraction(0)))
        ends = [value(_fractions(np.where(np.arange(n) == i, s, -s) * h)) for i in range(n) for s in (1.0, -1.0)]
        al = np.array([[float(ends[2 * i + 1][i]) for i in range(n)]]) * (1 - 1e-15)
        au = np.array([[float(ends[2 * i][i]) for i in range(n)]]) * (1 + 1e-15)
        least, most = _softmax_rest(al, au, h[None])
        reached = np.zeros(n)
        for _ in range(40):
            t = _fractions(h) * np.array([Fraction(int(v), 8) for v in (
                rng.choice([-8, 8], n) if rng.random() < 0.7 else rng.integers(-8, 9, n))], dtype=object)
            step = np.array([MP.mpf(v.numerator) / MP.mpf(v.denominator) for v in t], dtype=object)
            rest = value(t) - at_c - at_c * (step - at_c @ step)
            assert all(MP.mpf(p) <= v <= MP.mpf(q) for p, v, q in zip(least[0], rest, most[0]))
            reached = np.maximum(reached, np.abs(rest.astype(float)))
        if size <= 1e-2 and seed % 2 == 0 and n > 2:
            assert np.all(0.5 * (most - least)[0] <= 4.0 * reached)


@pytest.mark.parametrize("size", [1e-3, 0.1, 0.5, 1.5])
def test_the_softmax_keeps_its_own_slope(size):
    """y - J(c) x over the box: where the rule expands around c, the bounds are
    those of the rest alone, and a slope other than J(c) leaves them."""
    for seed in range(12):
        rng = np.random.default_rng(seed)
        c, h = rng.normal(size=6), size * rng.uniform(0.2, 1.0, 6)
        box = ImplicitStar.from_box(c - h, c + h)
        (out,) = _OPS["Softmax"][0](box, BAND)
        p = np.exp(c.reshape(2, 3))
        p = p / p.sum(axis=1, keepdims=True)
        J = np.zeros((6, 6))
        for g in range(2):
            J[3 * g:3 * g + 3, 3 * g:3 * g + 3] = np.diag(p[g]) - np.outer(p[g], p[g])
        if size == 1e-3:            # a slope that is off by the size of the box would hide in the rest
            assert np.max(np.abs(out._step.terms[0][1].dense() - J)) < 1e-14
        C = np.hstack([-J, np.eye(6)])
        low, high = ImplicitStar.stacked([box, out]).function_bounds(C)
        for t in np.vstack([rng.choice([0, 8], (16, 6)), rng.integers(0, 9, (6, 6))]):
            x = [Fraction(a) + Fraction(int(w), 8) * (Fraction(b) - Fraction(a)) for a, b, w in zip(c - h, c + h, t)]
            values = _fractions(C) @ np.array(x + _exact_y(_OPS["Softmax"][1], x), dtype=object)
            assert all(Fraction(a) <= v <= Fraction(b) for a, v, b in zip(low, values, high))


def test_the_slopes_of_the_softmax_at_a_point():
    p = np.array([[0.2, 0.5, 0.3]])
    M, D = _softmax_slopes(p, p)
    exact = np.diag(p[0]) - np.outer(p[0], p[0])
    assert np.all(np.abs(M[0] - exact) <= 1e-16) and np.max(D) <= 1e-16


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
    # Not wider, up to 1e-5: another range of an entry gives it other lines, so this is no guarantee for each entry.
    room = 1e-5 * (hi - lo)
    assert np.all(low >= lo - room) and np.all(high <= hi + room)
    monkeypatch.setattr(implicit, "_CUT_TO_INTERVAL", False)
    monkeypatch.setattr(implicit, "_JOINT_PRODUCTS", False)
    (plain,) = net.reach(ImplicitStar.from_box(l, u), method='approx')
    assert np.allclose(plain.ranges(), (lo, hi), rtol=1e-9, atol=1e-10)
