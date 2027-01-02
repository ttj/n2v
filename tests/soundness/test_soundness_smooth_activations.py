"""Exp, Log, Softplus, LogSigmoid, ELU, CELU, SELU, Mish, HardSigmoid, HardSwish
and Softsign: the reach set of one entry holds the graph of the function.

The method is that of test_soundness_curves.py: a proof in rationals for every
point of a range, with the function enclosed by mpmath intervals at 100 bits. A
function that is defined by cases is proved case by case. Softplus is one: torch
switches to the identity where beta x is above the threshold, and the set has to
hold the formula up to there and the identity from there on.

ELU, CELU, SELU and Softplus are also run with settings that are no number of
their type, and with thresholds that are so small that the jump is visible.
"""

import math
from fractions import Fraction

import mpmath
import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, helper
from onnx2torch.node_converters.activations import OnnxHardSigmoid
from onnx2torch.node_converters.functions import OnnxFunction

import n2v
from n2v.errors import UnsupportedError
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.reachability.layers._exp_log import exp_bounds, expm1_bounds, log1p_bounds, log_bounds
from n2v.reachability.layers.elu import _celu, _elu_of, _selu
from n2v.reachability.layers.exp import EXP
from n2v.reachability.layers.hard_sigmoid import HARD_SWISH
from n2v.reachability.layers.log import LOG
from n2v.reachability.layers.mish import MISH
from n2v.reachability.layers.silu import SILU
from n2v.reachability.layers.softplus import LOG_SIGMOID, _softplus
from n2v.reachability.layers.softsign import SOFTSIGN
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, ImplicitStar, Star, Zono
from tests._oracles import interval_proof as proof
from tests.contracts.test_smooth_rounding import _input, _with_its_input
from tests.soundness.test_soundness_curves import BOXES, _ends, _increasing, _sigmoid, _unproved

IV = proof.IV
KINDS = ("Star", "Zono", "Box")


# --------------------------------------------------------------------------- #
# The functions in interval arithmetic                                          #
# --------------------------------------------------------------------------- #
def _curve(f, slope):
    stage = proof.chain(proof.smooth(f, slope))
    return stage, proof.graph(stage)


def _line(slope, offset=0):
    stage = proof.chain(proof.linear([[slope]], [offset]))
    return stage, proof.graph(stage)


def _cases(*cases):
    """The proofs that cover a range: cases (enclosure, where it ends)."""
    def pieces(low, high):
        found, start = [], None
        for enclosure, end in cases:
            a = low if start is None else max(low, start)
            b = high if end is None else min(high, end)
            if a <= b:
                found.append((enclosure, a, b))
            start = end
        return found
    return pieces


def _mish_denominator(t):
    return (1 + IV.exp(t)) ** 2 + 1


def _mish(t):
    """Far below 0, 1 - 2 / D loses the digits of w = exp(t), and (w^2 + 2 w) / D keeps them."""
    w, D = IV.exp(t), _mish_denominator(t)
    return t * (1 - 2 / D if t.b > -10 else w * (w + 2) / D)


def _mish_slope(t):
    w, D = IV.exp(t), _mish_denominator(t)
    return 1 - 2 / D + 4 * t * w * (w + 1) / D ** 2


def _exact(value):
    """A float64 number as an interval."""
    return IV.mpf(float(value))


def _log_of_1_plus_exp_at(t):
    """log(1 + exp(t)) at a point. Far below 0 the sum loses the digits of w = exp(t), and w - w^2 / 2 + [0, w^3 / 3]
    holds the value."""
    w = IV.exp(t)
    return IV.log(1 + w) if t.a > -20 else w - w ** 2 / 2 + IV.mpf([0, (w ** 3 / 3).b])


_log_of_1_plus_exp = _increasing(_log_of_1_plus_exp_at)


def _softplus_pieces(beta, threshold):
    b = _exact(beta)
    formula = _curve(lambda t: _log_of_1_plus_exp(b * t) / b, lambda t: _sigmoid(b * t))
    return _cases((formula, Fraction(threshold) / Fraction(beta)), (_line(1), None))


def _elu_pieces(right, left, scale):
    """left (exp(scale x) - 1) up to 0 and right x above it, for intervals or numbers."""
    return _cases((_curve(lambda t: left * (IV.exp(scale * t) - 1), lambda t: left * scale * IV.exp(scale * t)),
                   Fraction(0)), (_line(right), None))


_ALPHA, _SCALE = 1.6732632423543772848170429916717, 1.0507009873554804934193349852946
_SIXTH = Fraction(1, 6)

# The layer, and the proofs that cover a range.
LAYERS = {
    "Exp": (lambda: OnnxFunction("Exp"), _cases((_curve(IV.exp, IV.exp), None))),
    "Log": (lambda: OnnxFunction("Log"), _cases((_curve(IV.log, lambda t: 1 / t), None))),
    "Softplus": (nn.Softplus, _softplus_pieces(1, 20)),
    "Softplus(1.5, 15)": (lambda: nn.Softplus(1.5, 15.0), _softplus_pieces(1.5, 15)),
    "Softplus(10, 2)": (lambda: nn.Softplus(10.0, 2.0), _softplus_pieces(10, 2)),
    "Softplus(0.3, 0.5)": (lambda: nn.Softplus(0.3, 0.5), _softplus_pieces(0.3, 0.5)),
    "Softplus(1, 0)": (lambda: nn.Softplus(1.0, 0.0), _softplus_pieces(1, 0)),
    "Softplus(2, -3)": (lambda: nn.Softplus(2.0, -3.0), _softplus_pieces(2, -3)),
    "LogSigmoid": (nn.LogSigmoid, _cases((_curve(lambda t: -_log_of_1_plus_exp(-t), lambda t: _sigmoid(-t)), None))),
    "ELU": (nn.ELU, _elu_pieces(1, IV.mpf(1), IV.mpf(1))),
    "ELU(0.3)": (lambda: nn.ELU(0.3), _elu_pieces(1, _exact(0.3), IV.mpf(1))),
    "ELU(2.7)": (lambda: nn.ELU(2.7), _elu_pieces(1, _exact(2.7), IV.mpf(1))),
    "CELU": (nn.CELU, _elu_pieces(1, IV.mpf(1), IV.mpf(1))),
    "CELU(0.3)": (lambda: nn.CELU(0.3), _elu_pieces(1, _exact(0.3), 1 / _exact(0.3))),
    "CELU(7)": (lambda: nn.CELU(7.0), _elu_pieces(1, _exact(7), 1 / _exact(7))),
    "SELU": (nn.SELU, _elu_pieces(_SCALE, _exact(_ALPHA) * _exact(_SCALE), IV.mpf(1))),
    "Mish": (nn.Mish, _cases((_curve(_mish, _mish_slope), None))),
    "HardSigmoid": (nn.Hardsigmoid, _cases((_line(0), Fraction(-3)), (_line(_SIXTH, Fraction(1, 2)), Fraction(3)),
                                           (_line(0, 1), None))),
    "HardSigmoid(0.2, 0.5)": (OnnxHardSigmoid, _cases(
        (_line(0), -Fraction(0.5) / Fraction(0.2)), (_line(0.2, 0.5), Fraction(0.5) / Fraction(0.2)),
        (_line(0, 1), None))),
    "HardSwish": (nn.Hardswish, _cases((_line(0), Fraction(-3)), (_curve(
        lambda t: (t + 1.5) ** 2 / 6 - 0.375, lambda t: (2 * t + 3) / 6), Fraction(3)), (_line(1), None))),
    "Softsign": (nn.Softsign, _cases((_curve(lambda t: t / (1 - t), lambda t: 1 / (1 - t) ** 2), Fraction(0)),
                                     (_curve(lambda t: t / (1 + t), lambda t: 1 / (1 + t) ** 2), None))),
}

_WIDE = [(-5.0, 5.0), (-3.0, -1.0), (1.1, 3.0), (-0.5, 0.25), (-1e-9, 1e-9), (0.1, 0.1 + 1e-9), (-30.0, 30.0)]
# Where a line meets the graph at a point whose value is exact there is no margin that the proof could see.
RANGES = {
    "Exp": _WIDE + [(20.0, 30.0), (-60.0, -40.0), (80.0, 83.0), (-1.0, 50.0)],
    "Log": [(0.1, 0.3), (1.1, 4.3), (0.9, 1.1), (1.0 - 1e-9, 1.0 + 3e-9), (2.0, 2.0 + 2.0 ** -20), (1e-3, 1.1),
            (3.0, 300.0), (1e-9, 0.7), (1e-12, 3e-12), (1e10, 1e20), (1e-6, 1e6)],
}


def _ranges(name):
    around = {"Softplus": 20.0, "Softplus(1.5, 15)": 10.0, "Softplus(10, 2)": 0.2, "Softplus(0.3, 0.5)": 0.5 / 0.3,
              "Softplus(1, 0)": 0.0, "Softplus(2, -3)": -1.5, "HardSigmoid": 3.0, "HardSigmoid(0.2, 0.5)": 2.5,
              "HardSwish": 3.0, "Mish": -1.1924312145154952}.get(name)
    extra = [] if around is None else [(around + a, around + b) for a, b in (
        (-0.05, 0.05), (-1e-9, 1e-9), (-0.3, 0.001), (-0.001, 0.3), (-2.0, 1.0), (0.01, 0.4))]
    return RANGES.get(name, _WIDE) + extra


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", list(LAYERS))
def test_the_graph_is_held_on_every_range(name, kind):
    """Soundness test. Catches a tangent on the wrong side, an intercept without the bend between two knots, a bound
    rounded inward, and a Softplus that holds one branch only around its switch."""
    make, pieces = LAYERS[name]
    found = [_unproved(make(), pieces, kind, lo, hi) for lo, hi in _ranges(name)]
    assert not any(found), f"{name} on {kind}: " + "; ".join(filter(None, found))


@pytest.mark.parametrize("name", list(LAYERS))
def test_a_zono_keeps_the_graph(name):
    """Soundness test. A Zono keeps the generators of its input, so it has to hold f(x) at the generators of x, and not
    only the values of f. Catches a band around the chord that leaves out the bend between two knots."""
    make, pieces = LAYERS[name]
    for lo, hi in _ranges(name):
        given = _input("Zono", lo, hi)
        both = _with_its_input(given, *reach_layer(make(), [given], "approx"))
        for (_, graph), low, high in pieces(*_ends(given)):
            result = proof.prove(graph, [low], [high], both, max_boxes=BOXES,
                                 min_width=max(high - low, Fraction(1, 2 ** 60)) / 2 ** 45)
            assert result.proved, f"{name} on [{lo!r}, {hi!r}]: {result}"


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", list(LAYERS))
def test_one_value_is_held(name, kind):
    """Soundness test. An entry with no generator gets f of its value, with a radius for the rounding."""
    make, pieces = LAYERS[name]
    points = (0.1, 0.7, 1.5, 5.0, 25.0) + (() if name == "Log" else (0.0, -0.1, -3.0, -37.0))
    found = [_unproved(make(), pieces, kind, x, x) for x in points]
    assert not any(found), f"{name} on {kind}: " + "; ".join(filter(None, found))


# --------------------------------------------------------------------------- #
# What the rules rely on                                                        #
# --------------------------------------------------------------------------- #
def _bell(z):
    return _sigmoid(z) * _sigmoid(-z)


def _mish_bend(t):
    w = IV.exp(t)
    D = (1 + w) ** 2 + 1
    return 8 * w * (w + 1) / D ** 2 + 4 * t * w * (2 + 2 * w - 3 * w ** 2 - 2 * w ** 3) / D ** 3


SECOND = {
    "Exp": (EXP, IV.exp, -12.0, 12.0),
    "Log": (LOG, lambda t: -1 / t ** 2, 2.0 ** -6, 12.0),
    "Softplus(10, 50)": (_softplus(10.0, 50.0), lambda t: 10 * _bell(10 * t), -4.0, 4.0),
    "LogSigmoid": (LOG_SIGMOID, lambda t: -_bell(t), -12.0, 12.0),
    "ELU(2.7)": (_elu_of(2.7), lambda t: _exact(2.7) * IV.exp(t), -12.0, 0.0),
    "CELU(0.3)": (_celu(0.3, 1 / 0.3), lambda t: IV.exp(t / _exact(0.3)) / _exact(0.3), -12.0, 0.0),
    "SELU": (_selu(_SCALE, _ALPHA, _ALPHA * _SCALE), lambda t: _exact(_SCALE) * _exact(_ALPHA) * IV.exp(t), -12.0, 0.0),
    "Mish": (MISH, _mish_bend, -12.0, 12.0),
    "HardSwish": (HARD_SWISH, lambda t: IV.mpf(1) / 3, -3.0, 3.0),
    "Softsign": (SOFTSIGN, lambda t: 2 / (1 + abs(t)) ** 3, -12.0, 12.0),
}


@pytest.mark.parametrize("name", list(SECOND))
def test_the_curvature_bound_holds(name):
    """`curvature(p, q)` is at least |f''| on [p, q], proved on a tiling. Wider intervals get no smaller bound."""
    f, second, first, last = SECOND[name]

    def holds(lo, hi, bound, depth=0):
        if abs(second(IV.mpf([lo, hi]))).b <= bound:
            return True
        mid = 0.5 * (lo + hi)
        return depth < 40 and holds(lo, mid, bound, depth + 1) and holds(mid, hi, bound, depth + 1)

    ends = np.linspace(first, last, 97)
    bounds = f.curvature(ends[:-1], ends[1:]) * (1.0 + 2.0 ** -21)
    failed = [(lo, hi) for lo, hi, b in zip(ends[:-1], ends[1:], bounds) if not holds(lo, hi, b)]
    assert not failed, f"{name}: |f''| exceeds the bound on {failed[:3]}"
    i, j = np.sort(np.random.default_rng(0).integers(0, 97, size=(2, 300)), axis=0)
    wide = f.curvature(ends[i], ends[j]) * (1.0 + 2.0 ** -21)
    for a, b, w in zip(i, j, wide):
        assert b == a or w >= np.max(bounds[a:b]) * (1.0 - 2.0 ** -30), (ends[a], ends[b])


def test_the_steepness_and_the_least_value_of_mish():
    """|f'| <= steepness on [-60, 60], and f >= low: f falls up to m - d, rises from m + d on, and is convex in between,
    where the slope at m is below 1e-20 in size. Outside of [-60, 60], f is within 1e-20 of 0 or of x."""
    def holds(claim, lo, hi, depth=0):
        mid = 0.5 * (lo + hi)
        return claim(IV.mpf([lo, hi])) or (
            depth < 60 and holds(claim, lo, mid, depth + 1) and holds(claim, mid, hi, depth + 1))

    m, d = IV.mpf("-1.192431214515495212137588"), 2.0 ** -12
    left, right = float(m.a) - d, float(m.b) + d
    assert holds(lambda t: abs(_mish_slope(t)).b <= MISH.steepness, -60.0, 60.0)
    assert holds(lambda t: _mish_slope(t).b < 0, -60.0, left) and holds(lambda t: _mish_slope(t).a > 0, right, 60.0)
    assert holds(lambda t: _mish_bend(t).a > 0, left, right) and abs(_mish_slope(m)).b < 1e-20
    assert MISH.low < _mish(m).a - 1e-20 and _mish(m).b - MISH.low < 1e-15


@pytest.mark.parametrize("name,bounds,exact,points", [
    ("exp", exp_bounds, mpmath.exp, "all"), ("expm1", expm1_bounds, mpmath.expm1, "left"),
    ("log", log_bounds, mpmath.log, "positive"), ("log1p", log1p_bounds, mpmath.log1p, "right")],
    ids=["exp", "expm1", "log", "log1p"])
def test_the_library_is_as_accurate_as_assumed(name, bounds, exact, points):
    """Against mpmath at 300 bits, down to where a result underflows, and for log close to 1, where the value is as
    small as the distance from 1."""
    rng = np.random.default_rng(2)
    size = 10.0 ** rng.uniform(-300.0, 2.84, 1500)
    near_1 = 1.0 + rng.choice([-1.0, 1.0], 1500) * 10.0 ** rng.uniform(-16.0, -0.4, 1500)
    x = {"all": np.concatenate([size, -size, rng.uniform(-2.0, 2.0, 1500), [0.0, -745.0, -746.0, -1e6, 709.0]]),
         "left": np.concatenate([-size, rng.uniform(-2.0, 0.0, 1500), [0.0, -5e-324]]),
         "right": np.concatenate([size, rng.uniform(0.0, 1.0, 1500), [0.0, 5e-324]]),
         "positive": np.concatenate([size, near_1, 1.0 / size, [1.0, 5e-324, 1.7e308]])}[points]
    low, high = bounds(x)
    with mpmath.workprec(1200 if name == "expm1" else 300):
        for t, a, b in zip(x, low, high):
            assert mpmath.mpf(float(a)) <= exact(mpmath.mpf(float(t))) <= mpmath.mpf(float(b)), (name, t)
    assert np.all(high - low <= 2.0 ** -47 * np.abs(high) + 4e-323)


@pytest.mark.parametrize("bounds,library,allowed", [
    (exp_bounds, np.exp, 2.0 ** -50), (expm1_bounds, np.expm1, 2.0 ** -49), (log_bounds, np.log, 2.0 ** -49),
    (log1p_bounds, np.log1p, 2.0 ** -49), (MISH.enclosure, MISH.value, 2.0 ** -48)],
    ids=["exp", "expm1", "log", "log1p", "Mish"])
def test_the_allowance_is_in_the_bounds(bounds, library, allowed):
    """The library of this machine is closer than what is assumed, so no value shows a missing allowance. Another
    library may be off by all of it, to both sides."""
    x = np.random.default_rng(4).uniform(0.01, 3.0, 500) * (-1.0 if library is np.expm1 else 1.0)
    (low, high), value = bounds(x), library(x)
    for a, v, b in zip(low, value, high):
        room = Fraction(allowed) * abs(Fraction(float(v)))
        assert Fraction(float(a)) <= Fraction(float(v)) - room and Fraction(float(v)) + room <= Fraction(float(b))


@pytest.mark.parametrize("name", list(LAYERS))
def test_the_bounds_and_the_band_are_close(name):
    """Not a soundness test. The bounds of a Box are those of f on a grid up to 1 %. The band of a Zono around the
    chord is at most 5 % wider than that of f there. SiLU, whose rule is older, is held to the same numbers. A visible
    jump of Softplus is spread over the width of its switch, so the ranges that touch it are left out."""
    module = LAYERS[name][0]()
    jump = module.threshold / module.beta if isinstance(module, nn.Softplus) and module.threshold < 15 else np.inf
    for layer, ranges in ((module, _ranges(name)), (nn.SiLU(), _WIDE)):
        for lo, hi in ranges:
            if layer is module and lo <= jump + 0.01 * abs(jump) and hi >= jump - 0.01 * abs(jump):
                continue
            x = np.linspace(lo, hi, 4001)
            x = np.unique(np.concatenate([x, np.geomspace(lo, hi, 4001)])) if lo > 0 else x
            y = layer(torch.tensor(x)).numpy()
            box, = reach_layer(layer, [_input("Box", lo, hi)], "approx")
            slack = 0.01 * (y.max() - y.min()) + 1e-9 * (1e-3 + np.abs(y).max())
            assert box.lb.item() >= y.min() - slack and box.ub.item() <= y.max() + slack, (layer, lo, hi)
            zono, = reach_layer(layer, [_input("Zono", lo, hi)], "approx")
            slope = zono.generators[0, 0] / (0.5 * (hi - lo))
            rest = y - slope * x
            band = np.abs(zono.generators[0, 1:]).sum()
            # A step of the 64 is a 64th of the range: where f'' is largest, the band grows by about (1 / 64)^2 / 8.
            assert band <= 0.525 * (rest.max() - rest.min()) + 1e-3 * (y.max() - y.min()) + 1e-12 * np.abs(y).max(), (
                layer, lo, hi, band, 0.5 * (rest.max() - rest.min()))


def test_ranges_of_every_scale_hold_their_samples():
    """Ranges from 1e-12 to 600 wide, at random places, on a Star, a Zono and a Box. The samples are float64 values,
    which are off by a few units in the last place."""
    rng = np.random.default_rng(5)
    for name, (make, _) in LAYERS.items():
        layer = make()
        width, middle = 10.0 ** rng.uniform(-12.0, 2.5, 200), rng.normal(size=200) * 10.0 ** rng.uniform(-3.0, 1.5, 200)
        lo, hi = middle - width, middle + width
        if name == "Log":
            hi = np.exp(np.minimum(hi, 600.0))          # a center and a width hold a ratio of 1e9 and no larger one
            lo = np.maximum(np.exp(np.maximum(lo, -600.0)), 1e-9 * hi)
        x = lo + (hi - lo) * np.concatenate([np.linspace(0.0, 1.0, 101), rng.uniform(size=100)])[:, None]
        y = layer(torch.tensor(np.clip(x, lo, hi))).numpy()
        for kind in KINDS:
            given = Box(lo, hi) if kind == "Box" else {"Star": Star, "Zono": Zono}[kind].from_bounds(
                lo.reshape(-1, 1), hi.reshape(-1, 1))
            out, = reach_layer(layer, [given], "approx", node=NodeInputs(dtype="float64"))
            low, high = (np.ravel(end) for end in ((out.lb, out.ub) if kind == "Box" else out.bounds()))
            assert not np.any(np.isnan(low) | np.isnan(high))
            room = 1e-13 * np.abs(y).max(0) + 1e-300
            assert np.all(y >= low - room) and np.all(y <= high + room), (name, kind)


def _with_radius(kind, lo, hi, radius):
    """The set of _input, with a rounding radius as an earlier layer leaves it."""
    given = _input(kind, lo, hi)
    parts = ((given.V, given.C, given.d, given.predicate_lb, given.predicate_ub) if kind == "Star"
             else (given.center, given.generators))
    return type(given)._trusted(*parts, rounding_radius=np.array([radius]))


@pytest.mark.parametrize("kind", ["Star", "Zono"])
@pytest.mark.parametrize("name", list(LAYERS))
def test_the_rounding_radius_of_the_input_is_held(name, kind):
    """An exact input lies within the radius of a stored one, so its value is off by at most the radius times the
    steepest slope. Catches a bound of the slope that is too small."""
    layer = LAYERS[name][0]()
    for middle in (0.2, 1.0, 2.9) + (() if name == "Log" else (-0.06, -1.5, -2.9)):
        for half in (0.0, 0.03):
            out, = reach_layer(layer, [_with_radius(kind, middle - half, middle + half, 0.05)], "approx")
            low, high = (end.item() for end in out.bounds())
            ends = layer(torch.linspace(middle - half - 0.05, middle + half + 0.05, 2001, dtype=torch.float64))
            assert low <= ends.min().item() + 1e-15 and high >= ends.max().item() - 1e-15, (middle, half)


# --------------------------------------------------------------------------- #
# The switch of Softplus                                                        #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("beta,threshold", [(1.0, 20.0), (1.0, 1.0), (3.0, 2.0), (0.25, 0.5)])
@pytest.mark.parametrize("kind", KINDS)
def test_both_branches_are_held_next_to_the_switch(beta, threshold, kind):
    """torch compares a rounded product with the threshold, so an input beside the switch may take either branch."""
    switch = threshold / beta
    for x in (switch, np.nextafter(switch, 0.0), np.nextafter(switch, np.inf), switch * (1 - 1e-7),
              switch * (1 + 1e-7)):
        out, = reach_layer(nn.Softplus(beta, threshold), [_input(kind, x, x)], "approx")
        low, high = (out.lb, out.ub) if kind == "Box" else out.bounds()
        assert low.item() <= x and high.item() >= math.log1p(math.exp(beta * x)) / beta * (1 - 1e-15)


@pytest.mark.parametrize("kind", KINDS)
def test_the_softplus_of_an_onnx_file_has_no_switch(kind):
    """The module of the file has torch's threshold of 20, and the operator is log(1 + exp(x)) everywhere. From the
    threshold on, the set holds both."""
    for x in (20.0, 20.5, 22.0, 30.0):
        out, = reach_layer(nn.Softplus(), [_input(kind, x, x)], "approx")
        low, high = (out.lb, out.ub) if kind == "Box" else out.bounds()
        with mpmath.workprec(200):
            assert low.item() <= x and mpmath.log1p(mpmath.exp(x)) <= mpmath.mpf(high.item())
        assert high.item() - low.item() < 1e-8


@pytest.mark.parametrize("kind", ["Star", "Zono"])
def test_a_rounding_radius_that_reaches_the_switch_gets_the_jump(kind):
    """The stored value is below the switch and the exact one, a radius away, is above. The image of the stored value
    plus the radius would leave out the other branch."""
    layer, x = nn.Softplus(1.0, 1.0), 0.98
    out, = reach_layer(layer, [_with_radius(kind, x, x, 0.05)], "approx")
    low, high = (end.item() for end in out.bounds())
    assert low <= 1.0 and high >= math.log1p(math.exp(0.9999999))
    for lo, hi in ((0.5, 0.98), (1.02, 1.5)):
        given = _with_radius(kind, lo, hi, 0.05)
        low, high = (end.item() for end in reach_layer(layer, [given], "approx")[0].bounds())
        ends = [layer(torch.tensor(t, dtype=torch.float64)).item() for t in np.linspace(lo - 0.05, hi + 0.05, 1001)]
        assert low <= min(ends) and high >= max(ends)


# --------------------------------------------------------------------------- #
# Ranges and settings without an answer                                         #
# --------------------------------------------------------------------------- #
def _one_node(operator, attributes, opset, folder, element=TensorProto.FLOAT):
    """The path of an ONNX file with this one node, from three entries of this type to three."""
    graph = helper.make_graph([helper.make_node(operator, ["X"], ["Y"], **attributes)], "one", [
        helper.make_tensor_value_info("X", element, [1, 3])], [helper.make_tensor_value_info("Y", element, [1, 3])])
    path = str(folder / "one.onnx")
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8), path)
    return path


def _reached(layer, kind, lo, hi, **node):
    """The set that the rule gives for [lo, hi], also for an ImplicitStar and with the band of a Star."""
    given = ImplicitStar.from_box([lo], [hi]) if kind == "ImplicitStar" else _input("Star" if kind == "band" else kind,
                                                                                   lo, hi)
    options = RuleOptions(smooth_method="band" if kind in ("band", "ImplicitStar") else "standard")
    return reach_layer(layer, [given], "approx", node=NodeInputs(**node), options=options)[0]


@pytest.mark.parametrize("kind", KINDS + ("ImplicitStar", "band"))
@pytest.mark.parametrize("lo,hi", [(-0.1, 1.0), (0.0, 1.0), (-2.0, -1.0), (0.0, 0.0)])
def test_log_refuses_a_range_that_is_not_positive(lo, hi, kind):
    """The network returns nan or -inf there."""
    with pytest.raises(UnsupportedError, match="Log of a set whose entry 0 reaches down to .*positive"):
        _reached(OnnxFunction("Log"), kind, lo, hi)


@pytest.mark.parametrize("kind", KINDS + ("ImplicitStar", "band"))
@pytest.mark.parametrize("dtype,limit", [("float64", 709.0), ("float32", 88.7), (None, 88.7), ("bfloat16", 88.7),
                                         ("float16", 11.08)])
def test_exp_refuses_a_value_above_every_number_of_the_type(dtype, limit, kind):
    """A network of this type returns inf for such a value, and no set holds that. A model that states no type runs in
    float32."""
    if dtype is not None:
        assert torch.exp(torch.tensor([limit, 1.01 * limit], dtype=getattr(torch, dtype))).isinf().tolist() == [
            False, True]
    with pytest.raises(UnsupportedError, match="Exp of a set whose entry 0 reaches up to"):
        _reached(OnnxFunction("Exp"), kind, 0.0, limit + 0.01, dtype=dtype)
    out = _reached(OnnxFunction("Exp"), kind, limit - 1.0, limit, dtype=dtype)
    low, high = (np.ravel(end)[0] for end in ((out.lb, out.ub) if kind == "Box" else out.bounds()))
    assert low <= math.exp(limit - 1.0) and math.exp(limit) <= high < np.inf


@pytest.mark.parametrize("kind", KINDS + ("ImplicitStar", "band"))
@pytest.mark.parametrize("dtype,least", [("float32", 1.5e-45), (None, 1.5e-45), ("bfloat16", 1e-40), ("float16", 6e-8)])
def test_log_refuses_a_number_below_every_positive_number_of_the_type(dtype, least, kind):
    """A network of this type stores such a number as 0 and returns -inf for it, and no set holds that. float64 has
    numbers there."""
    if dtype is not None:
        stored = torch.log(torch.tensor([least, 0.4 * least], dtype=getattr(torch, dtype)))
        assert stored.isinf().tolist() == [False, True]
    with pytest.raises(UnsupportedError, match="Log of a set whose entry 0 reaches down to .*can return -inf"):
        _reached(OnnxFunction("Log"), kind, 0.4 * least, least, dtype=dtype)
    for lo, hi, given in ((1.01 * least, 3.0 * least, dtype), (0.4 * least, least, "float64")):
        out = _reached(OnnxFunction("Log"), kind, lo, hi, dtype=given)
        low, high = (np.ravel(end)[0] for end in ((out.lb, out.ub) if kind == "Box" else out.bounds()))
        assert -np.inf < low <= math.log(lo) and math.log(hi) <= high < np.inf


@pytest.mark.parametrize("method", ["approx", "backward"])
def test_a_network_whose_values_leave_the_domain_is_not_proved(method):
    """log of a number that can be 0, and exp of 89 in float32, where the network returns inf: the exact values of exp
    lie below the limit, and the values of the network do not."""
    for call, lo, hi, limit in ((torch.log, -0.5, 1.0, 1.0), (torch.exp, 88.0, 89.0, 1e39)):
        net = _Net(call, False)
        net.one, net.two = nn.Linear(1, 1, bias=False), nn.Identity()
        nn.init.ones_(net.one.weight)
        spec = n2v.Spec.from_box([lo], [hi], n2v.HalfSpace(np.array([[-1.0]]), np.array([-limit])))
        result = n2v.verify(net.eval(), spec, methods=method)
        assert result.verdict == "UNKNOWN", (call, result)


@pytest.mark.parametrize("method", ["approx", "backward"])
@pytest.mark.parametrize("element,hi,verdict", [
    (TensorProto.FLOAT16, 12.0, "UNKNOWN"), (TensorProto.FLOAT16, 11.0, "UNSAT"), (TensorProto.FLOAT, 89.0, "UNKNOWN"),
    (TensorProto.FLOAT, 88.0, "UNSAT"), (TensorProto.DOUBLE, 89.0, "UNSAT")])
def test_the_exp_of_an_onnx_file_without_weights(element, hi, verdict, method, tmp_path):
    """The declared type of the input is the only sign of the type. The limit is above every exact value, and the
    network returns inf where the type has no number for it."""
    path = _one_node("Exp", {}, 17, tmp_path, element)
    spec = n2v.Spec.from_box([0.0] * 3, [hi] * 3, n2v.HalfSpace(np.array([[-1.0, 0.0, 0.0]]), np.array([-1e39])))
    assert n2v.verify(path, spec, methods=method).verdict == verdict


@pytest.mark.parametrize("layer,message", [
    (nn.ELU(-0.5), "ELU with alpha = -0.5"), (nn.ELU(float("nan")), "ELU with alpha"),
    (nn.CELU(-1.0), "CELU with alpha = -1"), (nn.Softplus(-1.0), "Softplus with beta = -1"),
    (nn.Softplus(0.0), "Softplus with beta = 0"), (nn.Softplus(1.0, float("nan")), "threshold = nan"),
    (OnnxHardSigmoid(-0.2, 0.5), "HardSigmoid with alpha = -0.2")])
@pytest.mark.parametrize("kind", KINDS)
def test_a_setting_without_a_rule_is_refused(layer, message, kind):
    with pytest.raises(UnsupportedError, match=message):
        reach_layer(layer, [_input(kind, -1.0, 1.0)], "approx")


@pytest.mark.parametrize("name,low,high", [
    ("Exp", 0.0, np.inf), ("Softplus", 0.0, np.inf), ("LogSigmoid", -np.inf, 0.0), ("ELU(0.3)", -0.3, np.inf),
    ("Mish", MISH.low, np.inf), ("HardSigmoid", 0.0, 1.0), ("HardSwish", -0.375, np.inf), ("Softsign", -1.0, 1.0)])
def test_an_entry_without_finite_bounds_gets_the_range_of_the_function(name, low, high):
    layer = LAYERS[name][0]()
    out, = reach_layer(layer, [_input("Box", -np.inf, np.inf)], "approx")
    assert out.lb.item() <= low <= out.lb.item() + 1e-15 or out.lb.item() == low
    assert out.ub.item() == high or high <= out.ub.item() <= high + 1e-15


# --------------------------------------------------------------------------- #
# Settings are numbers of the network's type                                    #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layer,at,value", [
    (nn.ELU(0.3), -60.0, lambda r: -r(0.3)), (nn.CELU(0.3), -60.0, lambda r: -r(0.3)),
    (nn.CELU(0.3), -0.25, lambda r: r(0.3) * math.expm1(-0.25 * r(1.0 / 0.3))),
    (nn.Softplus(0.3), 0.0, lambda r: math.log(2.0) / r(0.3)),
    (OnnxHardSigmoid(0.3, 0.1), 0.0, lambda r: r(0.1)),
    (nn.SELU(), -60.0, lambda r: -r(r(_ALPHA) * r(_SCALE)))],
    ids=["ELU", "CELU", "CELU, 1 / alpha", "Softplus", "HardSigmoid", "SELU"])
def test_a_setting_is_rounded_to_the_type_of_the_network(layer, at, value, dtype):
    """torch uses alpha = 0.3 as the float32 number next to it, also next to numbers of 16 bits, and CELU multiplies
    with the one next to 1 / 0.3. The entry is one value, so the set is thinner than that rounding. The layer is run by
    itself, and in a network of torch's own layers."""
    if isinstance(layer, OnnxHardSigmoid) and dtype != torch.float32:
        pytest.skip("two operations with a number, see the next test")
    exact = value(lambda v: float(np.float32(v)))
    assert abs(exact - value(float)) > 1e-10
    found = [reach_layer(layer, [_input(kind, at, at)], "approx", node=NodeInputs(dtype=str(dtype)[6:]))[0]
             for kind in ("Star", "Zono")]
    if not isinstance(layer, OnnxHardSigmoid):          # torch.fx opens a module that is not from torch.nn
        net = nn.Sequential(nn.Linear(1, 1), layer).to(dtype).eval()
        nn.init.zeros_(net[0].weight), nn.init.constant_(net[0].bias, at)
        found += [n2v.reach(net, given, "approx")[0] for given in (
            Star.from_bounds([0.0], [1.0]), Zono.from_bounds([0.0], [1.0]), ImplicitStar.from_box([0.0], [1.0]))]
    for out in found:
        low, high = (np.ravel(end)[0] for end in out.bounds())
        assert low <= exact <= high and high - low < 3e-7, (exact, low, high)
        assert not low <= value(float) <= high or isinstance(layer, nn.SELU)


@pytest.mark.parametrize("kind", KINDS)
def test_a_hard_sigmoid_of_16_bits_takes_numbers_of_16_bits(kind):
    """The module of an ONNX node computes x * alpha + beta, where torch may round 0.3 in more than one way."""
    node = NodeInputs(dtype="float16")
    with pytest.raises(UnsupportedError, match="HardSigmoid with alpha = 0.3 .*float16.*more than one way"):
        reach_layer(OnnxHardSigmoid(0.3, 0.5), [_input(kind, -1.0, 1.0)], "approx", node=node)
    out, = reach_layer(OnnxHardSigmoid(0.25, 0.5), [_input(kind, -1.0, 1.0)], "approx", node=node)
    low, high = (out.lb, out.ub) if kind == "Box" else out.bounds()
    assert 0.24 < low.item() <= 0.25 and 0.75 <= high.item() < 0.76


# --------------------------------------------------------------------------- #
# Whole networks                                                                #
# --------------------------------------------------------------------------- #
class _Net(nn.Module):
    """W2 f(W1 x + b1) + b2, with f a module or a function. With `positive`, the input of f is at least 1/2."""

    def __init__(self, f, positive):
        super().__init__()
        torch.manual_seed(7)
        self.one, self.two, self.f, self.positive = nn.Linear(3, 5), nn.Linear(5, 2), f, positive
        self.relu = nn.ReLU()

    def forward(self, x):
        h = self.one(x)
        return self.two(self.f(self.relu(h) + 0.5 if self.positive else h))


MODULES = {name: make for name, (make, _) in LAYERS.items() if not isinstance(make(), (OnnxFunction, OnnxHardSigmoid))}
CALLS = {
    "torch.exp": torch.exp, "x.exp()": lambda x: x.exp(), "torch.log": torch.log, "x.log()": lambda x: x.log(),
    "F.softplus": F.softplus, "F.softplus(2, 5)": lambda x: F.softplus(x, 2, threshold=5),
    "F.logsigmoid": F.logsigmoid, "F.elu": lambda x: F.elu(x, 0.5), "F.celu": lambda x: F.celu(x, alpha=0.5),
    "torch.celu": lambda x: torch.celu(x, 0.5), "F.selu": F.selu, "torch.selu": torch.selu, "F.mish": F.mish,
    "F.hardsigmoid": F.hardsigmoid, "F.hardswish": F.hardswish, "F.softsign": F.softsign,
}
_LO, _HI = np.array([-0.5, 0.2, -1.0]), np.array([0.5, 0.9, 0.25])


def _questions(net, dtype=torch.float64):
    """The largest sampled first output, and a margin of 40 % of its spread."""
    x = _LO + (_HI - _LO) * np.random.default_rng(1).uniform(size=(20000, 3))
    with torch.no_grad():
        y = net(torch.tensor(x, dtype=dtype)).double().numpy()[:, 0]
    return y.max(), 0.4 * (y.max() - y.min())


def _above(limit):
    """Unsafe: the first output is at least the limit."""
    return n2v.Spec.from_box(_LO, _HI, n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-limit])))


@pytest.mark.parametrize("method", ["approx", "backward"])
@pytest.mark.parametrize("name", list(MODULES) + list(CALLS))
def test_a_network_is_verified(name, method):
    """A limit above every output with a margin is proved, and one that a sample passes is not. The Softplus with the
    threshold 0 jumps by log 2 in the middle of the ranges, and gets four times the margin."""
    net = _Net((MODULES[name]() if name in MODULES else CALLS[name]), "log" in name and "sigmoid" not in name)
    net = net.double().eval()
    report = n2v.check_support(net, method="approx")
    assert report.supported, str(report)
    top, margin = _questions(net)
    margin *= 4 if name == "Softplus(1, 0)" else 1
    assert n2v.verify(net, _above(top + margin), methods=method).verdict == "UNSAT"
    assert n2v.verify(net, _above(top - 1e-9), methods=method).verdict != "UNSAT"


@pytest.mark.parametrize("kind", ["ImplicitStar", "band", "Zono", "Box"])
@pytest.mark.parametrize("name", list(MODULES) + ["torch.exp", "torch.log"])
def test_a_network_is_held_by_every_set(name, kind):
    """The outputs of 20000 samples lie in the set, also with the band of a Star and with an ImplicitStar."""
    net = _Net((MODULES[name]() if name in MODULES else CALLS[name]), name == "torch.log").double().eval()
    given = {"ImplicitStar": ImplicitStar.from_box, "band": Star.from_bounds, "Zono": Zono.from_bounds,
             "Box": Box}[kind](_LO, _HI)
    config = n2v.ReachConfig(method="approx", smooth_method="band" if kind == "band" else "standard")
    out, = n2v.reach(net, given, "approx", config=config)
    low, high = (np.ravel(end) for end in ((out.lb, out.ub) if kind == "Box" else out.bounds()))
    x = _LO + (_HI - _LO) * np.random.default_rng(3).uniform(size=(20000, 3))
    with torch.no_grad():
        y = net(torch.tensor(x)).numpy()
    assert np.all(y >= low - 1e-12) and np.all(y <= high + 1e-12)


# --------------------------------------------------------------------------- #
# ONNX                                                                          #
# --------------------------------------------------------------------------- #
OPERATORS = {
    "Exp": (13, {}), "Log": (13, {}), "Softplus": (1, {}), "Elu": (6, {"alpha": 0.5}), "Celu": (12, {"alpha": 0.5}),
    "Selu": (6, {}), "Mish": (18, {}), "HardSigmoid": (6, {"alpha": 0.25, "beta": 0.4}), "HardSwish": (14, {}),
    "Softsign": (1, {}),
}


@pytest.mark.parametrize("opset", [13, 17, 18, 22])
@pytest.mark.parametrize("operator", list(OPERATORS))
def test_an_onnx_node_is_verified(operator, opset, tmp_path):
    """One node, loaded, compared with onnxruntime by the loader, and verified. The inputs are in [1/2, 1]."""
    first, attributes = OPERATORS[operator]
    if opset < first:
        pytest.skip("the opset does not have the operator")
    path = _one_node(operator, attributes, opset, tmp_path)
    model = n2v.NeuralNetwork.from_onnx(path)
    assert n2v.check_support(model, method="approx").supported
    lo, hi = np.full(3, 0.5), np.ones(3)
    with torch.no_grad():
        ends = [model.model(torch.tensor(v[None], dtype=torch.float32)).double().numpy().ravel() for v in (lo, hi)]
    low, high = np.minimum(*ends)[0], np.maximum(*ends)[0]          # each of them is monotone on [1/2, 1]
    for method, margin in (("approx", 1e-3), ("backward", 0.1)):       # backward has one line on each side, no range
        for limit, verdict in ((high + margin, "UNSAT"), (high - 1e-3, "UNKNOWN")):
            spec = n2v.Spec.from_box(lo, hi, n2v.HalfSpace(np.array([[-1.0, 0.0, 0.0]]), np.array([-limit])))
            assert n2v.verify(path, spec, methods=method).verdict == verdict, (method, limit)
        spec = n2v.Spec.from_box(lo, hi, n2v.HalfSpace(np.array([[1.0, 0.0, 0.0]]), np.array([low - margin])))
        assert n2v.verify(path, spec, methods=method).verdict == "UNSAT"


@pytest.mark.parametrize("name", list(MODULES))
def test_an_exported_network_is_verified(name, tmp_path):
    """torch writes some of these layers as several nodes (Mish as Softplus, Tanh and Mul, LogSigmoid as Sigmoid and
    Log), whose set is larger than that of the layer. The file keeps its verdicts at a larger margin."""
    net = _Net(MODULES[name](), False).eval()
    if name.startswith("Softplus") and name != "Softplus":
        pytest.skip("the operator has no beta and no threshold")
    if name == "Softsign":
        pytest.skip("torch writes it with Abs, which has no rule")
    path = str(tmp_path / "net.onnx")
    torch.onnx.export(net, (torch.zeros(1, 3),), path, opset_version=17, dynamo=False)
    top, margin = _questions(net, torch.float32)
    assert n2v.verify(path, _above(top + 4 * margin), methods="approx").verdict == "UNSAT"
    assert n2v.verify(path, _above(top - 1e-6), methods="approx").verdict != "UNSAT"


def test_silu_is_still_the_rule_it_was():
    """The new options of SmoothFunction are off for the older functions."""
    assert SILU.knots is None and SILU.jump is None and SILU.steepness == 1.1
