"""
Softplus, log(1 + exp(beta x)) / beta, and LogSigmoid, log(sigmoid(x)) = -Softplus(-x)
with beta = 1.

With s = sigmoid, the slope of Softplus is s(beta x) and its second derivative
beta s'(beta x), which is at most beta / 4, at 0, and falls on both sides of it. So
Softplus is increasing and convex, and LogSigmoid is increasing and concave. The
rules are those of _curve.py. Softplus bends where beta x is near 0, so the knots for
that are divided by beta.

The switch of Softplus. torch returns x itself where beta x > threshold (20 if not
given). The formula is above x by log(1 + exp(-beta x)) / beta, so the function jumps
down by that much: by 2.1e-9 for a beta of 1 and a threshold of 20, and by 0.31 for a
threshold of 1. The jump belongs to the function. torch also decides on a rounded
product: with 16-bit numbers it can be off by a part of 2^-8. So within a part of
2^-7 of the switch a point has both values: the lower bound is x from the first point
on, and the upper bound is the formula until the last one. Both points are kinks.

The Softplus of an ONNX file has no switch, and its module has a threshold of 20. So
where the jump is at most 1e-8 there is no last point: the upper bound is the formula
everywhere, and the set holds the values with and without a switch.

The formula is computed as max(x, 0) + log(1 + exp(-beta |x|)) / beta, which
neither overflows nor cancels, with every step rounded outward.

Accuracy assumed: that of n2v.reachability.layers._exp_log.
"""

from functools import lru_cache
from typing import List

import numpy as np

from n2v.config import resolve_lp_solver
from n2v.errors import UnsupportedError
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.reachability.layers._curve import SmoothFunction, curve_box, curve_star, curve_zono, monotone_box, scaled_focus
from n2v.reachability.layers._exp_log import exp_bounds, log1p_bounds
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.utils.ns_certificate import _add_dir, _div_dir, _mul_dir

_NEAR_SWITCH = 2.0 ** -7
_SMALL_JUMP = 1e-8


def _formula(x: np.ndarray, beta: float):
    """Bounds of log(1 + exp(beta x)) / beta (module docstring)."""
    size, above_0 = np.abs(x), np.maximum(x, 0.0)
    low = log1p_bounds(exp_bounds(-_mul_dir(beta, size, 1.0))[0])[0]
    high = log1p_bounds(exp_bounds(-_mul_dir(beta, size, -1.0))[1])[1]
    return _add_dir(above_0, _div_dir(low, beta, -1.0), -1.0), _add_dir(above_0, _div_dir(high, beta, 1.0), 1.0)


def _curvature(p: np.ndarray, q: np.ndarray, beta: float) -> np.ndarray:
    """beta s'(beta x) at the point of [p, q] nearest to 0. The added number covers an exp that underflows."""
    near = np.where((p <= 0.0) & (q >= 0.0), 0.0, np.minimum(np.abs(p), np.abs(q)))
    with np.errstate(over='ignore', under='ignore'):
        e = np.exp(-beta * near)
    return beta * (e / (1.0 + e) ** 2 + 1e-300)


@lru_cache(maxsize=64)
def _softplus(beta: float, threshold: float) -> SmoothFunction:
    """Softplus with these two numbers."""
    with np.errstate(over='ignore'):
        switch = float(np.float64(threshold) / beta)
    around = _NEAR_SWITCH * abs(switch) if np.isfinite(switch) else 0.0
    first = float(np.nextafter(switch - around, -np.inf))
    # The formula is above x by softplus(-x), which falls.
    most = float(_formula(np.array([-first]), beta)[1][0])
    last = np.inf if most <= _SMALL_JUMP else float(np.nextafter(switch + around, np.inf))

    def value(x):
        with np.errstate(over='ignore'):
            return np.where(beta * x > threshold, x, 0.5 * sum(_formula(x, beta)))

    def enclosure(x):
        low, high = _formula(x, beta)
        return np.where(x >= first, x, low), np.where(x > last, x, high)

    return SmoothFunction(
        value=value, enclosure=enclosure, steepness=1.0, low=min(0.0, first), high=np.inf, increasing=True,
        curvature=lambda p, q: np.where(p >= last, 0.0, _curvature(p, q, beta)),
        kinks=tuple(k for k in (first, last) if np.isfinite(k)),
        knots=None if beta == 1.0 else scaled_focus(beta),
        jump=lambda l, u: np.where((l <= last) & (u >= first), most, 0.0))


def _function(layer) -> SmoothFunction:
    """Softplus with the `beta` and the `threshold` of the module."""
    beta, threshold = float(layer.beta), float(layer.threshold)
    if not 0.0 < beta < np.inf or np.isnan(threshold) or threshold == -np.inf:
        raise UnsupportedError(f"Softplus with beta = {beta:g} and threshold = {threshold:g}: n2v has a rule for a "
                               f"beta above 0 and a threshold that is a number")
    return _softplus(beta, threshold)


def _log_sigmoid(x: np.ndarray):
    """Bounds of -Softplus(-x)."""
    low, high = _formula(-x, 1.0)
    return -high, -low


LOG_SIGMOID = SmoothFunction(
    value=lambda x: 0.5 * sum(_log_sigmoid(x)), enclosure=_log_sigmoid, curvature=lambda p, q: _curvature(p, q, 1.0),
    steepness=1.0, low=-np.inf, high=0.0, increasing=True)


def softplus_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """Softplus on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: The Softplus module; its `beta` and its `threshold` are read.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Not read.
        options: `smooth_method` and, with 'band', `ranges` are read as in
            _band.py. `lp_solver` is the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = _function(layer)
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver, options) for star in sets]


def softplus_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """Softplus on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of softplus_star_approx; `options` is not read."""
    f = _function(layer)
    return [curve_zono(zono, f) for zono in sets]


def softplus_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """Softplus on Boxes: the bounds of the function over the range of each entry (curve_box).
    The arguments are those of softplus_star_approx; `options` is not read."""
    f = _function(layer)
    return [curve_box(box, f) for box in sets]


def log_sigmoid_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """LogSigmoid on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: Not read: LogSigmoid has no parameter.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Not read.
        options: `smooth_method` and, with 'band', `ranges` are read as in
            _band.py. `lp_solver` is the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = LOG_SIGMOID
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver, options) for star in sets]


def log_sigmoid_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """LogSigmoid on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of log_sigmoid_star_approx; `options` is not read."""
    f = LOG_SIGMOID
    return [curve_zono(zono, f) for zono in sets]


def log_sigmoid_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """LogSigmoid on Boxes: the value at the two ends, rounded outward (monotone_box).
    The arguments are those of log_sigmoid_star_approx; `options` is not read."""
    f = LOG_SIGMOID
    return [monotone_box(box, f) for box in sets]
