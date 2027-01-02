"""
Mish, x tanh(log(1 + exp(x))): the activation of some YOLO networks.

Mish falls until x = -1.1924, where it takes its least value, and rises after it. It
is convex between the two zeros of its second derivative, near -2.26 and 1.49, and concave
outside. The rules are those of _curve.py.

With w = exp(x) and D = w^2 + 2 w + 2, the factor is t = 1 - 2 / D = (w^2 + 2 w) / D. Its
derivatives are

    t'  = 4 w (w + 1) / D^2,
    t'' = 4 w (2 + 2 w - 3 w^2 - 2 w^3) / D^3,

and the second derivative of Mish is 2 t' + x t''. Its largest size is 0.64421, at
x = -0.088. For the tails:

- x <= 0, so w <= 1 and D >= 2. Then t' <= w (1 + w), and the sum in t'' is between
  -(2 + 2 w) and 2 + 2 w, so |t''| <= w (1 + w). Together at most
  (2 + |x|) w (1 + w), which falls with |x|.
- x >= 0, so w >= 1. Then w (w + 1) <= D and D >= w^2, so t' <= 4 / w^2. The sum in t''
  is at most 2 w D in size, so |t''| <= 8 w^2 / D^2 <= 8 / w^2. Together at most
  8 (1 + x) exp(-2 x), which falls with x.

Accuracy assumed: numpy's exp is within 2^-50, as in n2v.reachability.layers._exp_log. The
factor t moves by at most as large a part as w does, and its sums and products of positive
numbers add eight roundings, 2^-50 together. 2^-48 is allowed for t, plus
four smallest subnormal numbers for an exp that underflows.
"""

from typing import List

import numpy as np

from n2v.config import resolve_lp_solver
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.reachability.layers._curve import SmoothFunction, curve_box, curve_star, curve_zono
from n2v.reachability.layers.silu import times_factor
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.utils.ns_certificate import _ETA, _add_dir


def _factor(x: np.ndarray) -> np.ndarray:
    """tanh(log(1 + exp(x))) in float64, from exp(-|x|), which does not overflow."""
    with np.errstate(under='ignore'):
        e = np.exp(-np.abs(x))
        left = e * (e + 2.0)
        right = 1.0 + 2.0 * e
        return np.where(x <= 0.0, left / (left + 2.0), right / (right + 2.0 * e * e))


def _enclosure(x: np.ndarray):
    """x times bounds of the factor."""
    t = _factor(x)
    error = t * 2.0 ** -48 + 4.0 * _ETA
    return times_factor(x, np.maximum(_add_dir(t, -error, -1.0), 0.0), np.minimum(_add_dir(t, error, 1.0), 1.0))


def _curvature(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """See the module docstring. The added number covers an exp that underflows."""
    left, right = np.maximum(-q, 0.0), np.maximum(p, 0.0)           # the distance of a range on one side of 0
    with np.errstate(under='ignore'):
        w = np.exp(-left)
        tail = np.where(q < 0.0, (2.0 + left) * w * (1.0 + w), 8.0 * (1.0 + right) * np.exp(-2.0 * right))
    return np.minimum(tail, 0.6443) + 1e-300


MISH = SmoothFunction(value=lambda x: x * _factor(x), enclosure=_enclosure, curvature=_curvature,
                      steepness=1.0885, low=-0.3088434130172505, high=np.inf)


def mish_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """Mish on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: Not read: Mish has no parameter.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Not read.
        options: `smooth_method` and, with 'band', `ranges` are read as in
            _band.py. `lp_solver` is the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = MISH
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver, options) for star in sets]


def mish_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """Mish on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of mish_star_approx; `options` is not read."""
    f = MISH
    return [curve_zono(zono, f) for zono in sets]


def mish_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """Mish on Boxes: the bounds of the function over the range of each entry (curve_box).
    The arguments are those of mish_star_approx; `options` is not read."""
    f = MISH
    return [curve_box(box, f) for box in sets]
