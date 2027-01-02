"""
Softsign, x / (1 + |x|).

It is increasing, convex below 0 and concave above it. Its slope is 1 / (1 + |x|)^2. Its
second derivative is 2 / (1 + |x|)^3 in size and changes its sign at 0, where the slope
is continuous. The bend term of _curve.py needs no more than that, so 0 is no kink. The
value is a sum and a quotient, each rounded outward.
"""

from typing import List

import numpy as np

from n2v.config import resolve_lp_solver
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.reachability.layers._curve import SmoothFunction, curve_star, curve_zono, monotone_box
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.utils.ns_certificate import _add_dir, _div_dir


def _enclosure(x: np.ndarray):
    """x / (1 + |x|), and the limits -1 and 1 at the infinite ends."""
    size = np.abs(x)
    small, large = _add_dir(1.0, size, -1.0), _add_dir(1.0, size, 1.0)
    low = _div_dir(x, np.where(x >= 0.0, large, small), -1.0)
    high = _div_dir(x, np.where(x >= 0.0, small, large), 1.0)
    end = np.isinf(x)
    return np.where(end, np.sign(x), np.maximum(low, -1.0)), np.where(end, np.sign(x), np.minimum(high, 1.0))


def _curvature(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """See the module docstring."""
    near = np.where((p <= 0.0) & (q >= 0.0), 0.0, np.minimum(np.abs(p), np.abs(q)))
    return 2.0 / (1.0 + np.minimum(near, 1e100)) ** 3


SOFTSIGN = SmoothFunction(value=lambda x: x / (1.0 + np.abs(x)), enclosure=_enclosure, curvature=_curvature,
                          steepness=1.0, low=-1.0, high=1.0, increasing=True)


def softsign_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """Softsign on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: Not read: Softsign has no parameter.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Not read.
        options: `smooth_method` and, with 'band', `ranges` are read as in
            _band.py. `lp_solver` is the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = SOFTSIGN
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver, options) for star in sets]


def softsign_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """Softsign on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of softsign_star_approx; `options` is not read."""
    f = SOFTSIGN
    return [curve_zono(zono, f) for zono in sets]


def softsign_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """Softsign on Boxes: the value at the two ends, rounded outward (monotone_box).
    The arguments are those of softsign_star_approx; `options` is not read."""
    f = SOFTSIGN
    return [monotone_box(box, f) for box in sets]
