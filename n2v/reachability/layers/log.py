"""
Log, the natural logarithm.

It is increasing and concave. Its slope is 1 / x and its second derivative
-1 / x^2, so on [p, q] with p > 0 they are at most 1 / p and 1 / p^2 in size. The
rules are those of _curve.py. Between two knots p < q the bend term is at most
(q / p - 1)^2 / 8, so the knots are placed in equal ratios.

Only a positive number has a logarithm, and the network returns -inf at 0 and nan
below it. A set is refused unless the range of every entry is above 0.
A network also returns -inf for a positive number that its type stores as 0. So a range
that reaches below the smallest positive number of the type is refused as well.

Accuracy assumed: that of n2v.reachability.layers._exp_log.
"""

from dataclasses import dataclass, replace
from typing import List, Optional

import numpy as np

from n2v.config import resolve_lp_solver
from n2v.errors import UnsupportedError
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.reachability.layers._curve import SmoothFunction, curve_star, curve_zono, monotone_box
from n2v.reachability.layers._exp_log import log_bounds
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.utils.ns_certificate import _div_dir

_RATIOS = np.linspace(0.0, 1.0, 129)[:, None]


@dataclass(frozen=True)
class _Logarithm(SmoothFunction):
    """log, as the rules of _curve.py read it, on numbers of at least `least`, or above 0 where that is 0."""

    least: float = 0.0
    dtype: str = 'float64'

    def check_domain(self, l: np.ndarray, u: np.ndarray) -> None:
        """Refuse a range that is not above 0, or that reaches below the positive numbers of the type."""
        if not np.all((l > 0.0) & (l >= self.least)):
            reason = ("only a positive number has a logarithm" if not np.all(l > 0.0) else
                      f"the smallest positive {self.dtype} number is {self.least:.3g}, and the network can return -inf")
            raise UnsupportedError(
                f"Log of a set whose entry {int(np.argmin(l))} reaches down to {np.min(l):.6g}: {reason}. A smaller "
                f"input set, or a tighter method before this layer, may keep the entry above "
                f"{self.least:.3g}")


def _curvature(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """1 / p^2, infinite where that is no float64 number."""
    with np.errstate(over='ignore', under='ignore', divide='ignore'):
        return 1.0 / p / p


def _equal_ratios(l: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Points from l to u whose logarithms are evenly spaced."""
    return np.exp((1.0 - _RATIOS) * np.log(l) + _RATIOS * np.log(u))


LOG = _Logarithm(
    value=np.log, enclosure=log_bounds, curvature=_curvature, steepness=lambda l, u: _div_dir(1.0, l, 1.0),
    low=-np.inf, high=np.inf, increasing=True, knots=_equal_ratios)
# The smallest positive number of each type, rounded up. Below 5e-324 float64 has no number.
_BY_TYPE = {name: replace(LOG, least=least, dtype=name) for name, least in (
    ('float64', 0.0), ('float32', 1.4013e-45), ('bfloat16', 9.1836e-41), ('float16', 5.9605e-8))}


def _function(dtype: Optional[str]) -> SmoothFunction:
    """log for an input of this type. A model that states no type runs in float32."""
    return _BY_TYPE.get(dtype, _BY_TYPE['float32'])


def log_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """Log on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: Not read: Log has no parameter.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Its `dtype` is read, the type of the input.
        options: `smooth_method` and, with 'band', `ranges` are read as in
            _band.py. `lp_solver` is the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = _function(node.dtype)
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver, options) for star in sets]


def log_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """Log on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of log_star_approx; `options` is not read."""
    f = _function(node.dtype)
    return [curve_zono(zono, f) for zono in sets]


def log_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """Log on Boxes: the value at the two ends, rounded outward (monotone_box).
    The arguments are those of log_star_approx; `options` is not read."""
    f = _function(node.dtype)
    return [monotone_box(box, f) for box in sets]
