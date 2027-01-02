"""
Exp, the exponential function.

It is increasing and convex, and it is its own derivative of every order. So on
[l, u] the slope is at most exp(u), and on [p, q] the second derivative at most
exp(q). Neither has a bound over all numbers. The rules are those of _curve.py.
The function bends next to the upper end of a range, whatever the length of the
range, so the knots are placed at fixed distances below that end. 40 below it,
the function is 4e-18 of its largest value.

The network returns inf where exp(x) is above every number of its type: from 709.79 on in
float64, from 88.73 on in float32 and bfloat16, and from 11.1 on in float16. That is no
rounding, and no set holds it. So a range that reaches beyond 709, 88.7 or 11.08 is
refused. A model that states no type runs in float32, and integers are turned into it.

Accuracy assumed: that of n2v.reachability.layers._exp_log.
"""

from dataclasses import dataclass, replace
from typing import List, Optional

import numpy as np

from n2v.config import resolve_lp_solver
from n2v.errors import UnsupportedError
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.reachability.layers._curve import _FOCUS, SmoothFunction, curve_star, curve_zono, monotone_box
from n2v.reachability.layers._exp_log import exp_bounds
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono


@dataclass(frozen=True)
class _Exponential(SmoothFunction):
    """exp, as the rules of _curve.py read it, on numbers whose exp is finite up to `largest`."""

    largest: float = 709.0
    dtype: str = 'float64'

    def check_domain(self, l: np.ndarray, u: np.ndarray) -> None:
        """Refuse a range with values above the numbers of the type. An entry without an upper bound is no such range:
        it gets the range of exp."""
        above = np.where(np.isfinite(u), u, -np.inf)
        if np.any(above > self.largest):
            raise UnsupportedError(
                f"Exp of a set whose entry {int(np.argmax(above))} reaches up to {np.max(above):.6g}: exp of it is "
                f"above the largest {self.dtype} number, and the network returns inf. A smaller input set, or a "
                f"tighter method before this layer, may keep the entry below {self.largest:g}")


EXP = _Exponential(
    value=np.exp, enclosure=exp_bounds, curvature=lambda p, q: exp_bounds(q)[1],
    steepness=lambda l, u: exp_bounds(u)[1], low=0.0, high=np.inf, increasing=True,
    knots=lambda l, u: u + np.minimum(_FOCUS, 0.0)[:, None])
_BY_TYPE = {name: replace(EXP, largest=largest, dtype=name) for name, largest in (
    ('float64', 709.0), ('float32', 88.7), ('bfloat16', 88.7), ('float16', 11.08))}


def _function(dtype: Optional[str]) -> SmoothFunction:
    """exp for an input of this type."""
    return _BY_TYPE.get(dtype, _BY_TYPE['float32'])


def exp_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """Exp on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: Not read: Exp has no parameter.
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


def exp_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """Exp on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of exp_star_approx; `options` is not read."""
    f = _function(node.dtype)
    return [curve_zono(zono, f) for zono in sets]


def exp_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """Exp on Boxes: the value at the two ends, rounded outward (monotone_box).
    The arguments are those of exp_star_approx; `options` is not read."""
    f = _function(node.dtype)
    return [monotone_box(box, f) for box in sets]
