"""
HardSigmoid, min(max(a x + b, 0), 1), and HardSwish, x times the HardSigmoid with
a = 1/6 and b = 1/2. MobileNetV3 uses them.

HardSigmoid is linear between its two kinks, -b / a and (1 - b) / a. HardSwish is 0 up to
-3, x (x + 3) / 6 with the second derivative 1/3 from there to 3, and x above 3. Its least
value is -3/8, at -3/2, and its slope is largest just below 3, where it is 3/2. The
rules are those of _curve.py.

torch's HardSigmoid has a = 1/6, which is no float64 number, and the kinks of an
ONNX node need not be numbers either. So `a` and each kink are intervals. The two ends
of a kink are knots. Between them the function leaves its chord by at most `a` times the
width w, and the curvature 8 a / w makes the bend term of _curve.py that large.

The module of an ONNX node multiplies with `alpha` and adds `beta` as two numbers.
Next to an input of 16 bits torch may round such a number in more than one way, so
there only numbers of 16 bits are answered, as for a number in a call
(n2v.nn.function_calls).
"""

from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np
import torch

from n2v.config import resolve_lp_solver
from n2v.errors import UnsupportedError
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.reachability.layers._curve import SmoothFunction, curve_box, curve_star, curve_zono, monotone_box
from n2v.reachability.layers.silu import times_factor
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.utils.ns_certificate import _add_dir, _div_dir, _mul_dir

_SIXTH = (float(_div_dir(1.0, 6.0, -1.0)), float(_div_dir(1.0, 6.0, 1.0)))


@lru_cache(maxsize=64)
def _hard_sigmoid(slope: Tuple[float, float], offset: float) -> SmoothFunction:
    """min(max(a x + offset, 0), 1) for every a between the two ends of `slope`, which are above 0."""
    def enclosure(x):
        low = _add_dir(np.minimum(_mul_dir(slope[0], x, -1.0), _mul_dir(slope[1], x, -1.0)), offset, -1.0)
        high = _add_dir(np.maximum(_mul_dir(slope[0], x, 1.0), _mul_dir(slope[1], x, 1.0)), offset, 1.0)
        return np.clip(low, 0.0, 1.0), np.clip(high, 0.0, 1.0)

    kinks = []
    for level in (0.0, 1.0):
        ends = [float(_div_dir(_add_dir(level, -offset, d), a, d)) for d in (-1.0, 1.0) for a in slope]
        kinks.append((min(ends), max(ends)))

    def curvature(p, q):
        inside = np.zeros(np.shape(p), dtype=bool)
        for first, last in kinks:
            inside |= (p < last) & (q > first)
        with np.errstate(divide='ignore', over='ignore'):
            return np.where(inside & (q > p), 8.0 * slope[1] / (q - p), 0.0)

    return SmoothFunction(value=lambda x: 0.5 * sum(enclosure(x)), enclosure=enclosure, curvature=curvature,
                          steepness=slope[1], low=0.0, high=1.0, kinks=tuple(k for pair in kinks for k in pair),
                          increasing=True)


def _function(layer, dtype: Optional[str]) -> SmoothFunction:
    """The HardSigmoid of torch, or of an ONNX node with its `alpha` and `beta`, for an input of this type."""
    if not hasattr(layer, 'alpha'):
        return _hard_sigmoid(_SIXTH, 0.5)
    alpha, beta = float(layer.alpha), float(layer.beta)
    if not (0.0 < alpha < np.inf and np.isfinite(beta)):
        raise UnsupportedError(f"HardSigmoid with alpha = {alpha:g} and beta = {beta:g}: n2v has a rule for an alpha "
                               f"above 0")
    short = (torch.float16, torch.bfloat16) if dtype in ('float16', 'bfloat16') else ()
    if any(torch.tensor(value, dtype=kind).item() != value for value in (alpha, beta) for kind in short):
        raise UnsupportedError(f"HardSigmoid with alpha = {alpha:g} and beta = {beta:g} on numbers of the type "
                               f"{dtype}: torch may round the two in more than one way there")
    return _hard_sigmoid((alpha, alpha), beta)


def _hard_swish(x: np.ndarray):
    """x times bounds of min(max((x + 3) / 6, 0), 1)."""
    low, high = (np.clip(_div_dir(_add_dir(x, 3.0, d), 6.0, d), 0.0, 1.0) for d in (-1.0, 1.0))
    return times_factor(x, np.where(x >= 3.0, 1.0, low), np.where(x <= -3.0, 0.0, high))


HARD_SWISH = SmoothFunction(
    value=lambda x: 0.5 * sum(_hard_swish(x)), enclosure=_hard_swish, steepness=1.5, low=-0.375, high=np.inf,
    curvature=lambda p, q: np.where((p < 3.0) & (q > -3.0), 1.0 / 3.0, 0.0), kinks=(-3.0, 3.0))


def hard_sigmoid_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """HardSigmoid on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: The module; the `alpha` and the `beta` of an ONNX node are read.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Its `dtype` is read, the type of the input.
        options: `smooth_method` and, with 'band', `ranges` are read as in
            _band.py. `lp_solver` is the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = _function(layer, node.dtype)
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver, options) for star in sets]


def hard_sigmoid_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """HardSigmoid on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of hard_sigmoid_star_approx; `options` is not read."""
    f = _function(layer, node.dtype)
    return [curve_zono(zono, f) for zono in sets]


def hard_sigmoid_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """HardSigmoid on Boxes: the value at the two ends, rounded outward (monotone_box).
    The arguments are those of hard_sigmoid_star_approx; `options` is not read."""
    f = _function(layer, node.dtype)
    return [monotone_box(box, f) for box in sets]


def hard_swish_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """HardSwish on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: Not read: HardSwish has no parameter.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Not read.
        options: `smooth_method` and, with 'band', `ranges` are read as in
            _band.py. `lp_solver` is the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = HARD_SWISH
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver, options) for star in sets]


def hard_swish_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """HardSwish on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of hard_swish_star_approx; `options` is not read."""
    f = HARD_SWISH
    return [curve_zono(zono, f) for zono in sets]


def hard_swish_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """HardSwish on Boxes: the bounds of the function over the range of each entry (curve_box).
    The arguments are those of hard_swish_star_approx; `options` is not read."""
    f = HARD_SWISH
    return [curve_box(box, f) for box in sets]
