"""
ELU, CELU and SELU: a multiple of x above 0, and of exp(k x) - 1 up to 0.

    ELU    x above 0,          alpha (exp(x) - 1)          up to 0
    CELU   x above 0,          alpha (exp(x / alpha) - 1)  up to 0
    SELU   scale x above 0,    scale alpha (exp(x) - 1)    up to 0, with two fixed numbers

Write r x and a (exp(k x) - 1) with a at least 0. The function is increasing. Below 0
its slope is at most a k and its second derivative a k^2 exp(k x), which grows with
x, and above 0 they are r and 0. At 0 it has a kink, unless a k = r as in CELU. So
ELU is convex for alpha at most 1 and not for a larger one. The rules are those of
_curve.py, which need no convexity. They take every alpha of ELU from 0 on and every alpha
of CELU above 0. With a negative alpha ELU would fall below 0, and it is refused.

The numbers are those that torch uses in the type of the network
(n2v.reachability.registry.settings_in_type). torch multiplies x with 1 / alpha in
CELU and multiplies the two numbers of SELU once, both rounded to that type. The factor k
of CELU and the factor a of SELU are therefore intervals, which hold the
rounded number and the exact one.

Accuracy assumed: that of n2v.reachability.layers._exp_log.
"""

from functools import lru_cache
from typing import List, Tuple

import numpy as np

from n2v.config import resolve_lp_solver
from n2v.errors import UnsupportedError
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.reachability.layers._curve import SmoothFunction, curve_star, curve_zono, monotone_box, scaled_focus
from n2v.reachability.layers._exp_log import expm1_bounds
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.utils.ns_certificate import _div_dir, _mul_dir

# The numbers of torch's SELU.
SELU_ALPHA, SELU_SCALE = 1.6732632423543772848170429916717, 1.0507009873554804934193349852946


@lru_cache(maxsize=64)
def _unit(right: float, left: Tuple[float, float], rate: Tuple[float, float]) -> SmoothFunction:
    """right x above 0 and a (exp(k x) - 1) up to 0, for every a in `left` and every k in `rate`, which are the two
    ends of an interval. What is stated holds for each of these functions."""
    most, fastest = left[1], rate[1]

    def enclosure(x):
        below = np.minimum(x, 0.0)
        low = _mul_dir(most, expm1_bounds(_mul_dir(fastest, below, -1.0))[0], -1.0)
        high = _mul_dir(left[0], expm1_bounds(_mul_dir(rate[0], below, 1.0))[1], 1.0)
        return np.where(x > 0.0, _mul_dir(right, x, -1.0), low), np.where(x > 0.0, _mul_dir(right, x, 1.0), high)

    def curvature(p, q):
        # The added number covers an exp that underflows.
        with np.errstate(under='ignore', over='ignore'):
            bend = most * fastest * fastest * (np.exp(rate[0] * np.minimum(q, 0.0)) + 1e-300)
        return np.where(p >= 0.0, 0.0, bend)

    return SmoothFunction(
        value=lambda x: 0.5 * sum(enclosure(x)), enclosure=enclosure, curvature=curvature,
        steepness=max(right, float(_mul_dir(most, fastest, 1.0))), low=-most, high=np.inf, kinks=(0.0,),
        increasing=True, knots=None if fastest == 1.0 else scaled_focus(fastest))


def _elu_of(alpha: float) -> SmoothFunction:
    """ELU with this alpha."""
    if not 0.0 <= alpha < np.inf:
        raise UnsupportedError(f"ELU with alpha = {alpha:g}: n2v has a rule for an alpha of at least 0")
    return _unit(1.0, (alpha, alpha), (1.0, 1.0))


def _celu(alpha: float, inverse: float) -> SmoothFunction:
    """CELU with this alpha, where torch multiplies with `inverse` in place of 1 / alpha."""
    if not (0.0 < alpha < np.inf and 0.0 < inverse < np.inf):
        raise UnsupportedError(f"CELU with alpha = {alpha:g}: n2v has a rule for an alpha above 0")
    return _unit(1.0, (alpha, alpha), (min(inverse, float(_div_dir(1.0, alpha, -1.0))),
                                       max(inverse, float(_div_dir(1.0, alpha, 1.0)))))


def _celu_of(layer) -> SmoothFunction:
    """CELU with the `alpha` of the module, and the `inverse` that settings_in_type has set."""
    alpha, inverse = float(layer.alpha), getattr(layer, 'inverse', None)
    return _celu(alpha, (1.0 / alpha if alpha else np.inf) if inverse is None else inverse)


def _selu(scale: float, alpha: float, product: float) -> SmoothFunction:
    """SELU with these two numbers, where torch uses `product` in place of scale alpha."""
    return _unit(scale, (min(product, float(_mul_dir(scale, alpha, -1.0))), max(product, float(
        _mul_dir(scale, alpha, 1.0)))), (1.0, 1.0))


def elu_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """ELU on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: The ELU module; its `alpha` is read.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Not read.
        options: `smooth_method` and, with 'band', `ranges` are read as in
            _band.py. `lp_solver` is the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = _elu_of(float(layer.alpha))
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver, options) for star in sets]


def elu_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """ELU on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of elu_star_approx; `options` is not read."""
    f = _elu_of(float(layer.alpha))
    return [curve_zono(zono, f) for zono in sets]


def elu_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """ELU on Boxes: the value at the two ends, rounded outward (monotone_box).
    The arguments are those of elu_star_approx; `options` is not read."""
    f = _elu_of(float(layer.alpha))
    return [monotone_box(box, f) for box in sets]


def celu_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """CELU on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: The CELU module; its `alpha` is read, and `inverse` where settings_in_type has set it.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Not read.
        options: `smooth_method` and, with 'band', `ranges` are read as in
            _band.py. `lp_solver` is the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = _celu_of(layer)
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver, options) for star in sets]


def celu_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """CELU on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of celu_star_approx; `options` is not read."""
    f = _celu_of(layer)
    return [curve_zono(zono, f) for zono in sets]


def celu_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """CELU on Boxes: the value at the two ends, rounded outward (monotone_box).
    The arguments are those of celu_star_approx; `options` is not read."""
    f = _celu_of(layer)
    return [monotone_box(box, f) for box in sets]


def selu_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """SELU on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: The SELU module; `numbers` is read where settings_in_type has set it.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Not read.
        options: `smooth_method` and, with 'band', `ranges` are read as in
            _band.py. `lp_solver` is the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = _selu(*getattr(layer, 'numbers', (SELU_SCALE, SELU_ALPHA, SELU_SCALE * SELU_ALPHA)))
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver, options) for star in sets]


def selu_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """SELU on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of selu_star_approx; `options` is not read."""
    f = _selu(*getattr(layer, 'numbers', (SELU_SCALE, SELU_ALPHA, SELU_SCALE * SELU_ALPHA)))
    return [curve_zono(zono, f) for zono in sets]


def selu_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """SELU on Boxes: the value at the two ends, rounded outward (monotone_box).
    The arguments are those of selu_star_approx; `options` is not read."""
    f = _selu(*getattr(layer, 'numbers', (SELU_SCALE, SELU_ALPHA, SELU_SCALE * SELU_ALPHA)))
    return [monotone_box(box, f) for box in sets]
