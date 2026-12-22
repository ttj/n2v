"""
LayerNorm and RMSNorm: a group of k entries divided by its size.

    LayerNorm   y_i = w_i c_i / sqrt(mean(c^2) + eps) + b_i  with  c = x - mean(x)
    RMSNorm     the same with  c = x

A group is k consecutive entries of the tensor in row-major order: the last
axes of the tensor are the normalized ones. The mean divides by k, not by
k - 1. Below, s is the root and y the quotient c / s, before w and b.

The range of y_i
    With S the sum of the squares of the other entries of the group,
    y_i = c_i / sqrt((c_i^2 + S) / k + eps). This rises with c_i; it falls
    with S where c_i > 0 and rises with S where c_i < 0. So its largest value
    over bounds of c_i and S is at the largest c_i and at one end of S.
    In a LayerNorm the c_i sum to 0, so c_i^2 = (sum of the others)^2
    <= (k - 1) S, that is S >= c_i^2 / (k - 1). With this lower bound of S,
    y_i still rises with c_i. It follows that |y_i| <= sqrt(k - 1) in a
    LayerNorm, and |y_i| <= sqrt(k) in an RMSNorm, however wide the input is.

Star
    The entries of c^2, the root and the quotient each get predicate
    variables: the rows of Pow, those of Sqrt, and McCormick rows for
    c = y s over the range above. All of them are over one predicate system,
    which starts with the variables and rows of the input, so what ties the
    numerator to the denominator is kept. The same chain written as separate
    nodes of a graph loses it: there the numerator and the denominator are
    two stars with different systems, which are put side by side.
    Where the rounding of the mean can reach eps (entries beyond about 1e4),
    the result is a star of the ranges alone.

Zono
    With m the middle of the range of 1 / s, y = m c + (1 / s - m) c: the
    generators of c times m, and a generator per entry for the rest. An entry
    whose range above is narrower than half of that gets its range alone.

Box
    The range of each entry.

Every step is rounded outward or carries a rounding radius. eps is the
number the network adds: torch converts it to the type of the tensor. Where
that type is not known, both numbers are covered.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np

from n2v.config import resolve_lp_solver
from n2v.errors import ModelError, UnsupportedError
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.nn.layer_ops.pow_reach import _pow_single_star
from n2v.reachability.layers._curve import _tight_ranges, curve_star
from n2v.reachability.layers._mccormick import mccormick_quotient
from n2v.reachability.layers._scale_shift import scale_shift
from n2v.reachability.layers.sqrt import SQRT
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.sets._rounding import widened
from n2v.utils.ns_certificate import _add_dir, _div_dir, _mul_dir, outward_center_radius


@dataclass(frozen=True)
class _Norm:
    """What a normalization layer computes.

    Attributes:
        size: k, the number of entries of a group.
        centered: Whether the mean is subtracted first (LayerNorm).
        eps: A lower and an upper bound of the number added to the mean of
            the squares, both positive.
        weight, bias: w and b, k entries each.
    """

    size: int
    centered: bool
    eps: Tuple[float, float]
    weight: np.ndarray
    bias: np.ndarray


# --------------------------------------------------------------------------- #
# Ranges                                                                        #
# --------------------------------------------------------------------------- #
def _sqrt_dir(x: np.ndarray, d: float) -> np.ndarray:
    """The square root rounded toward d * inf (numpy rounds it correctly)."""
    root = np.sqrt(x)
    return np.where((root == 0.0) | np.isinf(root), root, np.nextafter(root, d * np.inf))


def _sum_of_others(v: np.ndarray, d: float) -> np.ndarray:
    """Entry (g, i): the sum of v[g, j] over j != i, rounded toward d * inf."""
    before, after = np.zeros_like(v), np.zeros_like(v)
    for i in range(1, v.shape[1]):
        before[:, i] = _add_dir(before[:, i - 1], v[:, i - 1], d)
        after[:, -1 - i] = _add_dir(after[:, -i], v[:, -i], d)
    return _add_dir(before, after, d)


def _centered_bounds(lo: np.ndarray, hi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds of x_i - mean(x) = ((k - 1) x_i - (sum of the others)) / k over
    the box [lo, hi], arrays of one row per group."""
    k = float(lo.shape[1])
    low = _add_dir(_mul_dir(k - 1.0, lo, -1.0), -_sum_of_others(hi, 1.0), -1.0)
    high = _add_dir(_mul_dir(k - 1.0, hi, 1.0), -_sum_of_others(lo, -1.0), 1.0)
    return _div_dir(low, k, -1.0), _div_dir(high, k, 1.0)


def _squares(lo: np.ndarray, hi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds of c^2 over [lo, hi]."""
    near = np.where((lo <= 0.0) & (hi >= 0.0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
    far = np.maximum(np.abs(lo), np.abs(hi))
    return np.maximum(_mul_dir(near, near, -1.0), 0.0), _mul_dir(far, far, 1.0)


def _quotient_range(lo: np.ndarray, hi: np.ndarray, norm: _Norm) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds of y over bounds of c, arrays of one row per group (module
    docstring, "The range of y_i")."""
    k = float(norm.size)
    square_lo, square_hi = _squares(lo, hi)
    others_lo = np.maximum(_sum_of_others(square_lo, -1.0), 0.0)
    others_hi = _sum_of_others(square_hi, 1.0)
    cap = float(_sqrt_dir(np.float64(k - 1.0 if norm.centered else k), 1.0))

    def largest(c):
        """An upper bound of y where c is the largest value of its entry."""
        down, up = np.maximum(_mul_dir(c, c, -1.0), 0.0), _mul_dir(c, c, 1.0)
        least = np.maximum(others_lo, _div_dir(down, k - 1.0, -1.0)) if norm.centered else others_lo
        below = _sqrt_dir(_add_dir(_div_dir(_add_dir(down, least, -1.0), k, -1.0),
                                   norm.eps[0], -1.0), -1.0)
        above = _sqrt_dir(_add_dir(_div_dir(_add_dir(up, others_hi, 1.0), k, 1.0),
                                   norm.eps[1], 1.0), 1.0)
        value = _div_dir(c, np.where(c > 0.0, below, above), 1.0)
        return np.minimum(value, cap)

    return -largest(-lo), largest(hi)


def _root_range(lo: np.ndarray, hi: np.ndarray, norm: _Norm) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds of s over bounds of c, one number per group."""
    k = float(norm.size)
    ends = []
    for square, eps, d in zip(_squares(lo, hi), norm.eps, (-1.0, 1.0)):
        total = np.zeros(square.shape[0])
        for column in square.T:
            total = _add_dir(total, column, d)
        ends.append(_sqrt_dir(_add_dir(_div_dir(total, k, d), eps, d), d))
    return ends[0], ends[1]


# --------------------------------------------------------------------------- #
# The quotient of each set                                                      #
# --------------------------------------------------------------------------- #
def _centering(groups: int, k: int) -> np.ndarray:
    """The matrix of x -> x - mean(x) in every group. An entry is the float64
    number nearest to the exact one; the rounding radius of the affine map
    covers the step between them (_reduce, module docstring)."""
    block = np.full((k, k), -1.0 / k)
    np.fill_diagonal(block, (k - 1.0) / k)
    return np.kron(np.eye(groups), block)


def _quotient_star(star: Star, norm: _Norm, lp_solver: str) -> Star:
    """See the module docstring, "Star"."""
    k, groups = norm.size, star.dim // norm.size
    numerator = star.affine_map(_centering(groups, k)) if norm.centered else star
    a, b = _tight_ranges(numerator, lp_solver)
    low, high = (end.reshape(-1) for end in _quotient_range(
        a.reshape(groups, k), b.reshape(groups, k), norm))
    if not np.all(np.isfinite(a) & np.isfinite(b)):
        return Star.fresh_from_bounds(low.reshape(-1, 1), high.reshape(-1, 1))
    squares = _pow_single_star(numerator, 2, lp_solver)
    mean = squares.affine_map(np.kron(np.eye(groups), np.full((1, k), 1.0 / k)),
                              np.full(groups, norm.eps[0]))
    if norm.eps[1] > norm.eps[0]:
        mean = Star._trusted(mean.V, mean.C, mean.d, mean.predicate_lb, mean.predicate_ub,
                             rounding_radius=_add_dir(mean.rounding_radius, _add_dir(
                                 norm.eps[1], -norm.eps[0], 1.0), 1.0))
    if np.any(widened(*mean._stored_estimate(), mean.rounding_radius)[0] <= 0.0):
        return Star.fresh_from_bounds(low.reshape(-1, 1), high.reshape(-1, 1))
    root = curve_star(mean, SQRT, lp_solver)
    c, d = _tight_ranges(root, lp_solver)
    from_squares = _root_range(a.reshape(groups, k), b.reshape(groups, k), norm)
    c, d = np.maximum(c, from_squares[0]), np.minimum(d, from_squares[1])
    each = np.repeat(np.arange(groups), k)
    denominator = Star._trusted(root.V[each], root.C, root.d, root.predicate_lb, root.predicate_ub,
                                rounding_radius=root.rounding_radius[each])
    return mccormick_quotient(_over_system_of(numerator, root), denominator, lp_solver,
                              ranges=(a, b, c[each], d[each]), within=(low, high))


def _over_system_of(star: Star, longer: Star) -> Star:
    """The star over the predicate system of `longer`, which has to start
    with the variables and rows of the star. The new variables do not enter
    its entries."""
    n, rows = star.num_generators, star.C.shape[0]

    def starts_with(ends, own, missing):
        return np.array_equal(ends[:n], np.full((n, 1), missing) if own is None else own)
    same = (np.array_equal(longer.C[:rows, :n], star.C) and not np.any(longer.C[:rows, n:])
            and np.array_equal(longer.d[:rows], star.d)
            and (longer.predicate_lb is star.predicate_lb
                 or starts_with(longer.predicate_lb, star.predicate_lb, -np.inf))
            and (longer.predicate_ub is star.predicate_ub
                 or starts_with(longer.predicate_ub, star.predicate_ub, np.inf)))
    if not same:
        raise RuntimeError("the root of a normalization does not extend the system of its input")
    V = np.hstack([star.V, np.zeros((star.dim, longer.num_generators - n))])
    return Star._trusted(V, longer.C, longer.d, longer.predicate_lb, longer.predicate_ub,
                         rounding_radius=star.rounding_radius)


def _quotient_zono(zono: Zono, norm: _Norm) -> Zono:
    """See the module docstring, "Zono"."""
    k, groups = norm.size, zono.dim // norm.size
    numerator = zono.affine_map(_centering(groups, k)) if norm.centered else zono
    a, b = (np.asarray(end, dtype=np.float64).reshape(groups, k) for end in numerator.bounds())
    low, high = (end.reshape(-1) for end in _quotient_range(a, b, norm))
    root_low, root_high = _root_range(a, b, norm)
    least, most = _div_dir(1.0, root_high, -1.0), _div_dir(1.0, root_low, 1.0)
    middle = 0.5 * least + 0.5 * most
    off = np.maximum(_add_dir(most, -middle, 1.0), _add_dir(middle, -least, 1.0))
    each = np.repeat(np.arange(groups), k)
    scaled = scale_shift(numerator, middle[each], np.zeros(zono.dim))
    rest = _mul_dir(np.maximum(np.abs(a), np.abs(b)).reshape(-1), off[each], 1.0)
    center, half = outward_center_radius(low, high)
    keep = np.sum(np.abs(scaled.generators), axis=1) + rest <= 2.0 * half
    new_center = np.where(keep, np.asarray(scaled.center).reshape(-1), center)
    generators = np.hstack([np.where(keep[:, None], scaled.generators, 0.0),
                            np.diag(np.where(keep, rest, half))])
    return Zono._trusted(new_center.reshape(-1, 1), generators,
                         rounding_radius=np.where(keep, scaled.rounding_radius.reshape(-1), 0.0))


def _quotient_box(box: Box, norm: _Norm) -> Box:
    """See the module docstring, "Box"."""
    groups = (box.dim // norm.size, norm.size)
    lo = np.asarray(box.lb, dtype=np.float64).reshape(groups)
    hi = np.asarray(box.ub, dtype=np.float64).reshape(groups)
    if norm.centered:
        lo, hi = _centered_bounds(lo, hi)
    low, high = _quotient_range(lo, hi, norm)
    return Box(low.reshape(-1, 1), high.reshape(-1, 1))


# --------------------------------------------------------------------------- #
# The layer                                                                     #
# --------------------------------------------------------------------------- #
def _read(layer, node: NodeInputs) -> _Norm:
    """The numbers of a normalization layer: torch's nn.LayerNorm, or the
    module of an ONNX LayerNormalization whose scale and bias are operands of
    the node."""
    shape = node.shapes[0] if node.shapes else None
    if hasattr(layer, 'normalized_shape'):
        axes = tuple(int(n) for n in layer.normalized_shape)
        eps, weight, bias = layer.eps, layer.weight, getattr(layer, 'bias', None)
        weight, bias = (None if t is None else t.detach().cpu().numpy() for t in (weight, bias))
    else:
        if shape is None:
            raise UnsupportedError("LayerNorm needs the tensor shape of its input, which is not known")
        if node.position != 0 or any(isinstance(operand, list) for operand in node.operands):
            raise UnsupportedError("LayerNorm with a computed scale or bias has no rule")
        axes, eps = tuple(shape[layer.axis:]), layer.epsilon
        weight, bias = (tuple(node.operands) + (None, None))[:2]
    size = int(np.prod(axes))
    if size < 1 or (shape is not None and tuple(shape[len(shape) - len(axes):]) != axes):
        raise ModelError(f"LayerNorm over the last axes {axes} of a tensor of shape {shape}")
    if not eps > 0.0:
        raise UnsupportedError(f"LayerNorm with eps = {eps}: a group of equal entries has no quotient")

    def per_entry(values, default):
        if values is None:
            return np.full(size, default)
        return np.broadcast_to(np.asarray(values, dtype=np.float64), axes).reshape(-1)
    single = float(np.float32(eps))
    both = {'float32': (single, single), 'float64': (eps, eps)}.get(
        node.dtype, (min(eps, single), max(eps, single)))
    return _Norm(size, True, both, per_entry(weight, 1.0), per_entry(bias, 0.0))


def _normalized(layer, sets: List, node: NodeInputs, quotient) -> List:
    """The rule of every set type: quotient(set, norm), then the scale and
    the bias."""
    norm = _read(layer, node)
    record_layer_neurons(sets)
    out = []
    for s in sets:
        if s.dim % norm.size:
            raise ModelError(f"LayerNorm over {norm.size} entries of a set of dimension {s.dim}")
        groups = s.dim // norm.size
        weight, bias = np.tile(norm.weight, groups), np.tile(norm.bias, groups)
        if norm.centered and norm.size == 1:
            # x - mean(x) is 0
            s, weight = scale_shift(s, np.zeros(s.dim), np.zeros(s.dim)), np.zeros(s.dim)
        else:
            s = quotient(s, norm)
        out.append(scale_shift(s, weight, bias))
    return out


def layer_norm_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """LayerNorm on Stars: a star that holds the image (module docstring).

    Args:
        layer: nn.LayerNorm, or the module of an ONNX LayerNormalization.
        sets: The input Stars, flat.
        node: The tracked shape, the type of the network, and the scale and
            bias of an ONNX LayerNormalization.
        options: Only `lp_solver` is read: the solver of the LPs that give
            the ranges, None for the solver of the settings.

    Returns:
        One star per input star. The variables and rows of the input come
        first in it.

    Raises:
        UnsupportedError: A computed scale or bias, or eps = 0.
    """
    lp_solver = resolve_lp_solver(options.lp_solver)
    return _normalized(layer, sets, node, lambda s, norm: _quotient_star(s, norm, lp_solver))


def layer_norm_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """LayerNorm on Zonos: a zonotope that holds the image (module docstring).
    The arguments are those of layer_norm_star_approx; `options` is not read."""
    return _normalized(layer, sets, node, _quotient_zono)


def layer_norm_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """LayerNorm on Boxes: the range of each entry (module docstring). The
    arguments are those of layer_norm_star_approx; `options` is not read."""
    return _normalized(layer, sets, node, _quotient_box)
