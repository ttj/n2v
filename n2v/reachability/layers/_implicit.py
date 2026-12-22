"""
The rules of an ImplicitStar that are not those of a Star.

Most rules of a flat Star select entries, scale and shift them, add two sets,
or enclose a smooth function by a band (_band.py). The functions they use take
an ImplicitStar as well, so the table names the same rules for it. The rules
here are the others: maps that a Star needs as a matrix, products and the
softmax, which read ranges, and ReLU, which has a band here and none on a Star.
"""

from typing import List

import numpy as np

from n2v.errors import UnsupportedError
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.nn.layer_ops.bilinear_matmul_reach import (
    _check_shapes,
    _concretize_bounds,
    _interval_matmul,
    _operand_shapes,
    _other_operand,
    _reject_unimplemented_mode,
    _require_finite_product,
)
from n2v.nn.layer_ops.linear_reach import _row_count
from n2v.nn.layer_ops.softmax_reach import _bounds, _resolve_axis, _tensor, correlated_row_softmax_bounds
from n2v.reachability.layers._band import curve_band, finite_ranges, product_band, softmax_band
from n2v.reachability.layers._curve import SmoothFunction
from n2v.reachability.layers._elementwise import scale_sets
from n2v.reachability.layers._parameters import float64_params
from n2v.reachability.layers._reduce import _reduce_sets
from n2v.reachability.layers._scale_shift import scale_shift
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import ImplicitStar
from n2v.sets._structured_maps import GroupedMap

_RELU = SmoothFunction(value=lambda x: np.maximum(x, 0.0), enclosure=lambda x: (np.maximum(x, 0.0),) * 2,
                       curvature=lambda p, q: np.zeros(np.shape(p)), steepness=1.0, low=0.0, high=np.inf,
                       kinks=(0.0,), increasing=True)


def relu_implicit_approx(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions) -> List[ImplicitStar]:
    """ReLU: two parallel lines around the graph over the range of each entry."""
    record_layer_neurons(sets)
    return [curve_band(s, _RELU, *finite_ranges(s, options)) for s in sets]


def linear_implicit_exact(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions) -> List[ImplicitStar]:
    """Linear on the last axis of the tensor: one matrix for all rows."""
    weight, bias = float64_params(layer)
    W, b = weight.numpy(), None if bias is None else bias.numpy()
    rows = _row_count(sets, node, W.shape[1], W.shape[0], 'linear_implicit_exact')
    return [_right_product(s, W, rows, None if b is None else np.tile(b, rows)) for s in sets]


def _right_product(s: ImplicitStar, W: np.ndarray, rows: int, b=None) -> ImplicitStar:
    """W applied to each of `rows` consecutive groups of entries, plus b."""
    if s.dim != rows * W.shape[1]:
        raise ValueError(f"a matrix of the shape {W.shape} on {rows} rows of a set of {s.dim} entries")
    if not np.all(np.isfinite(W)):
        raise ValueError("a weight is not finite")
    return s.mapped(GroupedMap(np.array(W)[None], copies=rows), b)


def _product_with_constant(s: ImplicitStar, node: NodeInputs) -> ImplicitStar:
    """x @ W or W @ x for a constant matrix W."""
    W = np.asarray(node.operands[0], dtype=np.float64)
    while W.ndim > 2 and W.shape[0] == 1:
        W = W[0]
    if not node.shapes or W.ndim != 2 or len(node.shapes[0]) < 2:
        raise UnsupportedError(
            f"MatMul of an ImplicitStar with a constant of shape {W.shape}: the rule takes one matrix "
            f"and a tensor of known shape with two axes or more")
    shape = _check_shapes(s.dim, node.shapes[0], "set")
    if node.position != 1:
        if shape[-1] != W.shape[0]:
            raise ValueError(f"MatMul shape mismatch: {shape} and {W.shape}")
        return _right_product(s, W.T, s.dim // W.shape[0])
    if shape[-2] != W.shape[1]:
        raise ValueError(f"MatMul shape mismatch: {W.shape} and {shape}")
    if not np.all(np.isfinite(W)):
        raise ValueError("a weight is not finite")
    # One group per column of every matrix of x.
    lead, columns = int(np.prod(shape[:-2])), shape[-1]
    read = np.arange(s.dim).reshape(lead, shape[-2], columns).swapaxes(1, 2).reshape(1, -1, shape[-2])
    made = np.arange(lead * W.shape[0] * columns).reshape(lead, W.shape[0], columns)
    return s.mapped(GroupedMap(W[None], made.swapaxes(1, 2).reshape(1, -1, W.shape[0]), read))


def matmul_implicit_approx(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions) -> List[ImplicitStar]:
    """MatMul with a constant matrix, or of two sets (_band.product_band).
    The arguments are those of matmul_star_approx."""
    other = _other_operand(node)
    if not isinstance(other, list):
        return [_product_with_constant(s, node) for s in sets]
    _reject_unimplemented_mode(node.arguments.get("mode", "concretize"))
    left_shape, right_shape = _operand_shapes(node)
    scale = float(node.constants.get("scale", 1.0))
    out = []
    for place, (a, b) in enumerate(zip(sets, other, strict=True)):
        ls, rs = _check_shapes(a.dim, left_shape, "left"), _check_shapes(b.dim, right_shape, "right")
        ranges = (*finite_ranges(a, options), *finite_ranges(b, options))
        low, high = _concretize_bounds(*ranges, ls, rs, 1.0)
        _require_finite_product("matmul_implicit_approx", place, ranges[:2], ranges[2:], low, high, "")
        product = product_band(a, b, ls, rs, ranges, low.reshape(-1), high.reshape(-1), _interval_matmul)
        out.append(product if scale == 1.0 else scale_shift(
            product, np.full(product.dim, scale), np.zeros(product.dim)))
    return out


def softmax_implicit_approx(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions) -> List[ImplicitStar]:
    """Softmax along one axis (_band.softmax_band). The arguments are those of
    softmax_star_approx."""
    shape, axis = _tensor(layer, node)
    out = []
    for s in sets:
        lo, hi = finite_ranges(s, options)
        low, high = _bounds(lo, hi, shape, axis)
        tensor = (1, s.dim) if shape is None else tuple(shape)
        out.append(softmax_band(s, tensor, _resolve_axis(axis, len(tensor)), lo, hi, low, high,
                                correlated_row_softmax_bounds))
    return out


def neg_implicit_exact(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions) -> List[ImplicitStar]:
    """Neg: every entry times -1."""
    return scale_sets(sets, np.array(-1.0))


def reduce_sum_implicit_exact(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions) -> List[ImplicitStar]:
    """ReduceSum: the matrix of the reduction."""
    return _reduce_sets(layer, sets, node, 'ReduceSum', None, ImplicitStar)


def reduce_mean_implicit_exact(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions) -> List[ImplicitStar]:
    """ReduceMean: the matrix of the reduction."""
    return _reduce_sets(layer, sets, node, 'ReduceMean', None, ImplicitStar)
