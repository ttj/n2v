"""A 64-bit file whose SiLU onnxruntime merges into a node without a 64-bit version (issue #172)."""

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

import n2v
from n2v.errors import UnsupportedError
from n2v.utils.model_loader import compare_with_onnxruntime, load_onnx
from n2v.utils.onnx_validate import onnx_forward


def _file(path, operator="Sigmoid"):
    """W2 (z * sigmoid(z)) with z = x W1, in float64."""
    rng = np.random.default_rng(3)
    nodes = [helper.make_node("MatMul", ["x", "W1"], ["z"]), helper.make_node(operator, ["z"], ["s"]),
             helper.make_node("Mul", ["z", "s"], ["g"]), helper.make_node("MatMul", ["g", "W2"], ["y"])]
    ends = [helper.make_tensor_value_info(name, TensorProto.DOUBLE, [1, size]) for name, size in (("x", 3), ("y", 2))]
    graph = helper.make_graph(nodes, "silu", ends[:1], ends[1:], [
        numpy_helper.from_array(rng.normal(size=size), name) for name, size in (("W1", (3, 4)), ("W2", (4, 2)))])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path)
    return str(path)


def test_a_64_bit_silu_is_loaded_and_verified(tmp_path):
    """The file was refused with "Failed to find kernel for com.microsoft.QuickGelu"."""
    path = _file(tmp_path / "silu.onnx")
    load_onnx(path)
    spec = n2v.Spec.from_box([-.01] * 3, [.01] * 3, n2v.HalfSpace([[1., 0.]], [-1e3]))
    assert n2v.verify(path, spec).verdict == "UNSAT"


def test_a_counterexample_is_replayed_on_the_file(tmp_path):
    """The replay opens a session of its own."""
    path = _file(tmp_path / "silu.onnx")
    spec = n2v.Spec.from_box([-.01] * 3, [.01] * 3, n2v.HalfSpace([[1., 0.]], [1e3]))
    result = n2v.verify(path, spec)
    assert result.verdict == "SAT" and result.counterexample is not None
    x = np.linspace(-1.0, 1.0, 3)
    with torch.no_grad():
        expected = load_onnx(path)(torch.from_numpy(x).reshape(1, 3)).numpy().ravel()
    np.testing.assert_allclose(onnx_forward(path, x), expected, rtol=1e-12)


def test_a_file_that_onnxruntime_cannot_run_at_all_is_still_refused(tmp_path):
    """The second try must not hide a file that is wrong, and the message
    names what the first try met."""
    path = _file(tmp_path / "wrong.onnx", operator="NoSuchOperator")
    with pytest.raises(UnsupportedError, match="NoSuchOperator"):
        compare_with_onnxruntime(path, torch.nn.Identity())
