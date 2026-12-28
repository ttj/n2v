"""The reach methods "split" and "forward" of the VNN-COMP runner: they hand the network of the file, the proof box and
the property to ``n2v.nn.conv_bounds`` or ``n2v.nn.forward_bounds``, and say unsat only on a proof of every region."""
import os
import sys

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))), "vnncomp"))
import vnncomp_runner as R  # noqa: E402

from n2v.nn import conv_bounds, forward_bounds  # noqa: E402

ENGINES = {"split": conv_bounds.Search, "forward": forward_bounds.ForwardSearch}

A = np.array([[1.0, -1.0], [0.5, 1.0], [-1.0, 0.25]], dtype=np.float32)
B = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]], dtype=np.float32)


def _net(path, kind="Relu"):
    """y = B f(A x), with f the ReLU or another function."""
    nodes = [helper.make_node("Gemm", ["x", "A"], ["h"], transB=1), helper.make_node(kind, ["h"], ["r"]),
             helper.make_node("Gemm", ["r", "B"], ["y"], transB=1)]
    graph = helper.make_graph(nodes, "net", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
                              [numpy_helper.from_array(A, "A"), numpy_helper.from_array(B, "B")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)], ir_version=7), path)
    return str(path)


def _spec(path, unsafe, boxes=((0.1, 0.3),)):
    """x0, x1 in one of the boxes, and the unsafe set."""
    lines = [f"(declare-const {v} Real)" for v in ("X_0", "X_1", "Y_0", "Y_1")]
    if len(boxes) == 1:
        lines += [f"(assert (>= X_{i} {boxes[0][0]}))\n(assert (<= X_{i} {boxes[0][1]}))" for i in (0, 1)]
    else:
        lines.append("(assert (or " + " ".join("(and " + " ".join(
            f"(>= X_{i} {lo}) (<= X_{i} {up})" for i in (0, 1)) + ")" for lo, up in boxes) + "))")
    path.write_text("\n".join(lines + [f"(assert {u})" for u in unsafe]) + "\n")
    return str(path)


@pytest.fixture(params=sorted(ENGINES))
def engine(monkeypatch, request):
    """The name of the method. No splits of layer chains or over the graph come before it."""
    monkeypatch.setattr(R, "_split_stages", lambda chain: ())
    monkeypatch.setattr(R, "_graph_of", lambda *a: None)
    monkeypatch.setattr(R, "get_config", lambda *a, **k: {
        "reach_methods": [(request.param, {"seconds": 5})], "n_rand": 50, "falsify_method": "random"})
    return request.param


def _values(boxes=((0.1, 0.3),), n=201):
    t = np.concatenate([np.linspace(lo, up, n) for lo, up in boxes])
    x = np.stack(np.meshgrid(t, t), -1).reshape(-1, 2)
    return np.maximum(x @ A.T, 0) @ B.T


@pytest.mark.parametrize("shift,result", [(0.01, "unsat"), (-0.01, "sat")])
def test_the_answer_follows_the_largest_output(tmp_path, engine, shift, result):
    top = _values()[:, 0].max() + shift
    answer = R.verify_instance(_net(tmp_path / "n.onnx"), _spec(tmp_path / "s.vnnlib", [f"(>= Y_0 {top})"]), "any",
                               workers=1)
    assert answer["result"] == result
    # the forward passes come before the search, and the middle of a part of the box can be a counterexample
    order = ["falsify", "split"][:2 if result == "unsat" else 1] if engine == "split" else ["forward"]
    assert [s["method"] for s in answer["stages"]] == order


def _outcome(answer, method):
    """The outcome of the one stage with this method."""
    outcome, = [s["outcome"] for s in answer["stages"] if s["method"] == method]
    return outcome


def test_an_and_of_two_outputs(tmp_path, engine):
    """Each output reaches its threshold somewhere, but never both at once."""
    y = _values()
    t = (y[:, 0].min() + y[:, 0].max()) / 2
    other = y[y[:, 0] <= t, 1].max() + 0.02
    assert y[:, 1].max() > other
    answer = R.verify_instance(_net(tmp_path / "n.onnx"), _spec(
        tmp_path / "s.vnnlib", [f"(<= Y_0 {t})", f"(>= Y_1 {other})"]), "any", workers=1)
    assert answer["result"] == R.RESULT_UNSAT


def test_every_region_has_to_be_proved(tmp_path, engine, monkeypatch):
    """Two boxes. The engine says yes to the first and no to the second."""
    boxes = ((0.1, 0.2), (0.3, 0.4))
    spec, calls = _spec(tmp_path / "s.vnnlib", [f"(>= Y_0 {_values(boxes)[:, 0].max() + 1})"], boxes), []

    def prove(self, lb, ub, G, g, cases, seconds):
        calls.append((lb, ub))
        return len(calls) % 2 == 1
    net = _net(tmp_path / "n.onnx")
    assert R.verify_instance(net, spec, "any", workers=1)["result"] == R.RESULT_UNSAT
    monkeypatch.setattr(ENGINES[engine], "prove", prove)
    answer = R.verify_instance(net, spec, "any", workers=1)
    assert answer["result"] == R.RESULT_UNKNOWN and len(calls) == 2
    # the ends of the box are the 32-bit numbers that the checker reads
    assert calls[0][0].ravel().tolist() == [float(np.float32(0.1))] * 2


def test_an_error_or_an_unknown_layer_is_no_proof(tmp_path, engine, monkeypatch):
    spec = _spec(tmp_path / "s.vnnlib", ["(>= Y_0 100.0)"])
    answer = R.verify_instance(_net(tmp_path / "t.onnx", "Tanh"), spec, "any", workers=1)
    assert answer["result"] == R.RESULT_UNKNOWN and _outcome(answer, engine) == "unsupported"

    def fail(self, *args, **more):
        raise RuntimeError("no memory")
    monkeypatch.setattr(ENGINES[engine], "prove", fail)
    answer = R.verify_instance(_net(tmp_path / "n.onnx"), spec, "any", workers=1)
    assert answer["result"] == R.RESULT_UNKNOWN and _outcome(answer, engine) == "error"


def test_a_point_that_the_file_does_not_confirm_is_no_counterexample(tmp_path, engine, monkeypatch):
    """The engine says that the middle of the box is unsafe, but the outputs of the file are safe."""
    if engine == "split":
        pytest.skip("it gives no points")

    def prove(self, lb, ub, *rows, **more):
        self.witness = (np.ravel(lb) + np.ravel(ub)) / 2
        return False
    monkeypatch.setattr(ENGINES[engine], "prove", prove)
    spec = _spec(tmp_path / "s.vnnlib", ["(>= Y_0 100.0)"])
    answer = R.verify_instance(_net(tmp_path / "n.onnx"), spec, "any", workers=1)
    assert answer["result"] == R.RESULT_UNKNOWN and [s["method"] for s in answer["stages"]] == ["forward", "falsify"]


@pytest.mark.parametrize("category,method", [
    ("cifar100_2024", "split"), ("tinyimagenet_2024", "split"), ("vggnet16_2022", "forward")])
def test_the_categories_use_it(category, method):
    assert (method, {}) in R.get_config(category, "x.onnx", "y.vnnlib")["reach_methods"]


def test_the_time_left_limits_the_search(tmp_path, engine, monkeypatch):
    """The search ends before the alarm of the runner, also in the second of two regions."""
    seen = []

    def prove(self, lb, ub, *rows, seconds=float("inf"), **options):
        seen.append(seconds)
        return True
    monkeypatch.setattr(R, "get_config", lambda *a, **k: {
        "reach_methods": [(engine, {})], "n_rand": 50, "falsify_method": "random"})
    monkeypatch.setattr(ENGINES[engine], "prove", prove)
    spec = _spec(tmp_path / "s.vnnlib", ["(>= Y_0 100)"], boxes=((0.1, 0.3), (0.5, 0.6)))
    R._arm_timeout(40)
    try:
        assert R.verify_instance(_net(tmp_path / "n.onnx"), spec, "any", workers=1)["result"] == "unsat"
    finally:
        R._disarm_timeout()
    assert len(seen) == 2 and 0 < seen[1] < seen[0] < 40
