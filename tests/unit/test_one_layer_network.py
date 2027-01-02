"""A network that is a single layer of torch.nn, without an nn.Sequential around it."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.nn.reach import trace_model


@pytest.mark.parametrize("layer, shape", [
    (nn.Linear(3, 2), (3,)), (nn.ReLU(), (4,)), (nn.Conv2d(1, 2, 2), (1, 3, 3)), (nn.MaxPool2d(2), (1, 4, 4)),
    (nn.Sigmoid(), (3,)), (nn.Flatten(), (2, 3))], ids=lambda value: type(value).__name__)
def test_it_stays_one_layer(layer, shape):
    graph = trace_model(layer.eval())
    assert [node.op for node in graph.graph.nodes] == ["placeholder", "call_module", "output"]
    x = torch.randn(1, *shape)
    assert torch.equal(graph(x), layer(x))


def test_a_layer_without_a_rule_is_refused_by_its_name():
    spec = n2v.Spec.from_box([0, 0], [1, 1], n2v.HalfSpace(np.array([[1.0, 0.0]]), np.array([0.0])))
    result = n2v.verify(n2v.NeuralNetwork(nn.Hardshrink().eval()), spec, methods=("split", "approx"))
    assert result.verdict == "UNKNOWN" and "Hardshrink" in result.reason


@pytest.mark.parametrize("method", ["split", "backward", "approx", "exact"])
def test_every_method_takes_it(method):
    layer = nn.Linear(2, 1).double().eval()
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, -2.0]]))
        layer.bias.fill_(0.5)
    safe = n2v.HalfSpace(np.array([[-1.0]]), np.array([-1.6]))              # y >= 1.6, and y is at most 1.5
    assert n2v.verify(layer, n2v.Spec.from_box([0, 0], [1, 1], safe), methods=method).verdict == "UNSAT"
