"""A network that is a single layer of torch.nn, without an nn.Sequential around it."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.errors import UnsupportedError
from n2v.nn import NeuralODE, reach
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


def test_a_neural_ode_alone_is_one_layer():
    """Like a KAN layer, it is not traced inside, and its sets are those of the network around it."""
    layer = NeuralODE(nn.Linear(2, 2).double(), time=1.0)
    box = n2v.Box(np.array([-1., 0.]), np.array([1., .5]))
    alone = n2v.reach(layer, box.to_star(), method='approx').bounds()
    inside = n2v.reach(nn.Sequential(layer), box.to_star(), method='approx').bounds()
    for a, b in zip(alone, inside):
        assert np.array_equal(a, b)
    points = np.random.default_rng(0).uniform([-1., 0.], [1., .5], (200, 2))
    out = layer(torch.from_numpy(points)).detach().numpy()
    low, high = (np.ravel(bound) for bound in alone)
    assert (low - 1e-6 <= out).all() and (out <= high + 1e-6).all()


def test_a_class_of_the_user_is_one_layer_once_it_is_listed(monkeypatch):
    """The step of docs/project/contributing.md for a module class outside torch.nn."""
    class Gate(nn.Module):
        def forward(self, x):
            return x if bool((x < 0).any()) else torch.relu(x)

    net = nn.Sequential(nn.Linear(2, 2), Gate())
    with pytest.raises(TypeError, match="torch.fx"):
        trace_model(net, [(1, 2)])
    monkeypatch.setattr(reach, 'WHOLE_LAYERS', reach.WHOLE_LAYERS + (Gate,))
    with pytest.raises(UnsupportedError, match="Gate"):
        n2v.reach(net, n2v.Star.from_bounds(-np.ones(2), np.ones(2)), method='approx')
