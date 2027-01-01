"""The settings of a layer are numbers of the network's type.

PyTorch rounds the slope 0.01 of a LeakyReLU and the limit 0.1 of a Hardtanh to the number type of the network. In a
network of 32 bits they are the float32 numbers next to 0.01 and 0.1. With weights 1 and an input 1 or -1 nothing else
rounds, so the output is exactly this setting, and every set has to hold it.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import n2v
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.nn.reach import trace_model
from n2v.reachability.rule import NodeInputs
from n2v.sets import Box, Star, Zono
from n2v.utils.bounds_precomputation import compute_intermediate_bounds


class _Call(nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, x):
        return self.function(x)


class _Net(nn.Module):
    """Weight 1, the layer, weight 1."""

    def __init__(self, layer):
        super().__init__()
        self.first, self.layer, self.last = nn.Linear(1, 1, bias=False), layer, nn.Linear(1, 1, bias=False)
        nn.init.ones_(self.first.weight)
        nn.init.ones_(self.last.weight)

    def forward(self, x):
        return self.last(self.layer(self.first(x)))


_CASES = {
    "LeakyReLU": (lambda: nn.LeakyReLU(0.01), -1.0, -0.01),
    "leaky_relu": (lambda: _Call(lambda x: F.leaky_relu(x, 0.3)), -1.0, -0.3),
    "steep LeakyReLU": (lambda: nn.LeakyReLU(1.1), -1.0, -1.1),
    "Hardtanh, above": (lambda: nn.Hardtanh(-0.1, 0.7), 1.0, 0.7),
    "Hardtanh, below": (lambda: nn.Hardtanh(-0.1, 0.7), -1.0, -0.1),
    "hardtanh": (lambda: _Call(lambda x: F.hardtanh(x, -0.1, 0.7)), 1.0, 0.7),
    "clamp": (lambda: _Call(lambda x: torch.clamp(x, -0.1, 0.7)), 1.0, 0.7),
    "clamp, one limit": (lambda: _Call(lambda x: torch.clamp(x, min=-0.1)), -1.0, -0.1),
}


@pytest.mark.parametrize("width", [0.0, 2.0 ** -20], ids=["point", "box"])
@pytest.mark.parametrize("case", list(_CASES))
def test_no_proof_against_the_output_of_the_network(case, width):
    build, x, setting = _CASES[case]
    net = _Net(build()).eval()
    y = net(torch.tensor([[x]])).item()
    assert y == float(np.float32(setting)) != setting
    side = 1.0 if y > setting else -1.0
    unsafe = n2v.HalfSpace(np.array([[-side]]), np.array([-side * (setting + 2 * y) / 3]))     # y on this side
    spec = n2v.Spec.from_box(np.array([x - width]), np.array([x + width]), unsafe)
    for method in ("split", "backward", "approx", "exact"):
        assert n2v.verify(n2v.NeuralNetwork(net, input_size=(1,)), spec, methods=(method,)).verdict != "UNSAT", method


@pytest.mark.parametrize("layer, x", [(nn.LeakyReLU(0.01), -1.0), (nn.Hardtanh(-0.1, 0.7), 1.0)],
                         ids=["LeakyReLU", "Hardtanh"])
def test_a_network_without_weights_keeps_the_number(layer, x):
    """It runs in the type of its input. n2v hands out numbers of 64 bits, and there the setting is not rounded."""
    y, point = layer(torch.tensor([[x]], dtype=torch.float64)).item(), np.array([[x]])
    for kind in (Star, Zono, Box):
        found, = n2v.reach(n2v.NeuralNetwork(nn.Sequential(layer), input_size=(1,)), kind.from_bounds(point, point),
                           "approx")
        low, high = (float(np.reshape(end, -1)[0]) for end in found.bounds())
        assert low <= y <= high


@pytest.mark.parametrize("dtype", ["float32", "float64", None])
@pytest.mark.parametrize("kind, methods", [(Star, ("exact", "approx")), (Zono, ("approx",)), (Box, ("exact",))])
@pytest.mark.parametrize("layer, x, setting", [
    (nn.LeakyReLU(0.01), -1.0, -0.01), (nn.Hardtanh(-0.1, 0.7), 1.0, 0.7), (nn.Hardtanh(-0.1, 0.7), -1.0, -0.1)],
    ids=["LeakyReLU", "above", "below"])
def test_a_set_holds_the_setting_in_the_type_of_the_node(layer, x, setting, kind, methods, dtype):
    """Without a type the setting stays the number of the layer, as in a network of 64 bits."""
    wanted = float(np.float32(setting)) if dtype == "float32" else setting
    given = kind.from_bounds(np.array([[x]]), np.array([[x]]))
    for method in methods:
        if method == "exact" and isinstance(layer, nn.Hardtanh) and kind is Star:
            continue                                                # there is no exact rule for a clip of a star
        found, = reach_layer(layer, [given], method, node=NodeInputs(dtype=dtype))
        low, high = (float(np.reshape(end, -1)[0]) for end in found.bounds())
        assert low <= wanted <= high and high - low < 1e-12


@pytest.mark.parametrize("prepass", ["interval", "zonotope"])
@pytest.mark.parametrize("trace", [False, True], ids=["chain", "graph"])
def test_the_bounds_before_a_layer_use_the_setting_too(prepass, trace):
    """The input of the last layer is the slope itself, and the pass must not cut it off."""
    net = nn.Sequential(nn.Linear(1, 1, bias=False), nn.LeakyReLU(0.01), nn.Linear(1, 1, bias=False), nn.ReLU())
    nn.init.ones_(net[0].weight)
    nn.init.constant_(net[2].weight, -1.0)
    y = net(torch.tensor([[-1.0]])).item()
    assert y == float(np.float32(0.01))
    point = np.array([[-1.0]])
    model = trace_model(net) if trace else net
    found = compute_intermediate_bounds(model, Star.from_bounds(point, point), prepass, input_shape=(1,))
    low, high = (float(np.reshape(end, -1)[0]) for end in list(found.values())[-1])
    assert low <= y <= high and high - low < 1e-12


@pytest.mark.parametrize("method", ["approx", "exact", "split"])
def test_no_proof_with_a_slope_of_16_bits(method):
    """PyTorch multiplies numbers of 16 bits with the slope 0.1 in 32 bits. In 16 bits it is 2e-4 of its size away."""
    net = _Net(nn.LeakyReLU(0.1)).half()
    y = net(torch.tensor([[-5.0]]).half()).item()
    for g in (np.nextafter(y, 1), y + 1e-4 * abs(y)):
        spec = n2v.Spec.from_box([-5.0], [-5.0], n2v.HalfSpace(np.array([[1.0]]), np.array([[g]])))      # y is in it
        assert n2v.verify(net, spec, methods=method).verdict != "UNSAT"
        assert n2v.verify(net, spec).verdict != "UNSAT"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kind", [Star, Zono, Box])
def test_the_settings_in_16_bits(kind, dtype):
    """The slope in 32 bits, the limits of a clip in 16 bits, in a chain and in a graph, as the network computes."""
    for layer, x, setting in ((nn.LeakyReLU(0.1), -1.0, -float(np.float32(0.1))),
                              (nn.Hardtanh(-0.1, 0.7), 1.0, torch.tensor(0.7).to(dtype).item())):
        graph, point = _Net(layer).to(dtype), np.array([[x]])
        numbers = torch.arange(1, 1025).to(dtype) * -1
        if isinstance(layer, nn.LeakyReLU):
            assert torch.equal(layer(numbers), (numbers.double() * -setting).to(dtype))
        else:
            assert graph(torch.tensor(point).to(dtype)).item() == setting
        for net in (graph, nn.Sequential(graph.first, graph.layer, graph.last)):
            reached, = n2v.NeuralNetwork(net, input_size=(1,)).reach(kind.from_bounds(point, point), "approx")
            low, high = reached.bounds()
            assert np.ravel(low)[0] <= setting <= np.ravel(high)[0]
            assert np.ravel(high)[0] - np.ravel(low)[0] < 1e-9
