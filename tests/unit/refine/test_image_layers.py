"""PyTorch networks as layers for the proofs with forward passes (n2v.refine.image_layers).

The layers must be the same function as the network, and must say which weights are rounded results. A network with a
part that the reader does not know is refused.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from n2v.errors import UnsupportedError
from n2v.nn.forward_bounds import ForwardSearch
from n2v.nn.reach import trace_model
from n2v.refine.image_layers import image_layers


class _Function(nn.Module):
    def __init__(self, function, **parts):
        super().__init__()
        self.function, self.parts = function, nn.ModuleDict(parts)

    def forward(self, x):
        return self.function(x, self.parts)


def _residual(x, m):
    x = F.relu(m["bn"](m["first"](x)))
    x = F.relu(m["second"](x) + m["short"](x), inplace=True)
    return m["last"](x.view(x.size(0), -1))


def _networks():
    torch.manual_seed(3)
    return {
        "pooled": ((2, 7, 9), nn.Sequential(
            nn.Conv2d(2, 3, 3, stride=(2, 1), padding=(1, 0)), nn.ReLU(inplace=True), nn.MaxPool2d((2, 3), stride=2),
            nn.Flatten(), nn.Dropout(), nn.Linear(18, 5), nn.ReLU(), nn.Linear(5, 2))),
        "residual": ((2, 6, 6), _Function(
            _residual, first=nn.Conv2d(2, 3, 3, padding=1), bn=nn.BatchNorm2d(3),
            second=nn.Conv2d(3, 4, 3, stride=2, padding=1, bias=False), short=nn.Conv2d(3, 4, 1, stride=2),
            last=nn.Linear(36, 3))),
        "means of blocks": ((2, 4, 6), nn.Sequential(
            nn.Conv2d(2, 3, 1), nn.ReLU(), nn.AvgPool2d(2), nn.Flatten(), nn.Linear(18, 2))),
        "means that overlap": ((2, 5, 5), nn.Sequential(
            nn.Conv2d(2, 3, 1), nn.ReLU(), nn.AvgPool2d(3, stride=1, padding=1), nn.Flatten(), nn.Linear(75, 2))),
        "mean of all": ((2, 5, 4), nn.Sequential(
            nn.Conv2d(2, 3, 2), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))),
        "moved": ((2, 3, 4), _Function(
            lambda x, m: m["last"](F.relu(m["conv"](x.transpose(2, 3))).flatten(1)[:, 3:15]),
            conv=nn.Conv2d(2, 2, 2), last=nn.Linear(9, 2))),
        "constants": ((1, 3, 3), _Function(
            lambda x, m: m["last"](torch.flatten(F.relu(m["conv"]((x - 0.5) / 0.3) * 2.0 + 0.25), 1)),
            conv=nn.Conv2d(1, 2, 2), last=nn.Linear(8, 2))),
        "differences": ((1, 3, 3), _Function(
            lambda x, m: m["last"](torch.flatten(0.75 - F.relu(m["conv"](x) - m["other"](x)), 1)),
            conv=nn.Conv2d(1, 2, 2), other=nn.Conv2d(1, 2, 2), last=nn.Linear(8, 2))),
        "ends in an image": ((2, 4, 4), nn.Sequential(nn.Conv2d(2, 1, 3), nn.ReLU())),
    }


def _read(shape, net):
    net = net.double().eval()
    with torch.no_grad():
        for part in net.modules():
            if isinstance(part, nn.BatchNorm2d):
                part.running_mean.uniform_(-1, 1)
                part.running_var.uniform_(0.5, 2)
    return image_layers(trace_model(net), (1, *shape)), net


@pytest.mark.parametrize("name", _networks())
def test_the_layers_are_the_network(name):
    shape, net = _networks()[name]
    layers, net = _read(shape, net)
    x = torch.randn(16, *shape, dtype=torch.float64)
    with torch.no_grad():
        expected = torch.cat([net(row[None]).reshape(1, -1) for row in x])
        got = layers.forward(x)[len(layers.shapes) - 1]
    assert layers.shapes[-1] == (expected.shape[1],)
    assert torch.allclose(got, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", _networks())
def test_the_bounds_hold_and_a_true_property_is_proved(name):
    shape, net = _networks()[name]
    layers, net = _read(shape, net)
    size = int(np.prod(shape))
    rng = np.random.default_rng(1)
    lb = rng.random(size)
    ub = lb.copy()
    ub[rng.choice(size, 3, replace=False)] += 0.2
    points = lb + (ub - lb) * rng.random((400, size))
    with torch.no_grad():
        y = torch.cat([net(torch.tensor(row).reshape(1, *shape)).reshape(1, -1) for row in points]).numpy()
    G = np.vstack([np.eye(y.shape[1]), -np.eye(y.shape[1])])
    low, _ = ForwardSearch(layers).bound(lb, ub, G, np.zeros(len(G)))
    assert (low.numpy() <= (y @ G.T).min(0) + 1e-12).all()
    assert ForwardSearch(layers).prove(lb, ub, G, (y @ G.T).min(0) - 0.05)
    assert not ForwardSearch(layers).prove(lb, ub, G, (y @ G.T).min(0) + 0.05, seconds=20)


def test_a_rounded_weight_is_marked():
    """The bounds add the error of a weight only where the layer says that it has one."""
    layers, _ = _read(*_networks()["residual"])
    assert [op.exact for op in layers.ops if op.kind == "scale"] == [False]
    assert all(op.exact for op in layers.ops if op.kind in ("conv", "linear"))
    layers, _ = _read(*_networks()["means that overlap"])
    assert [op.exact for op in layers.ops if op.kind == "conv"] == [True, False]
    layers, _ = _read(*_networks()["constants"])
    assert [op.exact for op in layers.ops if op.kind == "scale"] == [True, False, True, True]       # - / * +


def test_the_shift_of_a_normalization_knows_both_of_its_parts():
    """b - m w is small when the two are close, and its rounding is not."""
    net = nn.Sequential(nn.BatchNorm2d(1)).double().eval()
    with torch.no_grad():
        net[0].weight.fill_(2.0)
        net[0].bias.fill_(300.0)
        net[0].running_mean.fill_(150.0)
        net[0].running_var.fill_(1.0 - net[0].eps)
    scale, = (op for op in image_layers(trace_model(net), (1, 1, 2, 2)).ops if op.kind == "scale")
    assert scale.b.abs().max() < 1e-9 and scale.size.min() > 599


def _written(x, m):
    y = m["conv"](x)
    z = y.view(-1)
    y.mul_(1.0 + 1e-6)
    return z


class _Computed(nn.Module):
    """A factor that the network computes from a stored number, and rounds."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, 2, 1, 1))

    def forward(self, x):
        return x * (self.weight * 0.1)


@pytest.mark.parametrize("shape, net, words", [
    ((2, 4, 4), nn.Conv2d(2, 2, 2, groups=2), "groups"),
    ((2, 4, 4), nn.Conv2d(2, 2, 2, dilation=2), "dilation"),
    ((2, 4, 4), nn.Conv2d(2, 2, 3, padding=1, padding_mode="circular"), "circular"),
    ((2, 4, 4), nn.Conv2d(2, 2, 3, padding="same"), "same"),
    ((2, 5, 5), nn.MaxPool2d(2, ceil_mode=True), "MaxPool2d"),
    ((2, 5, 5), nn.MaxPool2d(3, padding=1), "MaxPool2d"),
    ((2, 5, 5), nn.MaxPool2d(2, dilation=2), "MaxPool2d"),
    ((2, 5, 5), nn.AvgPool2d(2, ceil_mode=True), "AvgPool2d"),
    ((2, 5, 5), nn.AvgPool2d(3, padding=1, count_include_pad=False), "AvgPool2d"),
    ((2, 4, 4), nn.AvgPool2d(2, divisor_override=3), "AvgPool2d"),
    ((2, 4, 4), nn.Sigmoid(), "Sigmoid"),
    ((2, 4, 4), nn.Linear(4, 2), "Linear"),
    ((2, 4, 4), _Function(lambda x, m: x * x), "two values"),
    ((2, 4, 4), _Function(lambda x, m: x + x[:, :1]), "shapes"),
    ((2, 4, 4), _Function(lambda x, m: x.abs()), "abs"),
    ((2, 4, 4), _Function(_written, conv=nn.Conv2d(2, 2, 2)), "in place"),
    ((2, 4, 4), _Computed(), "no stored number"),
], ids=lambda value: value if isinstance(value, str) else None)
def test_what_is_not_covered_is_refused(shape, net, words):
    with pytest.raises(UnsupportedError, match=words):
        image_layers(trace_model(nn.Sequential(net).eval()), (1, *shape))


@pytest.mark.parametrize("layer", [nn.ZeroPad2d(1), nn.Hardtanh(-1.0, 40.0)], ids=["new zeros", "a limit"])
def test_a_module_that_should_move_entries_must_not_calculate(layer, monkeypatch):
    """The entries are followed by their numbers, 0 to 31 here. A new 0 looks like the first of them, and a limit of 40
    keeps all of them. So other values take the same way."""
    monkeypatch.setattr("n2v.refine.image_layers._MOVES", (type(layer),))
    with torch.no_grad(), pytest.raises(UnsupportedError, match="calculates"):
        image_layers(trace_model(nn.Sequential(layer).eval()), (1, 2, 4, 4))


def test_a_normalization_in_training_is_refused():
    graph = trace_model(nn.Sequential(nn.Conv2d(2, 3, 1), nn.BatchNorm2d(3)).eval())
    graph.train()
    with pytest.raises(UnsupportedError, match="BatchNorm2d"):
        image_layers(graph, (1, 2, 4, 4))


def test_dropout_in_training_is_refused():
    graph = trace_model(nn.Sequential(nn.Conv2d(2, 3, 1), nn.Dropout(0.0)).eval())
    graph.train()                               # with p = 0 it changes nothing, so only the mode tells
    with pytest.raises(UnsupportedError, match="Dropout"):
        image_layers(graph, (1, 2, 4, 4))


@pytest.mark.parametrize("number", [float("inf"), 1e-310])
def test_a_weight_that_64_bits_do_not_hold_well_is_refused(number):
    net = nn.Conv2d(1, 1, 1).double()
    with torch.no_grad():
        net.weight.fill_(number)
    with pytest.raises(UnsupportedError, match="finite, or nearly 0"):
        image_layers(trace_model(nn.Sequential(net).eval()), (1, 1, 2, 2))
