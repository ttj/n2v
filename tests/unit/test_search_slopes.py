"""The gradient attacks of `falsify` where the network has steps or ends in a softmax."""

import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.sets.halfspace import HalfSpace
from n2v.utils import falsify

F = sys.modules["n2v.utils.falsify"]
GRADIENT = ("pgd", "apgd")


class _Sign(nn.Module):
    def __init__(self, call=torch.sign):
        super().__init__()
        self.call = call

    def forward(self, x):
        return self.call(x)


def _signs(call=torch.sign):
    """Eight signs, each of the sum of eight inputs minus 5. The output is the sum of the signs."""
    net = nn.Sequential(nn.Linear(64, 8), _Sign(call), nn.Linear(8, 1))
    with torch.no_grad():
        net[0].weight.copy_(torch.kron(torch.eye(8), torch.ones(1, 8)))
        net[0].bias.fill_(-5.0)
        net[2].weight.fill_(1.0)
        net[2].bias.zero_()
    return net.eval()


def _sure(scale=200.0):
    """A softmax over (scale, scale * (x_1 + ... + x_8 - 6)). Away from the corner x = 1 it is 1 and 0, to the bit."""
    net = nn.Sequential(nn.Linear(8, 2), nn.Softmax(dim=1))
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[0.0] * 8, [scale] * 8]))
        net[0].bias.copy_(torch.tensor([scale, -6.0 * scale]))
    return net.eval()


ALL_POSITIVE = HalfSpace(np.array([[-1.0]]), np.array([[-8.0]]))        # y >= 8
SECOND_WINS = HalfSpace(np.array([[1.0, -1.0]]), np.array([[0.0]]))     # y_0 <= y_1


@pytest.mark.parametrize("call", [torch.sign, torch.Tensor.sign, lambda x: x.sign()],
                         ids=["function", "method", "call"])
@pytest.mark.parametrize("method", GRADIENT)
def test_a_network_of_signs_has_slopes(method, call):
    net, lb, ub = _signs(call), -np.ones(64), np.ones(64)
    assert falsify(net, lb, ub, ALL_POSITIVE, method="random", n_samples=2000, seed=0)[0] == 2
    result, found = falsify(net, lb, ub, ALL_POSITIVE, method=method, seed=0)
    assert result == 0
    x, y = found
    assert np.all(np.abs(x) <= 1) and np.all(x.reshape(8, 8).sum(axis=1) >= 5) and y.item() == 8.0


@pytest.mark.parametrize("method", GRADIENT)
def test_the_values_before_a_last_softmax_lead_the_way(method):
    result, found = falsify(_sure(), -np.ones(8), np.ones(8), SECOND_WINS, method=method, seed=0)
    assert result == 0
    x, y = found
    assert x.sum() >= 7 - 1e-6 and y.reshape(-1)[1] >= y.reshape(-1)[0]
    assert y.sum() == pytest.approx(1.0)                                # the output, not the values before it


@pytest.mark.parametrize("unsafe", [
    HalfSpace(np.array([[1.0, 0.0]]), np.array([[0.4]])),               # y_0 <= 0.4 compares with a number
    HalfSpace(np.array([[0.0, -1.0]]), np.array([[0.0]]))],             # y_1 >= 0 always holds
    ids=["a number", "one output"])
def test_other_properties_are_steered_by_the_output(unsafe):
    search = F._search(_sure(1.0), -np.ones(8), np.ones(8), unsafe, "as_written")
    rows = F._descent(search, None, 0.05)[3]
    x = torch.zeros(8, requires_grad=True)
    margin, hit = F._evaluate(search, x, rows)
    y = search.output(x.reshape(1, 8))[0].detach().double()
    G, g = torch.tensor(unsafe.G), torch.tensor(unsafe.g).reshape(-1)
    assert margin.item() == pytest.approx((G @ y - g).max().item(), abs=1e-6)
    assert (hit is not None) == (margin.item() <= 0)


class _Inside(nn.Module):
    """A softmax whose output goes on through a linear layer."""

    def __init__(self):
        super().__init__()
        self.last = nn.Linear(2, 2)

    def forward(self, x):
        return self.last(torch.softmax(x, dim=1))


def test_a_softmax_inside_the_network_is_not_the_last():
    torch.manual_seed(0)
    search = F._search(_Inside().eval(), -np.ones(2), np.ones(2), SECOND_WINS, "as_written")
    x = torch.tensor([0.3, -0.2], requires_grad=True)
    margin, _ = F._evaluate(search, x, F._descent(search, None, 0.05)[3])
    y = search.output(x.reshape(1, 2))[0]
    assert margin.item() == pytest.approx((y[0] - y[1]).item(), abs=1e-6)


class _Flattened(nn.Module):
    def forward(self, x):
        return torch.softmax(x, dim=1).reshape(-1, 2)


def test_a_view_of_the_softmax_is_still_the_last_step():
    net = nn.Sequential(_sure()[0], _Flattened()).eval()
    assert falsify(net, -np.ones(8), np.ones(8), SECOND_WINS, method="apgd", seed=0)[0] == 0


def test_the_slopes_change_no_value():
    """The runs of the attack and of the network agree, so a hit is one of the network as it is given."""
    net = _signs()
    search = F._search(net, -np.ones(64), np.ones(64), ALL_POSITIVE, "as_written")
    rows = F._descent(search, None, 0.05)[3]
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = torch.tensor(rng.uniform(0.2, 1, 64), dtype=torch.float32, requires_grad=True)
        margin, _ = F._evaluate(search, x, rows)
        assert margin.item() == 8 - net(x.reshape(1, -1)).item()


def test_the_default_search_finds_it():
    result = n2v.verify(_signs(), n2v.Spec.from_box(-np.ones(64), np.ones(64), ALL_POSITIVE), methods="falsify", seed=0)
    assert result.verdict == "SAT"
