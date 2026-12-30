"""Inputs that move by no more than the rounding to 32 bits get no symbol of their own in the forward passes."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.nn.forward_bounds import ForwardSearch
from n2v.nn.reach import trace_model
from n2v.refine.image_layers import image_layers


@pytest.fixture
def question():
    torch.manual_seed(1)
    net = nn.Sequential(nn.Conv2d(1, 3, 3), nn.ReLU(), nn.Flatten(), nn.Linear(300, 2)).double().eval()
    x = np.random.default_rng(0).random(144) + 0.1
    lb, ub = x * (1 - 6e-8), x * (1 + 6e-8)
    ub[[5, 40]] += 0.1
    return net, image_layers(trace_model(net), (1, 1, 12, 12)), lb, ub


def test_the_bounds_hold_with_few_symbols(question):
    net, layers, lb, ub = question
    search = ForwardSearch(layers, most=10)
    G = np.vstack([np.eye(2), -np.eye(2)])
    low, line = search.bound(lb, ub, G, np.zeros(4))
    assert len(line) == 2                       # the other 142 inputs have no symbol
    rng = np.random.default_rng(1)
    corners = np.where(rng.random((2000, 144)) < 0.5, lb, ub)
    # The corner that is worst for each row, by the gradient at the middle.
    x = torch.tensor((lb + ub) / 2).reshape(1, 1, 12, 12).requires_grad_()
    for row in torch.tensor(G):
        slope, = torch.autograd.grad(net(x)[0] @ row, x)
        corners = np.vstack([corners, np.where(slope.numpy().reshape(-1) > 0, lb, ub)])
    with torch.no_grad():
        y = net(torch.tensor(corners).reshape(-1, 1, 12, 12)).numpy()
    least = (y @ G.T).min(0)
    assert (low.numpy() <= least).all() and (low.numpy() > least - 0.05).all()


def test_they_do_not_count_against_the_limit(question):
    _, layers, lb, ub = question
    G = np.array([[1.0, 0.0]])
    assert ForwardSearch(layers, most=10).prove(lb, ub, G, np.array([-100.0]))
    wide = ub.copy()
    wide[:20] += 0.01
    assert not ForwardSearch(layers, most=10).prove(lb, wide, G, np.array([-100.0]))


def test_their_widths_are_in_the_bound():
    """A sum of positive inputs has its least value where every input is least. A bound without the small widths would
    lie above it, by far more than the rounding."""
    net = nn.Sequential(nn.Flatten(), nn.Linear(144, 1)).double().eval()
    with torch.no_grad():
        net[1].weight.fill_(1.0)
        net[1].bias.fill_(0.0)
    lb = np.full(144, 1.0)
    ub = lb + 2.0 ** -23
    search = ForwardSearch(image_layers(trace_model(net), (1, 1, 12, 12)), most=10)
    low, line = search.bound(lb, ub, np.array([[1.0], [-1.0]]), np.zeros(2))
    assert len(line) == 0
    assert low[0] <= 144 and low[1] <= -144 * (1 + 2.0 ** -23)
    assert low[0] > 144 - 1e-9 and low[1] > -144 * (1 + 2.0 ** -23) - 1e-9
