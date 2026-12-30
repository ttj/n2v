"""The search puts as many inputs into one forward as fit, not as many as a setting says.

A network can need a thousand times the memory of its input for the values inside. 500 images of 224 x 224 in one
forward of a VGG16 take more than 10 GB.
"""

import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.utils.falsify import falsify

search = sys.modules["n2v.utils.falsify"]       # n2v.utils also has the function under this name
WIDE = 1000


class _Wide(nn.Module):
    """x[0] by a sum over WIDE copies of the input. It notes the number of inputs of each forward."""

    def __init__(self, inside_a_function=False):
        super().__init__()
        self.seen, self.functional = [], inside_a_function
        self.widen, self.narrow = nn.Linear(2, WIDE, bias=False), nn.Linear(WIDE, 1, bias=False)
        with torch.no_grad():
            self.widen.weight.copy_(torch.tensor([[1.0, 0.0]]).expand(WIDE, 2))
            self.narrow.weight.fill_(1.0 / WIDE)

    def forward(self, x):
        self.seen.append(len(x))
        wide = x @ self.widen.weight.T if self.functional else self.widen(x)
        return self.narrow(wide)


BOX = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
NEVER, RARE = n2v.HalfSpace([[1.0]], [-2.0]), n2v.HalfSpace([[1.0]], [-0.95])


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("method, points", [("random", 500), ("square", 1000)])
def test_a_forward_holds_as_many_inputs_as_fit(monkeypatch, method, points, functional):
    """10 inputs have 40 kB of values in the widest layer, and the forward may take about four times that."""
    net = _Wide(functional).eval()
    monkeypatch.setattr(search, "_ROOM", 4 * 10 * WIDE * 4)
    assert falsify(net, *BOX, NEVER, method=method, n_samples=500, n_iters=1000)[0] == 2
    assert max(net.seen) == 10 and sum(net.seen) == points


def test_a_small_network_takes_all_of_them_at_once():
    net = _Wide().eval()
    assert falsify(net, *BOX, NEVER, method="random", n_samples=500)[0] == 2
    assert net.seen == [500]


def test_one_input_goes_in_whatever_it_takes(monkeypatch):
    net = _Wide().eval()
    monkeypatch.setattr(search, "_ROOM", 1)
    assert falsify(net, *BOX, NEVER, method="random", n_samples=7)[0] == 2
    assert net.seen == [1] * 7


@pytest.mark.parametrize("method", ["random", "square"])
def test_the_answer_does_not_depend_on_it(monkeypatch, method):
    found = falsify(_Wide().double().eval(), *BOX, RARE, method=method, seed=3)
    monkeypatch.setattr(search, "_ROOM", 4 * 10 * WIDE * 8)
    again = falsify(_Wide().double().eval(), *BOX, RARE, method=method, seed=3)
    assert found[0] == again[0] == 0
    np.testing.assert_array_equal(found[1][0], again[1][0])


def test_a_network_is_measured_once(monkeypatch):
    """A property with thousands of regions starts the search thousands of times."""
    net = _Wide().eval()
    monkeypatch.setattr(search, "_ROOM", 4 * 10 * WIDE * 4)
    for _ in range(5):
        falsify(net, *BOX, NEVER, method="random", n_samples=500)
    assert net.seen.count(1) == 1 and sum(net.seen) == 5 * 500


def test_a_network_that_takes_one_input_at_a_time_is_still_searched(monkeypatch):
    class One(_Wide):
        def forward(self, x):
            if len(x) != 1:
                raise RuntimeError("one input only")
            return super().forward(x)

    for room in (search._ROOM, 1):
        monkeypatch.setattr(search, "_ROOM", room)
        assert falsify(One().eval(), *BOX, RARE, method="random", seed=3)[0] == 0
