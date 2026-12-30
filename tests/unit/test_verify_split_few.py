"""n2v.verify with 'split' for a large network of which few inputs change: bounds by forward passes.

The limit for the matrices of a network is lowered here, so that a small network counts as a large one.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.refine import decide

PIXELS = [17, 40, 41]


@pytest.fixture(autouse=True)
def large(monkeypatch):
    monkeypatch.setattr(decide, "_GRAPH_ENTRIES", 100)
    monkeypatch.setattr(decide, "_FEW", 10)


@pytest.fixture
def question():
    """A network with a maximum pool, an image in 32 bits, and the outputs over the box in which three pixels change."""
    torch.manual_seed(5)
    net = nn.Sequential(nn.Conv2d(1, 4, 3), nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(36, 12),
                        nn.ReLU(), nn.Linear(12, 2)).eval()
    rng = np.random.default_rng(0)
    lb = rng.random(64).astype(np.float32).astype(np.float64)
    ub = lb.copy()
    ub[PIXELS] += 0.5
    x = lb + (ub - lb) * rng.random((3000, 64))
    with torch.no_grad():
        y = net(torch.tensor(x, dtype=torch.float32).reshape(-1, 1, 8, 8)).numpy()
    return n2v.NeuralNetwork(net, input_size=(1, 8, 8)), lb, ub, y[:, 0].min(), y[:, 0].max()


def _below(limit):
    return n2v.HalfSpace(np.array([[1.0, 0.0]]), np.array([limit]))


def test_a_true_property_is_proved(question):
    net, lb, ub, least, most = question
    result = n2v.verify(net, n2v.Spec.from_box(lb, ub, _below(least - 0.05 * (most - least))), methods="split")
    assert result.verdict == "UNSAT", result.reason


def test_a_counterexample_is_confirmed_by_the_network(question):
    net, lb, ub, least, most = question
    result = n2v.verify(net, n2v.Spec.from_box(lb, ub, _below(least + 0.3 * (most - least))), methods="split")
    assert result.verdict == "SAT", result.reason
    x = result.counterexample.x
    assert (x >= lb).all() and (x <= ub).all()


def test_every_region_counts(question):
    net, lb, ub, least, most = question
    safe, unsafe = _below(least - 0.1 * (most - least)), _below(least + 0.3 * (most - least))
    regions = [n2v.InputRegion(lb, ub, part) for part in (safe, unsafe, safe)]
    result = n2v.verify(net, n2v.Spec(regions), methods="split")
    assert result.verdict == "SAT" and result.counterexample.region == 1
    assert n2v.verify(net, n2v.Spec(regions[::2]), methods="split").verdict == "UNSAT"


def test_numbers_of_64_bits_keep_their_proof(question):
    """The box of a proof then reaches from one 32-bit number to the next in every pixel."""
    net, lb, ub, least, most = question
    lb, ub = lb + 1e-10, ub + 1e-10
    result = n2v.verify(net, n2v.Spec.from_box(lb, ub, _below(least - 0.05 * (most - least))), methods="split")
    assert result.verdict == "UNSAT", result.reason


def test_many_inputs_that_change_are_refused(question):
    net, lb, _, least, _ = question
    result = n2v.verify(net, n2v.Spec.from_box(lb, lb + 0.5, _below(least)), methods="split")
    assert result.stages[0].outcome == "unsupported", result.reason
    assert "too large to split" in result.reason and "64 inputs change" in result.reason


def test_a_layer_that_is_read_wrongly_is_noticed(question, monkeypatch):
    net, lb, ub, least, most = question
    read = decide.image_layers

    def wrong(*args):
        layers = read(*args)
        layers.ops[-1].b[0] += 1.0
        return layers
    monkeypatch.setattr(decide, "image_layers", wrong)
    result = n2v.verify(net, n2v.Spec.from_box(lb, ub, _below(least - 0.05 * (most - least))), methods="split")
    assert result.stages[0].outcome == "unsupported" and "differ" in result.reason


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card")
def test_a_graphics_card_gives_the_same_answers(question):
    net, lb, ub, least, most = question
    for limit, verdict in ((least - 0.05 * (most - least), "UNSAT"), (least + 0.3 * (most - least), "SAT")):
        assert n2v.verify(net, n2v.Spec.from_box(lb, ub, _below(limit)), methods="split",
                          device="cuda").verdict == verdict
