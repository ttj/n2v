"""A network that is too large to split is turned down before its operations are read, which takes time and memory."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.errors import UnsupportedError
from n2v.refine import decide

BOX = [(np.zeros(16), np.ones(16))]


def _graph(zeros=0):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    with torch.no_grad():
        net[0].weight.view(-1)[:zeros] = 0.0
    return torch.fx.symbolic_trace(net.eval())


@pytest.fixture
def read(monkeypatch):
    calls, lower = [], decide.lower_graph
    monkeypatch.setattr(decide, "lower_graph", lambda *a, **k: calls.append(1) or lower(*a, **k))
    return calls


def test_it_is_turned_down_unread(monkeypatch, read):
    monkeypatch.setattr(decide, "_GRAPH_ENTRIES", 16 * 32 + 32 * 4 - 1)
    with pytest.raises(UnsupportedError, match="too large to split"):
        decide.read_graph(_graph(), (1, 16), BOX)
    assert not read


def test_zeros_do_not_count(monkeypatch, read):
    """A sparse matrix keeps only the other entries, so such a network may still fit."""
    monkeypatch.setattr(decide, "_GRAPH_ENTRIES", 16 * 32 + 32 * 4 - 1)
    assert decide.read_graph(_graph(zeros=200), (1, 16), BOX).inputs == 16 and read


def test_the_next_method_runs(monkeypatch):
    monkeypatch.setattr(decide, "_GRAPH_ENTRIES", 10)
    net = nn.Sequential(nn.Conv2d(1, 2, 3), nn.Tanh(), nn.Flatten(), nn.Linear(8, 1)).eval()
    spec = n2v.Spec.from_box(np.zeros(16), np.full(16, 0.01), n2v.HalfSpace([[1.0]], [-1000.0]))
    result = n2v.verify(n2v.NeuralNetwork(net, input_size=(1, 4, 4)), spec, methods=("split", "approx"))
    assert [stage.outcome for stage in result.stages] == ["unsupported", "UNSAT"]
    assert "too large to split" in result.stages[0].note
