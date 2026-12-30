"""A method that runs out of memory ends as a stage of `n2v.verify`, and the next one runs."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v._budget import out_of_memory


def _numpy():
    np.ones(2 ** 55)


def _torch():
    torch.ones(2 ** 55)


def _behind_another_error():
    try:
        np.ones(2 ** 55)
    except MemoryError as error:
        raise ValueError("no bounds for this layer") from error


_FULL = pytest.mark.parametrize("allocate", [_numpy, _torch, _behind_another_error])


@pytest.fixture
def question():
    """x + 1 for x in [0, 1], and the claim that it stays below 3."""
    net = nn.Sequential(nn.Linear(1, 1), nn.ReLU(), nn.Linear(1, 1)).double()
    with torch.no_grad():
        for p, value in zip(net.parameters(), (1.0, 1.0, 1.0, 0.0)):
            p.fill_(value)
    return net, n2v.Spec.from_box([0.0], [1.0], unsafe=n2v.HalfSpace([[-1.0]], [-3.0]))


def _fails_in_approx(monkeypatch, fails):
    from n2v._api import verify as module
    reach = module.reach_region

    def reach_region(net, region, config, *args, **kwargs):
        if config.method == "approx":
            fails()
        return reach(net, region, config, *args, **kwargs)
    monkeypatch.setattr(module, "reach_region", reach_region)


@_FULL
def test_what_counts_as_out_of_memory(allocate):
    with pytest.raises(Exception) as caught:
        allocate()
    assert out_of_memory(caught.value)


def test_other_errors_do_not_count():
    assert not out_of_memory(RuntimeError("mat1 and mat2 shapes cannot be multiplied"))
    assert not out_of_memory(ValueError("the memory format is not known"))


@_FULL
def test_the_next_method_runs(allocate, question, monkeypatch):
    _fails_in_approx(monkeypatch, allocate)
    result = n2v.verify(*question, methods=["approx", "exact"])
    assert [(s.method, s.outcome) for s in result.stages] == [("approx", "memory"), ("exact", "UNSAT")]
    assert result.verdict == "UNSAT" and result.stages[0].note


@_FULL
def test_without_another_method_the_answer_is_unknown(allocate, question, monkeypatch):
    _fails_in_approx(monkeypatch, allocate)
    result = n2v.verify(*question, methods="approx")
    assert result.verdict == "UNKNOWN" and result.counterexample is None
    assert "memory" in result.reason


def test_another_error_still_reaches_the_caller(question, monkeypatch):
    def fails():
        raise RuntimeError("a defect")
    _fails_in_approx(monkeypatch, fails)
    with pytest.raises(RuntimeError, match="a defect"):
        n2v.verify(*question, methods=["approx", "exact"])
