"""`n2v.verify(..., device=...)`: the splits and the search run there, and the network that was given decides."""

import copy

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.refine.graph import GraphNet
from tests.unit.test_verify_split_formula import HOLDS, VIOLATED, _net, write  # noqa: F401 (a fixture)
from tests.unit.test_verify_split_pair import _EQUAL, _FAR, _network, _spec

CARD = pytest.param("cuda", marks=[
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card"),
    pytest.mark.filterwarnings("ignore:TRITON_DEFAULT_FP_FUSION")])
DEVICES = ["cpu", CARD]


def _images():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                         nn.Linear(64, 2)).eval()


def _question(net, away):
    """The first output at a point minus `away` is not reached within 0.01 of the point."""
    x = torch.full((1, 1, 8, 8), 0.5)
    y = net(x)[0, 0].item()
    return n2v.Spec.from_box(np.full(64, 0.49), np.full(64, 0.51), n2v.HalfSpace([[1.0, 0.0]], [y - away]))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("away, verdict", [(1.0, "UNSAT"), (-1.0, "SAT")])
def test_the_default_methods_answer_the_same(device, away, verdict):
    net = _images()
    before = copy.deepcopy(net.state_dict())
    handle = n2v.NeuralNetwork(net, input_size=(1, 8, 8))
    result = n2v.verify(handle, _question(net, away), device=device)
    assert result.verdict == verdict == n2v.verify(handle, _question(net, away)).verdict
    assert all(value.device.type == "cpu" and torch.equal(value, before[name])
               for name, value in net.state_dict().items())
    if verdict == "SAT":
        x = torch.as_tensor(np.asarray(result.counterexample.x), dtype=torch.float32).reshape(1, 1, 8, 8)
        np.testing.assert_array_equal(net(x).detach().numpy().ravel(), np.ravel(result.counterexample.y))


def test_the_splits_compute_there(monkeypatch):
    seen, on = [], GraphNet.on
    monkeypatch.setattr(GraphNet, "on", lambda self, device: seen.append(torch.device(device)) or on(self, device))
    net = _images()
    handle = n2v.NeuralNetwork(net, input_size=(1, 8, 8))
    assert n2v.verify(handle, _question(net, 1.0), methods="split", device="cpu:0").verdict == "UNSAT"
    assert seen and set(seen) == {torch.device("cpu:0")} != {torch.device("cpu")}


def test_the_given_network_confirms_what_the_copy_finds(monkeypatch):
    """The copy on the device computes something else here. Its counterexamples do not count, and the search goes on."""
    net = nn.Sequential(nn.Linear(2, 1)).eval()
    with torch.no_grad():
        net[0].weight.fill_(1.0)
        net[0].bias.zero_()
    moved = []

    def shifted(self, *args, **kwargs):
        moved.append(self)
        with torch.no_grad():
            self[0].bias.fill_(5.0)
        return self
    monkeypatch.setattr(nn.Sequential, "to", shifted)

    def ask(limit):
        return n2v.verify(net, n2v.Spec.from_box([-1, -1], [1, 1], n2v.HalfSpace([[-1.0]], [-limit])),
                          methods="falsify", device="cpu", seed=0)
    assert ask(3.0).verdict == "UNKNOWN" and moved and moved[0] is not net      # the copy reaches 7, the network 2
    result = ask(1.5)
    assert result.verdict == "SAT" and np.sum(result.counterexample.x) >= 1.5
    assert net[0].bias.item() == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_two_networks(tmp_path, device):
    models = {"f": _network(), "g": _network(0.02)}
    for limit, verdict in ((0.03, "UNSAT"), (0.015, "SAT")):
        spec = _spec(tmp_path, _FAR.format(limit), _EQUAL)
        assert n2v.verify(models, spec, methods="split", device=device).verdict == verdict


@pytest.mark.parametrize("device", DEVICES)
def test_a_property_with_a_product(tmp_path, device):
    path = tmp_path / "product.vnnlib"
    path.write_text("(vnnlib-version <2.0>)\n(declare-network N (declare-input X real [1,2]) (declare-output Y real "
                    "[1,1]))\n(assert (and (>= X[0,0] 1.0) (<= X[0,0] 2.0) (>= X[0,1] 1.0) (<= X[0,1] 2.0)))\n"
                    "(assert (>= (* X[0,0] Y[0,0]) 100.0))\n")
    assert n2v.verify(_network(), str(path), device=device).verdict == "UNSAT"


@pytest.mark.parametrize("device", ["nowhere", "meta", 3.5])
def test_a_device_that_cannot_compute_is_refused(device):
    spec = n2v.Spec.from_box([0, 0], [1, 1], n2v.HalfSpace([[1.0]], [0.0]))
    with pytest.raises(ValueError, match="device"):
        n2v.verify(_network(), spec, device=device)


def test_a_missing_card_is_named(monkeypatch):
    if torch.cuda.is_available():
        pytest.skip("this machine has a card")
    spec = n2v.Spec.from_box([0, 0], [1, 1], n2v.HalfSpace([[1.0]], [0.0]))
    with pytest.raises(ValueError, match="device 'cuda'"):
        n2v.verify(_network(), spec, device="cuda")


def test_the_input_size_of_a_network_that_is_elsewhere():
    """The trial run of the constructor goes where the network is."""
    net = nn.Linear(2, 1, device="meta").eval()
    assert n2v.NeuralNetwork(net, input_size=(2,)).input_size == (2,)


def test_falsify_takes_a_device():
    spec = n2v.Spec.from_box([-0.5, -0.5], [1, 0.3], n2v.HalfSpace([[-1.0]], [-0.5]))
    assert n2v.falsify(_network(), spec, device="cpu").verdict == "SAT"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("assertion, verdict", [(HOLDS, "UNSAT"), (VIOLATED, "SAT")])
def test_a_property_with_products_of_a_network_that_is_there(device, assertion, verdict, write):  # noqa: F811
    path = write(assertion)
    result = n2v.verify(_net().to(device), path)
    assert result.verdict == verdict and all("device" not in stage.note for stage in result.stages)
    if verdict == "SAT":
        x = torch.as_tensor(np.asarray(result.counterexample.x)).reshape(1, 2)
        np.testing.assert_allclose(_net()(x).detach().numpy().ravel(), np.ravel(result.counterexample.y), atol=1e-12)
        assert n2v.verify(_net().to(device), path, methods="falsify").verdict == "SAT"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("limit, verdict", [(0.03, "UNSAT"), (0.015, "SAT")])
def test_two_networks_that_are_there(tmp_path, device, limit, verdict):
    models = {"f": _network().to(device), "g": _network(0.02).to(device)}
    result = n2v.verify(models, _spec(tmp_path, _FAR.format(limit), _EQUAL))
    assert result.verdict == verdict and all("device" not in stage.note for stage in result.stages)
    if verdict == "SAT":
        path = _spec(tmp_path, _FAR.format(limit), _EQUAL)
        assert n2v.verify(models, path, methods="falsify").verdict == "SAT"
