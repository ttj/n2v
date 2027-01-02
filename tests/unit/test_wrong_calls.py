"""A call with a wrong argument names the argument and what to pass instead."""

import re

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.sets import HalfSpace, ImageStar, Star


def _net(inputs=2, outputs=1):
    return nn.Sequential(nn.Linear(inputs, 4), nn.ReLU(), nn.Linear(4, outputs))


def _spec(inputs=2, outputs=1):
    return n2v.Spec.from_box(np.zeros(inputs), np.ones(inputs), HalfSpace(np.ones((1, outputs)), np.array([-1e6])))


_BOX = Star.from_bounds(np.zeros(2), np.ones(2))


def test_reach_takes_the_methods_of_layers_in_its_config():
    """The refusal of an exact run names the call that works."""
    net = nn.Sequential(nn.Linear(2, 2), nn.Sigmoid())
    with pytest.raises(n2v.UnsupportedError) as refusal:
        n2v.reach(net, _BOX, "exact")
    call = re.search(r"config=(n2v\.ReachConfig\(.*?\}\))", str(refusal.value))[1]
    assert call == "n2v.ReachConfig(method='exact', layer_methods={'Sigmoid_2': 'approx'})"
    assert len(n2v.reach(net, _BOX, "exact", config=eval(call, {"n2v": n2v}))) == 1


@pytest.mark.parametrize("wrong", [_BOX, "Star", None, np.ndarray, HalfSpace])
def test_check_support_takes_the_class_of_a_set(wrong):
    with pytest.raises(TypeError, match="set_type must be the class of an input set, such as n2v.Star"):
        n2v.check_support(_net(), set_type=wrong)
    assert n2v.check_support(nn.Sequential(nn.Conv2d(1, 1, 2)), set_type=ImageStar).supported


@pytest.mark.parametrize("wrong", [{"Linear": "typo"}, {"Linear_1": None}, {0: "exact"}])
def test_check_support_reads_layer_methods_as_the_config_does(wrong):
    with pytest.raises(ValueError, match="maps a layer reference or a layer type to 'exact' or 'approx'"):
        n2v.check_support(_net(), layer_methods=wrong)


@pytest.mark.parametrize("size", [3, 3.0, np.int64(3)])
def test_the_size_of_a_patch_is_a_pair(size):
    with pytest.raises(TypeError, match=r"size must be the pair \(height, width\) of the patch in pixels, got"):
        n2v.perturbations.Occlusion(np.zeros((1, 5, 5)), size)


_METHODS = ["falsify", "split", "backward", "approx", "exact"]


@pytest.mark.parametrize("methods", ["falsify", ("falsify", "split", "approx"), None])
@pytest.mark.parametrize("given", [1, 3])
def test_a_property_with_another_count_of_inputs(methods, given):
    with pytest.raises(ValueError, match=f"the property has {given} inputs? and the network does not run on"):
        n2v.verify(_net(), _spec(inputs=given), **({} if methods is None else {"methods": methods}))


def test_a_network_of_images_without_an_input_size_is_told_how_to_give_it():
    """The refusal of PyTorch names the shape that a convolution wants, and not where n2v takes it. A network whose
    input size is known gets no such hint."""
    spec, hint = _spec(inputs=16), r"n2v\.NeuralNetwork\(model, input_size=\(channels, height, width\)\)"
    net = nn.Sequential(nn.Conv2d(1, 2, 3), nn.ReLU(), nn.Flatten(), nn.Linear(8, 1)).eval()
    with pytest.raises(ValueError, match=rf"the network does not run on them: Expected 3D .*{hint}"):
        n2v.verify(net, spec)
    assert n2v.verify(n2v.NeuralNetwork(net, input_size=(1, 4, 4)), spec, methods="approx").verdict == "UNSAT"


@pytest.mark.parametrize("methods", ["falsify", None])
def test_a_property_with_another_count_than_the_input_size(methods):
    message = r"the input_size \(2,\) of the network has 2 entries, and the given input has 3"
    with pytest.raises(ValueError, match=message):
        n2v.verify(n2v.NeuralNetwork(_net(), input_size=(2,)), _spec(inputs=3),
                   **({} if methods is None else {"methods": methods}))


@pytest.mark.parametrize("method", ["split", "backward", "approx", "exact"])
@pytest.mark.parametrize("given", [1, 3])
def test_a_proof_for_another_count_of_inputs_says_that_the_network_does_not_run(method, given):
    """Without the search the answer is UNKNOWN, because a network that wants another shape fails in the same way."""
    result = n2v.verify(_net(), _spec(inputs=given), methods=method)
    assert result.verdict == "UNKNOWN" and re.search("does not run|inputs|shape", result.reason), result.reason


@pytest.mark.parametrize("methods", _METHODS + [("falsify", "split", "backward", "approx")])
@pytest.mark.parametrize("columns", [1, 3])
def test_a_property_with_another_count_of_outputs(methods, columns):
    with pytest.raises(ValueError, match=f"the unsafe set has {columns} columns? and the network has 2 outputs"):
        n2v.verify(_net(outputs=2), _spec(outputs=columns), methods=methods)


def test_an_error_of_the_network_itself_is_not_renamed():
    """The network runs on an input with the count of the property, and fails at other ones."""
    class Fails(nn.Module):
        def forward(self, x):
            if x.any():
                raise RuntimeError("a failure of its own")
            return x

    with pytest.raises(RuntimeError, match="a failure of its own"):
        n2v.verify(Fails(), _spec(outputs=2), methods="falsify")


@pytest.mark.parametrize("methods", _METHODS + [("falsify", "split", "backward", "approx")])
def test_the_search_for_a_wrong_count_leaves_a_training_network_alone(methods):
    """Catches a run of the network in an error path, which would change the statistics of its BatchNorm."""
    net = nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Linear(4, 1)).train()
    before = {name: value.clone() for name, value in net.state_dict().items()}
    with pytest.raises(n2v.UnsupportedError, match="training mode"):
        n2v.verify(net, _spec(inputs=3), methods=methods)
    assert net.training and all(torch.equal(value, before[name]) for name, value in net.state_dict().items())
