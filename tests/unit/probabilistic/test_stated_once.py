"""The network and the property of `n2v.verify` go into every sampled method as they are."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v import NeuralNetwork, Spec
from n2v.probabilistic import (clopper_pearson_reach, clopper_pearson_verify, conformal_reach, flow_reach,
                               scenario_reach, scenario_verify)
from n2v.sets import Box, HalfSpace
from n2v.specs.types import InputRegion
from n2v.utils.verify_specification import verify_specification

LB, UB = -np.ones(3), np.ones(3)
FAST = {
    conformal_reach: dict(m=200, ell=199, epsilon=0.05, training_samples=200, seed=3),
    clopper_pearson_reach: dict(n_samples=400, training_samples=200, seed=3),
    scenario_reach: dict(n_samples=400, seed=3),
    flow_reach: dict(m=350, ell=349, epsilon=0.05, n_train=700, flow_epochs=2, seed=3),
}


def _module():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 2)).eval()


def _unsafe(limit):
    """The outputs with y0 >= limit."""
    return HalfSpace(np.array([[-1.0, 0.0]]), np.array([[-limit]]))


@pytest.mark.parametrize('limit, verdict', [(100.0, 'UNSAT'), (0.0, 'SAT')])
@pytest.mark.parametrize('method', [clopper_pearson_verify, scenario_verify])
def test_the_verify_functions_take_the_network_and_the_property(method, limit, verdict):
    """The answer is that for the module, the box and the unsafe set given one by one."""
    module, unsafe = _module(), _unsafe(limit)
    parts = method(module, Box(LB, UB), unsafe, n_samples=2000, tau=0.05, seed=1)
    whole = method(NeuralNetwork(module), Spec.from_box(LB, UB, unsafe), n_samples=2000, tau=0.05, seed=1)
    assert parts.verdict == whole.verdict == verdict
    assert (parts.epsilon_total, parts.delta_total) == (whole.epsilon_total, whole.delta_total)
    if verdict == 'SAT':
        np.testing.assert_array_equal(parts.counterexample_x, whole.counterexample_x)


@pytest.mark.parametrize('method', list(FAST), ids=lambda method: method.__name__)
def test_the_reach_functions_take_the_network_and_the_property(method):
    module = _module()
    parts = method(module, Box(LB, UB), **FAST[method])
    whole = method(NeuralNetwork(module), Spec.from_box(LB, UB, _unsafe(0.0)), **FAST[method])
    assert type(parts) is type(whole)
    if method is flow_reach:
        assert parts.threshold == whole.threshold
    else:
        np.testing.assert_array_equal(parts.lb, whole.lb)
        np.testing.assert_array_equal(parts.ub, whole.ub)


@pytest.mark.parametrize('method', list(FAST), ids=lambda method: method.__name__)
def test_a_network_on_images_gets_its_draws_as_images(method):
    """Catches flat draws handed to a network whose input has a shape."""
    torch.manual_seed(1)
    module = nn.Sequential(nn.Conv2d(1, 2, 2), nn.ReLU(), nn.Flatten(), nn.Linear(18, 2)).eval()
    spec = Spec.from_box(np.zeros((1, 4, 4)), np.ones((1, 4, 4)), _unsafe(100.0))
    network = NeuralNetwork(module, input_size=(1, 4, 4))
    found = method(network, spec, **FAST[method])
    assert found.dim == 2
    flat = method(nn.Sequential(nn.Unflatten(1, (1, 4, 4)), module).eval(), Box(np.zeros(16), np.ones(16)),
                  **FAST[method])
    if method is flow_reach:
        assert found.threshold == flat.threshold
    else:
        np.testing.assert_array_equal(found.lb, flat.lb)
        np.testing.assert_array_equal(found.ub, flat.ub)
    assert clopper_pearson_verify(network, spec, n_samples=500, tau=0.05, seed=1).verdict == 'UNSAT'


def test_one_statement_serves_a_proof_and_a_sample():
    """The same two objects go into n2v.verify and into a sampled method, and both find the violation."""
    network, spec = NeuralNetwork(_module().double()), Spec.from_box(LB, UB, _unsafe(0.0))
    for found in (n2v.verify(network, spec, methods='falsify', seed=0).counterexample.x,
                  clopper_pearson_verify(network, spec, n_samples=2000, seed=0).counterexample_x):
        found = np.asarray(found).reshape(-1)
        assert np.all(found >= LB) and np.all(found <= UB)
        with torch.no_grad():
            assert network.model(torch.as_tensor(found)[None])[0, 0] >= 0.0


def _several():
    return Spec((InputRegion(LB, UB, _unsafe(0.0)), InputRegion(LB, 0 * UB, _unsafe(0.0))))


def _with_asserts():
    return Spec((InputRegion(LB, UB, _unsafe(0.0)),), assertions=[('and',)])


@pytest.mark.parametrize('spec, words', [(_several, '2 input regions'), (_with_asserts, 'asserts')])
@pytest.mark.parametrize('method', [clopper_pearson_verify, scenario_verify, *FAST], ids=lambda m: m.__name__)
def test_a_property_that_one_box_does_not_state_is_refused(method, spec, words):
    """Catches a share for the first region that is read as one for the property."""
    with pytest.raises(ValueError, match=words):
        method(NeuralNetwork(_module()), spec())


@pytest.mark.parametrize('method', [clopper_pearson_verify, scenario_verify])
def test_the_unsafe_set_is_given_once(method):
    with pytest.raises(TypeError, match='unsafe set'):
        method(_module(), Spec.from_box(LB, UB, _unsafe(0.0)), _unsafe(0.0))
    with pytest.raises(TypeError, match='unsafe set'):
        method(_module(), Box(LB, UB))


@pytest.mark.parametrize('method', [conformal_reach, clopper_pearson_reach, scenario_reach],
                         ids=lambda method: method.__name__)
def test_the_verdict_of_a_sampled_box_carries_its_share(method):
    """Catches an UNSAT that rests on a sample and does not say so."""
    box = method(_module(), Box(LB, UB), **FAST[method])
    safe = verify_specification([box], _unsafe(100.0))
    assert (safe.verdict, safe.epsilon_total, safe.delta_total) == ('UNSAT', box.epsilon, box.confidence)
    open_ = verify_specification([box], _unsafe(0.0))
    assert (open_.verdict, open_.epsilon_total, open_.delta_total) == ('UNKNOWN', None, None)


def test_the_verdict_of_a_proof_carries_no_share():
    safe = verify_specification([Box(np.zeros(2), np.ones(2))], _unsafe(100.0))
    assert (safe.verdict, safe.epsilon_total, safe.delta_total) == ('UNSAT', None, None)


@pytest.mark.parametrize('method', ['split', 'backward'])
def test_check_support_names_the_call_that_decides_for_a_whole_question(method):
    with pytest.raises(ValueError, match=f"n2v.verify\\(model, spec, methods='{method}'\\)"):
        n2v.check_support(_module(), method=method)
