"""Soundness: an LP optimum without a proof is no bound.

Every bound of a star is the optimum of an LP, moved outward to the value
that the multipliers of the solver prove. HiGHS gives multipliers with every
optimum. The tests replace it by a solver that is wrong and gives none: each
optimum lies inside the true range by 0.1 and a fifth of its size. A bound or
the phase of a neuron that rests on such a number is wrong, so the interval
estimate has to take its place.
"""

import contextlib

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.config import config_context
from n2v.nn import NeuralNetwork
from n2v.nn.kan_verify import _star_margin
from n2v.refine.tighten import neuron_bounds
from n2v.sets import HalfSpace, Hexatope, Octatope, Star
from n2v.utils import lpsolver


@contextlib.contextmanager
def _wrong_solver():
    """HiGHS with every optimum moved inward and without multipliers."""
    batch, single = lpsolver._optima_highspy, lpsolver._solve_lp_highspy

    def inward(value, minimize):
        shift = 0.1 + 0.2 * abs(value)
        return value + shift if minimize else value - shift

    def optima(objectives, A, b, lb, ub, flags, n):
        return [(value if value is None else inward(value, flag), status, False)
                for (value, status, _), flag in zip(batch(objectives, A, b, lb, ub, flags, n), flags)]

    def one(f, A=None, b=None, lb=None, ub=None, minimize=True):
        x, value, status, info = single(f, A, b, lb, ub, minimize)
        return x, value if value is None else inward(value, minimize), status, {**info, 'proven': False}

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lpsolver, '_optima_highspy', optima)
        patch.setattr(lpsolver, '_solve_lp_highspy', one)
        yield


def _star(finite_box=True):
    """x = a W + c over a in [-1, 1]^3 with the row a1 + a2 + a3 <= 1.5. Every entry of x has
    both signs, by a margin that the wrong solver hides."""
    c = np.array([0.95, -0.95, 0.4, 1.05])
    W = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.2, 0.05], [0.5, 0.35, 0.25]])
    ends = np.ones((3, 1))
    return Star(np.column_stack([c, W]), np.ones((1, 3)), np.array([[1.5]]),
                -ends if finite_box else None, ends if finite_box else None)


def _points(count=4000):
    a = np.random.default_rng(0).uniform(-1, 1, (count, 3))
    a = np.vstack([a, 2.0 * np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T - 1])
    a = a[a.sum(axis=1) <= 1.5]
    star = _star()
    return star.V[:, 0] + a @ star.V[:, 1:].T


@pytest.mark.parametrize('parallel', [False, True])
def test_the_bounds_of_a_star_hold_its_points(parallel):
    """Catches a bound that is the value of the solver where nothing proves it."""
    with config_context(), _wrong_solver():
        n2v.set_parallel(parallel, n_workers=2)
        lb, ub = _star().bounds()
    x = _points()
    assert np.all(x >= lb - 1e-12) and np.all(x <= ub + 1e-12)


@pytest.mark.parametrize('layer, method', [
    (nn.ReLU(), 'exact'), (nn.ReLU(), 'approx'), (nn.LeakyReLU(0.1), 'exact'), (nn.LeakyReLU(0.1), 'approx'),
    (nn.Sigmoid(), 'approx'), (nn.Tanh(), 'approx'), (nn.Hardtanh(), 'approx')],
    ids=lambda value: value if isinstance(value, str) else type(value).__name__)
def test_the_reachable_set_holds_every_output(layer, method):
    """Catches a neuron whose phase, or whose range, rests on a value that nothing proves."""
    with _wrong_solver():
        sets = NeuralNetwork(nn.Sequential(layer).double()).reach(_star(), method=method)
    x = _points(300)
    y = layer(torch.from_numpy(x)).numpy()
    outside = [point for point in y if not any(s.contains(point) for s in sets)]
    assert not outside, f"{len(outside)} of {len(y)} outputs lie outside, the first {outside[0]}"


def test_the_tightened_ranges_of_the_refinement_hold_the_points():
    """Catches the solver's value in the range of a neuron that decides where to split."""
    with _wrong_solver():
        lb, ub = (side.reshape(-1) for side in neuron_bounds(_star(), backend='lp_cpu'))
    x = _points()
    assert np.all(x >= lb - 1e-12) and np.all(x <= ub + 1e-12)


@pytest.mark.parametrize('kind', [Hexatope, Octatope])
def test_a_cut_keeps_every_point_of_the_half_space(kind):
    """Catches a cut of a hexatope or an octatope that rests on a value that nothing proves. No row of either set
    can hold this half-space, so the cut needs LPs."""
    row, bound = np.array([[1.0, 2.0, 0.5]]), np.array([[1.5]])
    with _wrong_solver():
        cut = kind.from_bounds(-np.ones(3), np.ones(3)).intersect_half_space(row, bound)
    x = np.random.default_rng(0).uniform(-1, 1, (4000, 3))
    x = x[(x @ row.T)[:, 0] <= 1.5 - 1e-9]
    lost = sum(not cut.contains(point, tol=1e-9) for point in x)
    assert lost == 0, f"{lost} of {len(x)} points of the cut set are lost"


def test_the_margin_of_a_kan_property_is_no_larger_than_at_the_points():
    """Catches a proof for a KAN that rests on a value that nothing proves."""
    unsafe = HalfSpace(np.array([[1.0, 1.0, 0.0, 0.0], [0.0, -1.0, 1.0, 0.0]]), np.array([[0.3], [0.2]]))
    with _wrong_solver():
        margin, _ = _star_margin(_star(), unsafe)
    assert margin <= (_points() @ unsafe.G.T - unsafe.g.reshape(-1)).max(axis=1).min() + 1e-12


def test_a_right_solver_loses_nothing():
    """The bounds of HiGHS come with a proof, so they stay the exact range up to their margin."""
    lb, ub = _star().bounds()
    x = _points()
    assert np.all(lb >= x.min(axis=0) - 1e-6) and np.all(ub <= x.max(axis=0) + 0.2)
    assert ub[3] == pytest.approx(1.05 + 0.5 + 0.35 - 0.125, abs=1e-6)       # the row binds here
