"""n2v.unsafe_share: a proof for one part of the box, samples for the rest, and bounds on the share of unsafe inputs."""

import sys
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v import HalfSpace, Spec
from n2v.errors import UnsupportedError

module = sys.modules['n2v._api.unsafe_share']


def linear(W):
    W = torch.as_tensor(W, dtype=torch.float64)
    layer = nn.Linear(W.shape[1], W.shape[0], dtype=torch.float64)
    layer.weight.data = W
    layer.bias.data = torch.zeros(W.shape[0], dtype=torch.float64)
    return layer


def diamond():
    """y = |x1| + |x2|. On [-1, 1]^2, y <= 1/2 is a diamond with 1/8 of the area."""
    absolute = linear([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    return nn.Sequential(absolute, nn.ReLU(), linear([[1., 1., 1., 1.]])).eval()


def random_net(seed, n=3, h=12, out=2):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, out)).double().eval()


BELOW_HALF = HalfSpace(np.array([[1.0]]), np.array([0.5]))
SQUARE = (-np.ones(2), np.ones(2))


def test_range_holds_the_known_share_and_is_narrower_than_plain_sampling():
    r = n2v.unsafe_share(diamond(), Spec.from_box(*SQUARE, BELOW_HALF), max_parts=4000, seconds=60, draws=20_000)
    plain = n2v.probabilistic.certify_verdicts(['SAT'] * 2500 + ['UNSAT'] * 17_500, 1e-3)
    assert r.lower <= 0.125 <= r.upper and r.upper - r.lower < (plain.upper - plain.lower) / 2
    assert r.confidence == 0.999 and not r.proved and 0.125 <= r.open_share < 0.25


def test_the_range_misses_the_share_as_rarely_as_promised():
    """200 runs with beta 0.2. More than 60 misses would have a chance below 0.001 if the promise holds."""
    spec = Spec.from_box(*SQUARE, BELOW_HALF)
    runs = [n2v.unsafe_share(diamond(), spec, max_parts=60, seconds=60, draws=300, beta=0.2, seed=s)
            for s in range(200)]
    assert sum(not r.lower <= 0.125 <= r.upper for r in runs) <= 60
    assert len({r.unsafe_draws for r in runs}) > 5                      # the seeds matter


def test_a_full_proof_gives_the_share_zero():
    r = n2v.unsafe_share(diamond(), Spec.from_box(np.full(2, 0.5), np.ones(2), BELOW_HALF), seconds=20)
    assert r.proved and r.lower == r.upper == r.open_share == 0 and r.draws == 0 and r.counterexample is None
    assert 'proved' in str(r)


def test_no_violation_found_is_no_proof():
    """The unsafe set is the single point 0. No draw hits it, and no proof is possible."""
    at_zero = HalfSpace(np.array([[1.0]]), np.array([0.0]))
    r = n2v.unsafe_share(diamond(), Spec.from_box(*SQUARE, at_zero), max_parts=200, seconds=60, draws=1000)
    assert not r.proved and r.lower == 0 < r.upper < r.open_share and r.unsafe_draws == 0
    assert 'UNSAT' not in str(r) and 'no proof' in str(r)


def test_counterexample_is_replayed_and_inside_the_box():
    net = diamond()
    r = n2v.unsafe_share(net, Spec.from_box(*SQUARE, BELOW_HALF), max_parts=50, seconds=60, draws=500)
    assert np.all(np.abs(r.counterexample) <= 1) and net(torch.as_tensor(r.counterexample)[None]).item() <= 0.5


def test_open_parts_and_proved_parts_fill_the_box_exactly():
    q = module._question(diamond(), Spec.from_box(*SQUARE, BELOW_HALF))
    parts = module._split(q, seconds=60, max_parts=777, wave=64)
    assert parts.proved_share + parts.open_share() == Fraction(1) and 0 < parts.proved_share < 1


@pytest.mark.parametrize('seed', range(6))
def test_no_unsafe_input_in_a_proved_part(seed):
    """Every unsafe point of a dense set of draws from the whole box lies in an open part."""
    net, rng = random_net(seed), np.random.default_rng(seed)
    y = net(torch.as_tensor(rng.uniform(-1, 1, (4000, 3)))).detach().numpy()
    tenth = np.quantile(y[:, 0] - y[:, 1], 0.1)
    spec = Spec.from_box(-np.ones(3), np.ones(3), HalfSpace(np.array([[1.0, -1.0]]), np.array([tenth])))
    q = module._question(net, spec)
    parts = module._split(q, seconds=60, max_parts=2000, max_open=10**6, wave=128, device='cpu')
    grid = rng.integers(0, 2**53, (20_000, 3))
    unsafe, _ = module._decide(q, module._points(q, grid), 'cpu')
    shift = 53 - parts.depth
    inside = ((grid[unsafe][:, None] >> shift) == parts.index).all(-1).any(1)
    assert unsafe.sum() > 500 and inside.all()


def test_points_of_a_part_lie_in_its_box_even_for_ugly_bounds():
    """The box of a part and its points come from one monotone formula, so rounding can't push a point out."""
    rng = np.random.default_rng(0)
    lb = rng.normal(size=4) * 10.0 ** rng.integers(-8, 8, 4)
    ub = lb + np.abs(rng.normal(size=4)) * 10.0 ** rng.integers(-12, 3, 4)
    q = module._Question(None, None, None, None, lb, ub)
    depth = rng.integers(0, 54, (500, 4))
    index = rng.integers(0, 2**53, (500, 4)) >> (53 - depth)
    low, high = module._box(q, index, depth)
    for _ in range(50):
        x = module._points(q, (index << (53 - depth)) + (rng.integers(0, 2**53, (500, 4)) >> depth))
        assert (low <= x).all() and (x <= high).all() and (lb <= x).all() and (x <= ub).all()


def test_no_part_reaches_beyond_the_box():
    """ub - lb rounds up to 1 here, and lb + 1 = 0 lies above ub."""
    q = module._Question(None, None, None, None, np.array([-1.0]), np.array([-1e-17]))
    whole = np.zeros((1, 1), dtype=np.int64)
    assert module._box(q, whole, whole) == (-1.0, -1e-17)


def test_draws_follow_the_size_of_the_parts():
    """Parts with 1/2, 1/4 and 1/8 of the box get draws in the ratio 4 : 2 : 1."""
    parts = module._Parts(np.array([[0], [2], [6]]), np.array([[1], [2], [3]]), Fraction(1, 8), 3)
    grid = module._draw(parts, 70_000, np.random.default_rng(0))
    share = np.bincount(np.searchsorted([2**52, 3 * 2**51, 7 * 2**50], grid[:, 0], side='right'), minlength=4) / 70_000
    assert share[3] == 0 and np.allclose(share[:3], [4 / 7, 2 / 7, 1 / 7], atol=0.01)


def test_the_two_smallest_possible_parts_get_the_same_number_of_draws():
    parts = module._Parts(np.array([[0, 0], [5, 7]]), np.full((2, 2), 31), Fraction(0), 1)
    grid = module._draw(parts, 10_000, np.random.default_rng(0))
    assert parts.weights().tolist() == [1, 1] and 4700 < (grid[:, 0] >= 5 * 2**22).sum() < 5300


def test_rounding_error_of_a_run_is_bounded():
    """Against exact arithmetic with fractions."""
    net = random_net(3, h=6)
    q = module._question(net, Spec.from_box(-np.ones(3), np.ones(3), HalfSpace(np.eye(2), np.zeros(2))))
    x = np.random.default_rng(1).uniform(-1, 1, (30, 3))
    value, error = module._outputs(q, torch.as_tensor(x))
    for row, v, e in zip(x, value.numpy(), error.numpy()):
        z = [Fraction(float(t)) for t in row]
        for layer in net:
            if isinstance(layer, nn.ReLU):
                z = [max(t, Fraction(0)) for t in z]
            else:
                rows = zip(layer.weight.tolist(), layer.bias.tolist())
                z = [sum((Fraction(w) * t for w, t in zip(ws, z)), Fraction(b)) for ws, b in rows]
        assert all(abs(Fraction(float(a)) - t) <= Fraction(float(b)) for a, t, b in zip(v, z, e))
        assert e.max() < 1e-12


def test_a_run_within_its_rounding_error_counts_only_for_the_upper_end():
    """y = x - x is 0 in exact arithmetic, and the unsafe set y <= 0 touches it: unsafe by a margin of nothing."""
    net = nn.Sequential(linear([[1.], [1.]]), linear([[1 / 3, -1 / 3]])).eval()
    spec = Spec.from_box([1.0], [2.0], HalfSpace(np.array([[1.0]]), np.array([0.0])))
    r = n2v.unsafe_share(net, spec, max_parts=20, seconds=20, draws=100)
    assert r.lower == 0 and r.upper == 1 and r.unsafe_draws == 0 and r.undecided_draws == 100


def test_unsafe_sets_of_several_groups_and_halfspaces():
    """y = x on [0, 1]^2. Unsafe: (y1 <= 1/2 or y2 <= 1/2) and y1 + y2 <= 1/2, a triangle with 1/8 of the area."""
    net = nn.Sequential(linear(np.eye(2)), nn.ReLU(), linear(np.eye(2))).eval()
    half = [HalfSpace(np.array([row]), np.array([0.5])) for row in ([1.0, 0.0], [0.0, 1.0], [1.0, 1.0])]
    spec = Spec.from_box(np.zeros(2), np.ones(2), [{'Hg': half[:2]}, {'Hg': [half[2]]}])
    r = n2v.unsafe_share(net, spec, max_parts=2000, seconds=60, draws=10_000)
    assert r.lower <= 0.125 <= r.upper and r.upper - r.lower < 0.005


def test_two_unsafe_sets_that_are_far_apart():
    """y = x on [0, 1]. Unsafe below 0.1 and above 0.9. Ruling out one of the two sets proves nothing."""
    net = nn.Sequential(linear([[1.0]]), nn.ReLU(), linear([[1.0]])).eval()
    ends = [HalfSpace(np.array([[1.0]]), np.array([0.1])), HalfSpace(np.array([[-1.0]]), np.array([-0.9]))]
    r = n2v.unsafe_share(net, Spec.from_box([0.0], [1.0], ends), max_parts=200, seconds=60, draws=2000)
    assert r.lower <= 0.2 <= r.upper and r.open_share < 0.21


def test_a_box_that_cannot_be_split_stays_open():
    """One single input, and it is unsafe."""
    r = n2v.unsafe_share(diamond(), Spec.from_box([0.1, 0.2], [0.1, 0.2], BELOW_HALF), seconds=20, draws=1000)
    assert not r.proved and r.open_share == r.upper == 1.0 and r.lower > 0.99 and r.unsafe_draws == 1000


def test_fixed_inputs_and_single_precision_networks():
    net = random_net(5).float()
    spec = Spec.from_box([-1, 0.25, -1], [1, 0.25, 1], HalfSpace(np.array([[1.0, 0.0]]), np.array([0.0])))
    r = n2v.unsafe_share(net, spec, max_parts=500, seconds=60, draws=2000)
    x = np.random.default_rng(9).uniform(-1, 1, (200_000, 3))
    x[:, 1] = 0.25
    share = (net.double()(torch.as_tensor(x))[:, 0] <= 0).double().mean().item()
    assert r.lower - 0.005 <= share <= r.upper + 0.005


def test_same_seed_same_answer():
    spec = Spec.from_box(*SQUARE, BELOW_HALF)
    a, b = (n2v.unsafe_share(diamond(), spec, max_parts=100, seconds=60, draws=400, seed=4) for _ in range(2))
    assert (a.lower, a.upper, a.unsafe_draws) == (b.lower, b.upper, b.unsafe_draws)


@pytest.mark.parametrize('change', [dict(draws=0), dict(beta=1.0), dict(beta=0.0), dict(seconds=-1), dict(max_parts=0)])
def test_wrong_settings_are_refused(change):
    with pytest.raises(ValueError):
        n2v.unsafe_share(diamond(), Spec.from_box(*SQUARE, BELOW_HALF), **change)


def test_what_is_not_covered_is_refused():
    sigmoid = nn.Sequential(nn.Linear(2, 2), nn.Sigmoid()).double().eval()
    one = Spec.from_box(*SQUARE, HalfSpace(np.array([[1.0, 0.0]]), np.array([0.0])))
    with pytest.raises(UnsupportedError, match='Linear and ReLU'):
        n2v.unsafe_share(sigmoid, one)
    two = Spec(Spec.from_box(*SQUARE, BELOW_HALF).regions * 2)
    with pytest.raises(UnsupportedError, match='one input box'):
        n2v.unsafe_share(diamond(), two)
    with pytest.raises(ValueError, match='inputs'):
        n2v.unsafe_share(diamond(), Spec.from_box(np.zeros(3), np.ones(3), BELOW_HALF))
