"""The search by linear programs: `n2v.utils.linear_search`, and the attack 'linear' of `n2v.falsify`.

The questions are made from a point that is known: the outputs have to come within `width` of the outputs of that
point, all of them at once. Some of its inputs are ends of the box and some lie inside.
"""

import sys
import time

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v._budget import TimeIsUp, time_limit
from n2v.sets.halfspace import HalfSpace
from n2v.utils import linear_search as module
from n2v.utils.falsify import falsify
from n2v.utils.linear_search import descend, slopes

INPUTS, OUTPUTS = 24, 10


def _network(seed=0, dtype=torch.float64, smooth=False, inputs=INPUTS, outputs=OUTPUTS):
    torch.manual_seed(seed)
    act = nn.Tanh if smooth else nn.ReLU
    return nn.Sequential(nn.Linear(inputs, 48), act(), nn.Linear(48, 48), act(),
                         nn.Linear(48, outputs)).to(dtype).eval()


def _output(net, x):
    dtype = next(net.parameters()).dtype
    with torch.no_grad():
        return net(torch.as_tensor(np.asarray(x), dtype=dtype)[None])[0].double().numpy()


def _planted(net, width, seed=1, low=-1.0, high=1.0, inputs=INPUTS):
    """The box, and the half-space of the outputs that differ by at most `width` from those of a point of the box."""
    rng = np.random.default_rng(seed)
    lb, ub = np.full(inputs, low), np.full(inputs, high)
    where = rng.random(inputs)
    where = np.where(rng.random(inputs) < 0.6, where.round(), where)
    y = _output(net, lb + where * (ub - lb))
    rows = np.vstack([np.eye(len(y)), -np.eye(len(y))])
    return lb, ub, HalfSpace(rows, (rows @ y + width).reshape(-1, 1))


def _is_a_counterexample(net, found, lb, ub, *unsafe):
    x, y = (np.asarray(part, dtype=np.float64).ravel() for part in found)
    assert np.all(x >= lb) and np.all(x <= ub)
    np.testing.assert_array_equal(y, _output(net, x))
    assert any(np.all(h.G @ y <= h.g.ravel()) for h in unsafe)


# ---------------------------------------------------------------------------
# What the other attacks miss
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(3))
def test_finds_a_thin_solution(seed):
    net = _network(seed)
    lb, ub, unsafe = _planted(net, 1e-9, seed)
    result, found = falsify(net, lb, ub, unsafe, method="linear", seed=seed)
    assert result == 0
    _is_a_counterexample(net, found, lb, ub, unsafe)


@pytest.mark.parametrize("method", ["random+pgd+apgd", "square"])
def test_the_other_attacks_do_not(method):
    """The reason for this search. Should one of them find it one day, a thinner question is needed here."""
    net = _network()
    lb, ub, unsafe = _planted(net, 1e-9)
    assert falsify(net, lb, ub, unsafe, method=method, seed=0) == (2, None)


@pytest.mark.parametrize("dtype, width", [(torch.float64, 1e-10), (torch.float32, 3e-6), (torch.float16, 2e-2)])
def test_in_every_number_type(dtype, width):
    net = _network(2, dtype)
    lb, ub, unsafe = _planted(net, width, 2)
    result, found = falsify(net, lb, ub, unsafe, method="linear", seed=0)
    assert result == 0
    _is_a_counterexample(net, found, lb, ub, unsafe)


def test_a_network_that_is_linear_nowhere():
    """With a smooth layer a program describes the network only near a point. The steps get shorter and arrive."""
    net = _network(3, smooth=True)
    lb, ub, unsafe = _planted(net, 1e-7, 3)
    result, found = falsify(net, lb, ub, unsafe, method="linear", seed=0)
    assert result == 0
    _is_a_counterexample(net, found, lb, ub, unsafe)


@pytest.mark.parametrize("order", [1, -1])
def test_one_of_several_half_spaces_is_enough(order):
    """Only one of the three can be reached, wherever it stands in the list."""
    net = _network(4)
    lb, ub, unsafe = _planted(net, 1e-9, 4)
    never = [HalfSpace(unsafe.G, unsafe.g - 100.0), HalfSpace(unsafe.G[:1], unsafe.g[:1] - 100.0)]
    result, found = falsify(net, lb, ub, [unsafe, *never][::order], method="linear", seed=0)
    assert result == 0
    _is_a_counterexample(net, found, lb, ub, unsafe)


def test_groups_that_hold_together():
    """Each row in its own group, every second group with a half-space that cannot be reached."""
    net = _network(5)
    lb, ub, unsafe = _planted(net, 1e-9, 5)
    rows = [HalfSpace(row[None], g[None]) for row, g in zip(unsafe.G, unsafe.g)]
    never = HalfSpace(unsafe.G[:1], unsafe.g[:1] - 100.0)
    groups = [{"Hg": [never, row] if i < 4 else [row]} for i, row in enumerate(rows)]
    result, found = falsify(net, lb, ub, groups, method="linear", seed=0, n_restarts=40)
    assert result == 0
    _is_a_counterexample(net, found, lb, ub, unsafe)


def test_what_the_default_search_runs(monkeypatch):
    """'strong' has the linear programs for rows that have to hold together, and not for more choices than they go
    through one by one."""
    search, net, ran = sys.modules["n2v.utils.falsify"], _network(), []
    for name in list(search._ATTACKS):
        monkeypatch.setitem(search._ATTACKS, name, lambda *a, name=name, **k: (ran.append(name), (2, None))[1])
    one = HalfSpace(np.eye(OUTPUTS)[:1], np.array([[-100.0]]))
    for unsafe, joint in ((one, False), ([one, one], False), (HalfSpace(np.eye(OUTPUTS), np.zeros((OUTPUTS, 1))), True),
                          ([{"Hg": one}, {"Hg": one}], True), ([{"Hg": [one, one]}] * 13, False)):
        ran.clear()
        assert falsify(net, -np.ones(INPUTS), np.ones(INPUTS), unsafe, method="strong") == (2, None)
        assert ran == ["random", "apgd", *["linear"] * joint, "square"]


def test_too_many_choices_are_refused():
    half = HalfSpace(np.eye(OUTPUTS)[:1], np.zeros((1, 1)))
    with pytest.raises(ValueError, match="too many choices"):
        falsify(_network(), -np.ones(INPUTS), np.ones(INPUTS), [{"Hg": [half, half]}] * 13, method="linear")


def test_inputs_that_cannot_change():
    net = _network(6)
    lb, ub, unsafe = _planted(net, 1e-9, 6)
    x = lb + (ub - lb) * np.random.default_rng(6).random(INPUTS)
    lb[::4] = ub[::4] = x[::4]
    y = _output(net, x)
    unsafe = HalfSpace(unsafe.G, (unsafe.G @ y + 1e-9).reshape(-1, 1))
    result, found = falsify(net, lb, ub, unsafe, method="linear", seed=0)
    assert result == 0
    _is_a_counterexample(net, found, lb, ub, unsafe)
    np.testing.assert_array_equal(np.ravel(found[0])[::4], lb[::4])


def test_a_box_that_is_one_point():
    net, x = _network(), np.linspace(-1, 1, INPUTS)
    y = _output(net, x)
    hit, miss = HalfSpace(np.eye(OUTPUTS), y[:, None]), HalfSpace(np.eye(OUTPUTS), y[:, None] - 1e-3)
    assert falsify(net, x, x, hit, method="linear", seed=0)[0] == 0
    assert falsify(net, x, x, miss, method="linear", seed=0) == (2, None)


def test_sides_of_very_different_length():
    """The programs measure a step in sides of the box."""
    net = _network(7)
    size = np.logspace(-3, 3, INPUTS)
    with torch.no_grad():
        net[0].weight /= torch.as_tensor(size)
    lb, ub, unsafe = _planted(net, 1e-8, 7)
    x = np.random.default_rng(7).uniform(-size, size)
    unsafe = HalfSpace(unsafe.G, (unsafe.G @ _output(net, x) + 1e-8).reshape(-1, 1))
    result, found = falsify(net, -size, size, unsafe, method="linear", seed=0)
    assert result == 0
    _is_a_counterexample(net, found, -size, size, unsafe)


class _Image(nn.Module):
    """A convolution that takes one image at a time, as a converted graph with the batch size 1 written into it."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv, self.last = nn.Conv2d(2, 6, 3), nn.Linear(6 * 2 * 3, 6)

    def forward(self, x):
        return self.last(torch.relu(self.conv(x)).reshape(1, 36))


def test_an_image_and_a_graph_without_a_batch():
    net, rng = _Image().double().eval(), np.random.default_rng(0)
    lb, ub = np.zeros((2, 4, 5)), np.ones((2, 4, 5))
    y = _output(net, rng.random((2, 4, 5)))
    rows = np.vstack([np.eye(6), -np.eye(6)])
    unsafe = HalfSpace(rows, (rows @ y + 1e-9)[:, None])
    result, found = falsify(net, lb, ub, unsafe, method="linear", seed=0)
    assert result == 0 and np.all(found[0] >= 0) and np.all(found[0] <= 1)
    assert np.all(rows @ _output(net, found[0].reshape(2, 4, 5)) <= unsafe.g.ravel())


# ---------------------------------------------------------------------------
# What it may not do
# ---------------------------------------------------------------------------


def test_no_solution_is_no_answer():
    """y <= a and y >= a + 1 for one output: no input does that, and the search says only that it found none."""
    net = _network()
    y = _output(net, np.zeros(INPUTS))[0]
    row = np.eye(OUTPUTS)[:1]
    unsafe = HalfSpace(np.vstack([row, -row]), np.array([[y], [-y - 1.0]]))
    assert falsify(net, -np.ones(INPUTS), np.ones(INPUTS), unsafe, method="linear", seed=0) == (2, None)
    answer = n2v.falsify(net, n2v.Spec.from_box(-np.ones(INPUTS), np.ones(INPUTS), unsafe),
                         n2v.FalsifyConfig(method="linear"))
    assert answer.verdict == "UNKNOWN"


def test_the_same_seed_gives_the_same_point():
    """Whatever the generators of NumPy and torch have drawn before. They are left as they were."""
    net = _network(8)
    lb, ub, unsafe = _planted(net, 1e-9, 8)
    points = []
    for state in (1, 2):
        np.random.seed(state)
        torch.manual_seed(state)
        result, found = falsify(net, lb, ub, unsafe, method="linear", seed=5)
        assert result == 0
        points.append(found[0])
        drawn = torch.rand(1)
        torch.manual_seed(state)
        assert drawn == torch.rand(1)
    np.testing.assert_array_equal(points[0], points[1])


def test_the_network_stays_as_it_is():
    net = _network()
    lb, ub, unsafe = _planted(net, 1e-9)
    before = [p.clone() for p in net.parameters()]
    falsify(net, lb, ub, unsafe, method="linear", seed=0)
    assert all(p.requires_grad and p.grad is None and torch.equal(p, q) for p, q in zip(net.parameters(), before))


def test_every_point_lies_in_the_box():
    seen, net = [], _network(9)
    lb, ub, unsafe = _planted(net, 0.0, 9, low=0.1, high=0.7)
    net.register_forward_pre_hook(lambda layer, given: seen.append(given[0].detach().reshape(-1, INPUTS).clone()))
    falsify(net, lb, ub, HalfSpace(unsafe.G, unsafe.g - 1.0), method="linear", seed=0, n_restarts=3)
    points = torch.cat(seen).numpy()
    assert len(points) > 30 and np.all(points >= lb) and np.all(points <= ub)


# ---------------------------------------------------------------------------
# Time and memory
# ---------------------------------------------------------------------------


def test_the_time_limit_holds_inside_a_program(monkeypatch):
    """A program that would take long gets the time that is left, and its end is the end of the search."""
    net = _network()
    lb, ub, unsafe = _planted(net, 0.0)
    unsafe = HalfSpace(unsafe.G, unsafe.g - 1.0)
    given, solve = [], module.solve_lp

    def slow(*args, **options):
        given.append(module.check_time())
        time.sleep(0.2)
        return solve(*args, **options)
    monkeypatch.setattr(module, "solve_lp", slow)
    began = time.monotonic()
    with pytest.raises(TimeIsUp), time_limit(0.5):
        falsify(net, lb, ub, unsafe, method="linear", seed=0, n_restarts=1000)
    assert time.monotonic() - began < 2.0 and given and max(given) <= 0.5


def test_a_limit_of_the_call():
    net = _network()
    lb, ub, unsafe = _planted(net, 0.0)
    began = time.monotonic()
    answer = n2v.falsify(net, n2v.Spec.from_box(lb, ub, HalfSpace(unsafe.G, unsafe.g - 1.0)),
                         n2v.FalsifyConfig(method="linear", n_restarts=10**6), timeout=0.5)
    assert answer.verdict == "UNKNOWN" and time.monotonic() - began < 3.0


def test_as_many_rows_go_back_at_once_as_fit(monkeypatch):
    """The slopes of many rows need the values inside the network once for each row."""
    search, net = sys.modules["n2v.utils.falsify"], _network()
    lb, ub, unsafe = _planted(net, 1e-9)
    most, whole = [], module.slopes

    def noted(call, x, G, rows_at_once):
        most.append(rows_at_once)
        return whole(call, x, G, rows_at_once)
    monkeypatch.setattr(module, "slopes", noted)
    assert falsify(net, lb, ub, unsafe, method="linear", seed=0)[0] == 0
    enough, most[:] = list(most), []
    monkeypatch.setattr(search, "_ROOM", 4 * 3 * 48 * 8)        # three rows of the widest layer, in four copies
    assert falsify(net, lb, ub, unsafe, method="linear", seed=0)[0] == 0
    assert min(enough) >= 2 * OUTPUTS and set(most) == {3}


# ---------------------------------------------------------------------------
# The parts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("most", [1, 4, 100])
def test_the_slopes_of_a_batch(most):
    """Against the Jacobian of each point alone."""
    net, rng = _network(), np.random.default_rng(0)
    x = torch.as_tensor(rng.uniform(-1, 1, (5, INPUTS)))
    G = torch.as_tensor(rng.normal(size=(5, 7, OUTPUTS)))
    J = slopes(net, x, G, most)
    for i in range(5):
        torch.testing.assert_close(J[i], G[i] @ torch.autograd.functional.jacobian(lambda z: net(z[None])[0], x[i]))


class _OneRowAtATime(torch.autograd.Function):
    """A layer whose backward pass does not run for several rows at once."""

    @staticmethod
    def forward(ctx, x):
        return 2.0 * x

    @staticmethod
    def backward(ctx, slope):
        return torch.as_tensor(2.0 * slope.numpy())


def test_a_layer_without_a_backward_pass_for_many_rows():
    G = torch.eye(3, dtype=torch.float64)[None]
    J = slopes(_OneRowAtATime.apply, torch.ones(1, 3, dtype=torch.float64), G, 100)
    torch.testing.assert_close(J, 2.0 * G)


def test_a_network_without_slopes():
    J = slopes(lambda x: torch.zeros(len(x), 2), torch.ones(4, 3), torch.ones(4, 5, 2, dtype=torch.float64), 100)
    assert J.shape == (4, 5, 3) and not J.any()


def test_a_batch_of_points():
    """Each point goes for its own rows, and a row with the limit infinity says nothing."""
    net, low = _network(), -torch.ones(6, INPUTS, dtype=torch.float64)
    planted = [_planted(net, 1e-8, seed)[2] for seed in range(6)]
    G, g = (np.stack([getattr(h, name) for h in planted]) for name in "Gg")
    G, g = torch.as_tensor(G), torch.as_tensor(g)[..., 0]
    g[1, 3:] = torch.inf
    x = torch.as_tensor(np.random.default_rng(0).uniform(-1, 1, (6, INPUTS)))
    answer, ends, margins = descend(net, G, g, x, low, -low, lambda points, margin, owner: None, steps=60)
    assert answer is None
    outputs = torch.einsum("brm,bm->br", G, net(ends)) - g
    torch.testing.assert_close(outputs.amax(1), margins)
    assert (margins <= 0).sum() >= 3 and margins[1] <= 0
