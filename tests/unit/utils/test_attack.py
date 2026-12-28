"""The search for counterexamples from many starts at once (`n2v.utils.attack`), on the processor."""

import numpy as np
import pytest
import torch

from n2v.sets.halfspace import HalfSpace
from n2v.utils.attack import _batched, _Unsafe, attack


def _half(G, g):
    return HalfSpace(np.atleast_2d(np.asarray(G, dtype=float)), np.asarray(g, dtype=float).reshape(-1, 1))


def _network(seed=0, inputs=3, outputs=2):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(inputs, 24), torch.nn.ReLU(), torch.nn.Linear(24, outputs)).double()


def _reference(model, shape):
    def run(x):
        with torch.no_grad():
            return model(torch.as_tensor(np.asarray(x)).reshape(1, *shape)).numpy().ravel()
    return run


def _confirm(model, regions, shape, calls=None):
    """Accepts a point only if it lies in the box and the network's own output lies in the unsafe set."""
    run = _reference(model, shape)

    def confirm(k, x):
        if calls is not None:
            calls.append(k)
        lb, ub, groups = regions[k]
        y = run(x)
        inside = np.all(x >= np.ravel(lb)) and np.all(x <= np.ravel(ub))
        unsafe = all(any(np.all(h.G @ y <= np.ravel(h.g)) for h in group) for group in groups)
        return (k, x) if inside and unsafe else None
    return confirm


def _run(model, regions, shape=(3,), seconds=5.0, **options):
    options.setdefault("confirm", _confirm(model, regions, shape))
    return attack(model, regions, shape, seconds, reference=_reference(model, shape), device="cpu", **options)


def _least_output(model, lb, ub, n=200_000):
    x = torch.as_tensor(np.random.default_rng(1).uniform(lb, ub, (n, len(lb))))
    with torch.no_grad():
        return model(x)[:, 0].min().item()


def test_finds_what_uniform_samples_do_not():
    model, lb, ub = _network(3, inputs=12), -np.ones(12), np.ones(12)
    least = _least_output(model, lb, ub)
    regions = [(lb, ub, [[_half([1, 0], [least - 0.05])]])]
    found, starts = _run(model, regions, (12,))
    assert found is not None and starts > 0
    k, x = found
    assert k == 0 and _reference(model, (12,))(x)[0] <= least - 0.05


def test_many_rows_at_once():
    """Twelve outputs have to come close to the values of one hidden input together."""
    model, lb, ub = _network(5, inputs=20, outputs=12), -np.ones(20), np.ones(20)
    hidden = _reference(model, (20,))(np.random.default_rng(4).uniform(lb, ub))
    rows = np.vstack([np.eye(12), -np.eye(12)])
    regions = [(lb, ub, [[HalfSpace(rows, (rows @ hidden + 1e-3).reshape(-1, 1))]])]
    found, _ = _run(model, regions, (20,))
    assert found is not None and np.abs(_reference(model, (20,))(found[1]) - hidden).max() <= 1e-3


def test_no_answer_when_there_is_no_counterexample():
    model = _network()
    found, starts = _run(model, [(-np.ones(3), np.ones(3), [[_half([1, 0], [-1e6])]])], seconds=0.5)
    assert found is None and starts > 0


def test_says_which_region():
    model, box = _network(), (-np.ones(3), np.ones(3))
    never, always = [[_half([1, 0], [-1e6])]], [[_half([1, 0], [1e6])]]
    found, _ = _run(model, [(*box, never), (*box, never), (*box, always), (*box, never)])
    assert found[0] == 2


def test_every_region_gets_starts():
    """More regions than starts in the first batch: the last one still has its turn."""
    model, box = _network(), (-np.ones(3), np.ones(3))
    regions = [(*box, [[_half([1, 0], [-1e6])]])] * 99 + [(*box, [[_half([1, 0], [1e6])]])]
    found, starts = _run(model, regions)
    assert found[0] == 99 and starts >= 100


def test_a_refused_candidate_does_not_end_the_search():
    """After a refusal the search goes on to a point that lies deeper in the unsafe set."""
    model, calls = _network(), []
    middle = _reference(model, (3,))(np.zeros(3))[0]
    regions = [(-np.ones(3), np.ones(3), [[_half([1, 0], [middle])]])]

    def third(k, x):
        calls.append(k)
        return "third" if len(calls) == 3 else None
    found, _ = _run(model, regions, confirm=third)
    assert found == "third"


def test_a_refusal_in_one_region_leaves_the_others_alone():
    """The first region looks far more unsafe than the second one, and is always refused."""
    model, box = _network(), (-np.ones(3), np.ones(3))
    regions = [(*box, [[_half([1, 0], [1e6])]]), (*box, [[_half([1, 0], [10.0])]])]
    found, _ = _run(model, regions, confirm=lambda k, x: "second" if k == 1 else None)
    assert found == "second"


def test_all_refused_is_no_answer():
    found, starts = _run(_network(), [(-np.ones(3), np.ones(3), [[_half([1, 0], [1e6])]])], seconds=0.5,
                         confirm=lambda k, x: None)
    assert found is None and starts > 0


def test_candidates_lie_in_the_box():
    model, seen = _network(), []
    lb, ub = np.array([0.1, -3.0, 5.0]), np.array([0.1, -2.0, 5.5])

    def look(k, x):
        seen.append(x)
    _run(model, [(lb, ub, [[_half([1, 0], [1e6])]])], seconds=0.3, confirm=look)
    assert seen and all(np.all(x >= lb) and np.all(x <= ub) for x in seen)


def test_the_rows_of_the_unsafe_set():
    """All groups hold, one half-space of a group is enough, and every row of a half-space holds."""
    groups = [[_half([[1, 0], [0, 1]], [1, 1]), _half([1, 1], [-4])], [_half([-1, 0], [2])]]
    unsafe = _Unsafe([(None, None, groups)], torch.float64, "cpu")
    y = torch.tensor([[0.0, 0.0], [0.0, 2.0], [-1.0, -4.0], [-3.0, 0.0]], dtype=torch.float64)
    inside = unsafe.excess(y, torch.zeros(4, dtype=torch.long)).amax(2).amin(1) <= 0
    assert inside.tolist() == [True, False, True, False]
    assert unsafe.region == [0, 0]


def test_several_regions_are_measured_by_their_aim():
    regions = [(None, None, [[_half([1, 0], [0])]]), (None, None, [[_half([[0, 1], [1, 0]], [0, 5])]])]
    unsafe = _Unsafe(regions, torch.float64, "cpu")
    y = torch.tensor([[2.0, 7.0], [2.0, 7.0]], dtype=torch.float64)
    assert unsafe.excess(y, torch.tensor([0, 1])).amax(2).tolist() == [[2.0], [7.0]]


def test_too_many_choices_are_refused():
    group = [_half([1, 0], [0])] * 8
    with pytest.raises(ValueError, match="too many choices"):
        _Unsafe([(None, None, [group] * 5)], torch.float64, "cpu")


class _OneAtATime(torch.nn.Module):
    """A graph with the batch size 1 written into it."""

    def __init__(self, inner, wrong=False):
        super().__init__()
        self.inner, self.wrong = inner, wrong

    def forward(self, x):
        y = self.inner(x.reshape(1, 3))
        return y + 1.0 if self.wrong and torch.is_grad_enabled() else y


def test_a_graph_with_a_fixed_batch_size_is_mapped():
    model = _OneAtATime(_network())
    run = _batched(model, (3,), torch.rand(5, 3, dtype=torch.float64), _reference(model, (3,)))
    x = torch.rand(7, 3, dtype=torch.float64)
    assert torch.allclose(run(x), model.inner(x))


def test_a_batch_that_disagrees_with_the_network_is_not_used():
    model = _OneAtATime(_network(), wrong=True)
    regions = [(-np.ones(3), np.ones(3), [[_half([1, 0], [1e6])]])]
    assert _run(model, regions) == (None, 0)


def test_the_model_itself_stays_as_it_is():
    model = _network()
    _run(model, [(-np.ones(3), np.ones(3), [[_half([1, 0], [-1e6])]])], seconds=0.2)
    assert all(p.requires_grad and p.grad is None for p in model.parameters())


def test_infinite_bounds_are_refused():
    with pytest.raises(ValueError, match="finite"):
        _run(_network(), [(np.full(3, -np.inf), np.ones(3), [[_half([1, 0], [0])]])])


def test_the_time_limit_holds():
    import time
    began = time.monotonic()
    _run(_network(), [(-np.ones(3), np.ones(3), [[_half([1, 0], [-1e6])]])], seconds=0.5)
    assert time.monotonic() - began < 3.0
