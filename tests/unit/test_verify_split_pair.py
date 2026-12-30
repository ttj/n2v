"""The method 'split' of `n2v.verify` on properties over two networks."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v

_EQUAL = "(== X_f[0,0] X_g[0,0]) (== X_f[0,1] X_g[0,1])"
# |g - f| is 0.02 everywhere: the bounds of f and g on their own do not show it.
_FAR = "(or (> Y_g[0,0] (+ Y_f[0,0] {0})) (< Y_g[0,0] (- Y_f[0,0] {0})))"


def _network(shift=0.0, layers=None):
    """|x0 - x1| + 0.1 x1 + shift"""
    net = layers or nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1.0, -1.0], [-1.0, 1.0], [0.0, 0.1]]))
        net[0].bias.copy_(torch.tensor([0.0, 0.0, 1.0]))
        net[-1].weight.fill_(1.0)
        net[-1].bias.fill_(shift - 1.0)
    return net.eval()


def _spec(tmp_path, unsafe, coupling=_EQUAL):
    net = "(declare-input X_{0} real [1,2]) (declare-output Y_{0} real [1,1])"
    box = "(assert (and (>= X_{0}[0,0] -0.7) (<= X_{0}[0,0] 1.0) (>= X_{0}[0,1] -1.0) (<= X_{0}[0,1] 0.3)))\n"
    path = tmp_path / "p.vnnlib"
    path.write_text(f"(vnnlib-version <2.0>)\n(declare-network f {net.format('f')})\n"
                    f"(declare-network g (isomorphic-to f) {net.format('g')})\n{box.format('f')}{box.format('g')}"
                    f"(assert (and {coupling}))\n(assert {unsafe})\n")
    return str(path)


def _values(x):
    x = np.asarray(x, dtype=np.float64)
    return [abs(a - b) + 0.1 * b + shift for (a, b), shift in zip(x.reshape(2, 2), (0.0, 0.02))]


def test_a_small_difference_is_proved(tmp_path):
    models = {"f": _network(), "g": _network(0.02)}
    result = n2v.verify(models, _spec(tmp_path, _FAR.format(0.03)), methods="split")
    assert result.verdict == "UNSAT" and result.stages[0].method == "split"


def test_a_counterexample_is_one_of_both_networks(tmp_path):
    models = {"f": _network(), "g": _network(0.02)}
    result = n2v.verify(models, _spec(tmp_path, _FAR.format(0.015)), methods="split")
    assert result.verdict == "SAT"
    x, y = (np.asarray(v).reshape(-1) for v in (result.counterexample.x, result.counterexample.y))
    assert np.array_equal(x[:2].astype(np.float32), x[2:].astype(np.float32))
    np.testing.assert_allclose(y, _values(x), atol=1e-6)
    assert y[1] - y[0] > 0.015


def test_a_narrow_counterexample_is_found(tmp_path):
    """Y_g is below -0.045 only next to X = (-0.7, -0.7), at the lower end of the box."""
    models = {"f": _network(), "g": _network(0.02)}
    spec = _spec(tmp_path, "(<= Y_g[0,0] -0.045)")
    assert n2v.verify(models, spec, methods=n2v.FalsifyConfig(n_samples=20)).verdict == "UNKNOWN"
    result = n2v.verify(models, spec, methods="split")
    assert result.verdict == "SAT" and np.reshape(result.counterexample.y, -1)[1] <= -0.045


@pytest.mark.parametrize("coupling", [
    "(<= (+ X_f[0,0] X_f[0,1]) X_g[0,0]) (== X_f[0,1] X_g[0,1])", "(<= X_f[0,0] X_g[0,0]) (== X_f[0,1] X_g[0,1])"],
    ids=["a sum", "an order"])
def test_inputs_that_are_not_equal_give_no_proof(tmp_path, coupling):
    """X_g[0,0] may be larger than X_f[0,0], so the outputs can differ by more than 0.5."""
    models = {"f": _network(), "g": _network(0.02)}
    result = n2v.verify(models, _spec(tmp_path, _FAR.format(0.5), coupling), methods="split")
    assert result.verdict != "UNSAT"
    if result.verdict == "SAT":
        x = np.reshape(result.counterexample.x, -1)
        f, g = _values(x)
        assert x[0] <= x[2] and x[1] == x[3] and abs(g - f) > 0.5


def test_an_order_of_inputs_is_used(tmp_path):
    """With X_f[0,0] = X_g[0,0] <= X_f[0,1] = X_g[0,1] is Y_f = 1.1 X[0,1] - X[0,0], at most 1.03."""
    models = {"f": _network(), "g": _network(0.02)}
    spec = _spec(tmp_path, "(> Y_f[0,0] 1.04)", _EQUAL + " (<= X_f[0,0] X_g[0,1])")
    assert n2v.verify(models, spec, methods="split", timeout=20).verdict == "UNSAT"


def test_other_networks_are_refused_and_the_next_method_runs(tmp_path):
    layers = nn.Sequential(nn.Linear(2, 3), nn.Tanh(), nn.Linear(3, 1))
    models = {"f": _network(), "g": _network(0.02, layers)}
    result = n2v.verify(models, _spec(tmp_path, "(> Y_g[0,0] (+ Y_f[0,0] 50.0))"), methods=("split", "approx"))
    assert [s.outcome for s in result.stages] == ["unsupported", "UNSAT"]
    assert "'split' does not take these networks" in result.stages[0].note


def test_the_default_methods_decide_both(tmp_path):
    models = {"f": _network(), "g": _network(0.02)}
    for limit, verdict in ((0.03, "UNSAT"), (0.015, "SAT")):
        assert n2v.verify(models, _spec(tmp_path, _FAR.format(limit))).verdict == verdict


def test_the_box_holds_the_numbers_of_both_types(tmp_path):
    """0.3 is no float32 number, and the nearest one above lies outside the box as it is written. A proof for a
    float32 network covers it, whichever of the two networks that is."""
    def runs(first, second):
        models = {"f": first, "g": second}
        limit = 0.3 + 1e-9
        spec = _spec(tmp_path, f"(> Y_g[0,0] {limit:.17g})")
        return n2v.verify(models, spec, methods="split", timeout=5).verdict

    def keeps_the_second():
        net = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1))
        with torch.no_grad():
            net[0].weight.copy_(torch.tensor([[0.0, 1.0], [0.0, -1.0]]))
            net[0].bias.zero_()
            net[2].weight.copy_(torch.tensor([[1.0, -1.0]]))
            net[2].bias.zero_()
        return net.eval()
    exact = keeps_the_second().double()
    assert runs(exact, exact) == "UNSAT"
    assert float(np.float32(0.3)) > 0.3 + 1e-9
    assert runs(exact, keeps_the_second()) != "UNSAT" and runs(keeps_the_second(), exact) != "UNSAT"


def test_two_networks_with_other_widths_first_and_equal_ones_later(tmp_path):
    """The bounds of the difference need equal widths in every layer, not in the layer at hand only."""
    def chain(*widths):
        torch.manual_seed(1)
        layers = [layer for a, b in zip(widths, widths[1:]) for layer in (nn.Linear(a, b), nn.ReLU())]
        return nn.Sequential(*layers[:-1]).eval()
    nets = {"f": chain(2, 4, 3, 1), "g": chain(2, 2, 3, 1)}
    spec = _spec(tmp_path, "(>= Y_g[0,0] (+ Y_f[0,0] 100.0))")
    assert n2v.verify(nets, spec, methods=("split",), timeout=20).verdict == "UNSAT"
