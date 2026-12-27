"""
Branch and bound over ReLU phases, with one LP per node, for small networks.

The triangle relaxation of all crossing neurons is one linear program over
the predicate variables ``a`` of the input and one variable ``y`` per
crossing neuron. A split keeps this program and only tightens one bound: the
phase "off" sets ``y <= 0``, the phase "on" turns the upper side of the
triangle into ``y <= z``, where ``z`` is the input of the neuron. So the
solver keeps its basis from node to node, and a node costs a few pivots. For
one hidden layer all splits together describe the network exactly.

Soundness. ``z`` is the stored value of the star, without its rounding
radius, as in the ReLU rule of the star itself. For every input point there
is a point of the program with ``y = relu(z)`` everywhere. It satisfies "off"
where ``z <= 0`` and "on" where ``z >= 0``, so the two children cover their
parent. The distance from the stored values to the exact outputs is the
rounding radius, which is part of the rows of the unsafe region
(``Star.intersect_half_space``). The solver only proposes: a node is closed
by ``ns_bound``, a bound on the original arrays that holds for any
multipliers and includes its own rounding. A counterexample is a point of the
input set whose output, computed by the model, lies in the region.
"""

from __future__ import annotations

import time
from typing import List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

from n2v.nn.layer_ops.relu_reach import relu_star_approx
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.refine.bab import _eval_mode_model, _finite_input_star, _require_float64_model
from n2v.refine.reach_relaxed import LinearLayer, ReluLayer, extract_layers
from n2v.refine.types import LinearSpec, RefineResult, Status
from n2v.refine.witness import is_true_counterexample
from n2v.sets.star import Star
from n2v.utils import lpsolver as lp
from n2v.utils.lpsolver import _farkas_certified_empty
from n2v.utils.ns_certificate import _add_dir, ns_bound, require_gradual_underflow

_OFF, _ON = -1, 1


class _Crossing(NamedTuple):
    """The crossing neurons of all layers: neuron i has the variable
    ``column[i]`` and the input ``center[i] + generators[i] @ x``."""

    column: np.ndarray
    center: np.ndarray
    generators: np.ndarray
    lower: np.ndarray


def _relaxed(input_star: Star, layers, most: int) -> Optional[Tuple[Star, _Crossing]]:
    """The triangle relaxation of the network, or None with more than ``most``
    crossing neurons or a layer that is neither Linear nor ReLU."""
    star, parts, count = input_star, [], 0
    for layer in layers:
        if isinstance(layer, LinearLayer):
            star = star.affine_map(layer.W, layer.b)
            continue
        if not isinstance(layer, ReluLayer):
            return None
        lower, upper = (np.ravel(end) for end in star._stored_estimate())
        cross = np.flatnonzero((lower < 0.0) & (upper > 0.0))
        k, m = star.num_generators, cross.size
        count += m
        if count > most:
            return None
        center, generators = star.V[cross, 0], star.V[cross, 1:]
        [star] = relu_star_approx(None, [star], NodeInputs(), RuleOptions())
        # The rows below rely on one new variable per crossing neuron.
        if star.num_generators != k + m or not np.array_equal(star.V[cross, 1:], np.eye(m, k + m, k=k)):
            return None
        parts.append((k + np.arange(m), center, generators, lower[cross]))
    total = star.num_generators
    return star, _Crossing(
        np.concatenate([p[0] for p in parts] or [np.zeros(0, dtype=int)]),
        np.concatenate([p[1] for p in parts] or [np.zeros(0)]),
        np.vstack([np.pad(p[2], ((0, 0), (0, total - p[2].shape[1]))) for p in parts] or [np.zeros((0, total))]),
        np.concatenate([p[3] for p in parts] or [np.zeros(0)]))


class _Program:
    """The LP of one unsafe region: the smallest value of one of its rows
    under the others, the triangles and the phases."""

    def __init__(self, star: Star, crossing: _Crossing, spec: LinearSpec):
        self.crossing, p = crossing, spec.g.size
        cut = star.intersect_half_space(spec.G, spec.g)
        rows, ends = np.asarray(cut.C)[-p:], np.asarray(cut.d).ravel()[-p:]
        self.lower, self.upper = star.predicate_lb.ravel(), star.predicate_ub.ravel()
        least = np.where(rows > 0, rows * self.lower, rows * self.upper).sum(axis=1) - ends
        first = int(np.argmax(least))                       # any row is sound; this one is the farthest away
        others = np.arange(p) != first
        self.cost, self.end = rows[first], ends[first]
        c, m = crossing, crossing.column.size
        on = -c.generators
        on[np.arange(m), c.column] += 1.0                   # the entry was 0: z does not depend on its own y
        # y - z <= -lower holds for y = relu(z) and z >= lower.
        loose = _add_dir(c.center, -c.lower, 1.0)
        self.A = np.vstack([star.C, rows[others], on])
        self.b = np.concatenate([star.d.ravel(), ends[others], loose])
        self.usable = all(np.isfinite(v).all() for v in (self.A, self.b, self.cost, self.end, self.lower, self.upper))
        if not self.usable:
            return
        n = self.cost.size
        self.columns = c.column.astype(np.int32)
        self.rows = np.arange(self.b.size - m, self.b.size, dtype=np.int32)
        self.solver = lp._new_highs(presolve=False)
        self.solver.addVars(n, self.lower, self.upper)
        lp._add_le_rows(self.solver, self.A, self.b)
        self.solver.changeColsCost(n, np.arange(n, dtype=np.int32), self.cost)

    def limits(self, phases: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(upper, b): the upper ends of the variables and of the rows under
        the phases."""
        upper, b = self.upper.copy(), self.b.copy()
        upper[self.columns[phases == _OFF]] = 0.0
        b[self.rows[phases == _ON]] = self.crossing.center[phases == _ON]
        return upper, b

    def node(self, phases: np.ndarray, seconds: float) -> Tuple[bool, Optional[np.ndarray]]:
        """(closed, point): whether the node holds no point of the region, and
        otherwise the point the solver proposes, if it has one."""
        upper, b = self.limits(phases)
        if self.columns.size:
            self.solver.changeColsBounds(self.columns.size, self.columns, self.lower[self.columns],
                                         upper[self.columns])
            self.solver.changeRowsBounds(self.rows.size, self.rows, np.full(self.rows.size, -np.inf), b[self.rows])
        self.solver.setOptionValue("time_limit", self.solver.getRunTime() + max(seconds, 1e-3))
        self.solver.run()
        status = self.solver.getModelStatus()
        if status == lp.highspy.HighsModelStatus.kInfeasible:
            _, has_ray, ray = self.solver.getDualRay()
            return bool(has_ray) and _farkas_certified_empty(self.A, b, self.lower, upper, ray), None
        if status != lp.highspy.HighsModelStatus.kOptimal:
            return False, None
        solution = self.solver.getSolution()
        dual = -np.asarray(solution.row_dual)
        use = dual > 0.0                                    # a row left out only weakens the bound
        bound = ns_bound(self.cost, dual[use], self.A[use], b[use], self.lower, upper, minimize=True)
        return bool(np.isfinite(bound) and bound > self.end), np.asarray(solution.col_value)

    def split(self, phases: np.ndarray, x: np.ndarray) -> Optional[int]:
        """The open neuron to split at the point x: the one whose gap to the
        ReLU lowers the objective most, else the one with the largest gap."""
        c = self.crossing
        gap = x[c.column] - np.maximum(0.0, c.center + c.generators @ x)
        gap[phases != 0] = -np.inf
        for score in (np.where(phases == 0, -self.cost[c.column] * gap, -np.inf), gap):
            if score.size and score.max() > 0.0:
                return int(np.argmax(score))
        return None


def verify_refine_phases(input_star: Star, model, spec: Union[LinearSpec, Sequence[LinearSpec]], *,
                         time_budget: Optional[float] = None, node_budget: int = 30_000,
                         max_crossing: int = 1000) -> RefineResult:
    """Decide a small Linear and ReLU network by splits of its ReLU phases.

    Args:
        input_star: The input set.
        model: A float64 ``nn.Sequential`` of Linear and ReLU layers.
        spec: One unsafe region ``{y : G y <= g}``, or a list of them (unsafe
            is an output in any of the list). Each region of a list has its
            own tree and an equal share of the time that is left.
        time_budget: Seconds, or None. Checked before every node, and one LP
            stops when the time is up.
        node_budget: The largest number of LPs.
        max_crossing: With more crossing neurons in the first relaxation the
            answer is UNKNOWN, because the program would be too large.

    Returns:
        UNSAT when every region is refuted, SAT with a point of the input set
        whose output lies in a region, UNKNOWN otherwise.

    Raises:
        TypeError: the model is not float64, or no chain of plain layers.
    """
    _require_float64_model(model, "verify_refine_phases")
    model = _eval_mode_model(model)
    require_gradual_underflow()
    input_star, decided = _finite_input_star(input_star, None, "verify_refine_phases")
    if decided is not None:
        return RefineResult(decided, 0, 0)
    relaxed = _relaxed(input_star, extract_layers(model), max_crossing)
    if relaxed is None:
        return RefineResult(Status.UNKNOWN, 0, 0)
    specs = [spec] if isinstance(spec, LinearSpec) else list(spec)
    end = np.inf if time_budget is None else time.monotonic() + time_budget
    nodes = depth = 0
    proved = True
    for index, region in enumerate(specs):
        now = time.monotonic()
        result = _search(relaxed, input_star, model, region, now + (end - now) / (len(specs) - index),
                         node_budget - nodes)
        nodes, depth = nodes + result.nodes, max(depth, result.max_depth)
        if result.status is Status.SAT:
            return RefineResult(Status.SAT, nodes, depth, counterexample_x=result.counterexample_x)
        proved &= result.status is Status.UNSAT
    return RefineResult(Status.UNSAT if proved else Status.UNKNOWN, nodes, depth)


def _search(relaxed: Tuple[Star, _Crossing], input_star: Star, model, spec: LinearSpec, end: float,
            node_budget: int) -> RefineResult:
    """The tree of one region, depth first."""
    program = _Program(*relaxed, spec)
    if not program.usable:
        return RefineResult(Status.UNKNOWN, 0, 0)
    inputs = input_star.num_generators
    pending: List[np.ndarray] = [np.zeros(relaxed[1].column.size, dtype=np.int8)]
    nodes = depth = 0
    while pending:
        now = time.monotonic()
        if nodes >= node_budget or now >= end:
            return RefineResult(Status.UNKNOWN, nodes, depth)
        phases = pending.pop()
        nodes, depth = nodes + 1, max(depth, int(np.count_nonzero(phases)))
        closed, x = program.node(phases, end - now)
        if closed:
            continue
        if x is None:
            return RefineResult(Status.UNKNOWN, nodes, depth)
        a = np.clip(x[:inputs], program.lower[:inputs], program.upper[:inputs])
        unsafe, point, _ = is_true_counterexample(a, input_star, model, spec)
        if unsafe:
            return RefineResult(Status.SAT, nodes, depth, counterexample_x=point)
        neuron = program.split(phases, x)
        if neuron is None:
            return RefineResult(Status.UNKNOWN, nodes, depth)
        for phase in (_OFF, _ON):
            child = phases.copy()
            child[neuron] = phase
            pending.append(child)
    return RefineResult(Status.UNSAT, nodes, depth)
