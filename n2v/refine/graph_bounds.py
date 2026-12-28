"""
Bounds of a `GraphNet` over many boxes at once.

One forward pass gives each value v of the network a form over the box,

    v = c + A e + d,   e in [-1, 1]^k,   |d| <= r,

with one column of A for each of the k inputs that change, and an interval,
which is better where a value cannot be negative. It costs about k + 5
evaluations of the network, whatever the widths are. A nonlinear operation
takes the interval [l, u] of its argument and is replaced there by a line with
a constant below and one above. A product x y of two values with centres p, q
and radii s, t is within s t of q x + p y - p q (McCormick, the mean of the
two planes).

A backward pass (CROWN) then bounds rows of the output, and on request the
arguments of ReLUs that the forms leave undecided. It is tighter, since
errors with opposite signs cancel in the coefficients. It also bounds the
products together. With the forms of both factors around their centres, what
the planes leave of a row is e' Q e with one matrix Q for all products, plus
the terms with d. For a sum such as x' P x with P positive definite this is
at least 0, and more next to the end where the linear part is least, while the
products one by one lose the sum of all s t.

Rounding. Everything is float64. A computed number differs from the exact one
by at most K times the sum of the magnitudes that went into it, where K is
gamma_k for more operations than the whole pass has (`GraphNet.terms`), times
a safety factor. The forms put this error into r. The backward pass takes the
coefficients it has computed as given, so an error in them counts once, times
the size of the value they stand for. The lines of an operation are moved
outward by more than their own rounding. Sigmoid and tanh are taken to be
right to 2^-45.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from n2v.refine.crown_bounds import _relu_relax
from n2v.refine.graph import GraphNet
from n2v.utils.ns_certificate import _SAFETY, _gamma

_U = 2.0 ** -53
_ELEMENTARY = 2.0 ** -44            # the error of sigmoid and tanh, with a reserve
_ROWS = 64                          # backward passes for one operation on one box
_JOINT = 12                         # changing inputs up to which the products are bounded jointly
_CORNERS = 7                        # changing inputs up to which the corners of the box are looked at


def changing_inputs(lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """For each box k different inputs, (B, k), that hold all inputs with
    ub > lb. k is the most such inputs of a box."""
    change = ub > lb
    return np.argsort(~change, axis=1, kind="stable")[:, :change.sum(1).max(initial=0)]


def _middle(lo: torch.Tensor, hi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """A centre and a radius that cover [lo, hi]."""
    m = lo + (hi - lo) / 2
    return m, torch.maximum(hi - m, m - lo) * (1 + 4 * _U)


def _lines(kind: str, l: torch.Tensor, u: torch.Tensor):
    """(slope, low, high) with slope x + low <= f(x) <= slope x + high on
    [l, u], rounding included. A reciprocal needs l > 0."""
    if kind == "relu":
        _, slope, high = _relu_relax(l, u)
        return slope, torch.zeros_like(high), high
    if kind == "square":                    # x^2 - s x is least at s / 2 and greatest at an end
        slope = l + u
        ends = torch.maximum(l * (l - slope), u * (u - slope))
        size = (l.abs() + u.abs()) ** 2
        return slope, -slope ** 2 / 4 - 8 * _U * size, ends + 16 * _U * size
    if kind == "cube":                      # x^3 - s x is least at t and greatest at -t, t = sqrt(s / 3), or at an end
        slope = l * l + l * u + u * u
        t = torch.sqrt(slope / 3)
        ends, turn = torch.stack([l * (l * l - slope), u * (u * u - slope)]), 2 * t ** 3
        pad = 32 * _U * (l.abs() + u.abs()) ** 3
        return (slope, torch.where(u > 0, torch.minimum(ends.amin(0), -turn), ends.amin(0)) - pad,
                torch.where(l < 0, torch.maximum(ends.amax(0), turn), ends.amax(0)) + pad)
    if kind == "reciprocal":                # 1/x + s x is least at 1/sqrt(s), with the value 2 sqrt(s)
        steep = 1 / (l * u)
        size = 1 / l + 1 / u + steep * u
        ends = torch.maximum(1 / l + steep * l, 1 / u + steep * u)
        return -steep, 2 * torch.sqrt(steep) - 16 * _U * size, ends + 16 * _U * size
    # The slope of a sigmoid or tanh is least at an end, and f(x) - s x with
    # s below it does not decrease.
    low, high = (torch.sigmoid if kind == "sigmoid" else torch.tanh)(torch.stack([l, u]))
    slopes = [y * (1 - y) if kind == "sigmoid" else (1 - y) * (1 + y) for y in (low, high)]
    slope = (torch.minimum(*slopes) * (1 - 1e-9) - 1e-13).clamp_min(0.0)
    pad = _ELEMENTARY * (1 + slope * torch.maximum(l.abs(), u.abs()))
    return slope, low - slope * l - pad, high - slope * u + pad


def _range(kind: str, l: torch.Tensor, u: torch.Tensor):
    """The ends of f over [l, u], outward."""
    if kind == "relu":
        return l.clamp_min(0.0), u.clamp_min(0.0)
    if kind == "square":
        far = torch.maximum(l.abs(), u.abs())
        near = torch.where((l <= 0) & (u >= 0), 0.0, torch.minimum(l.abs(), u.abs()))
        return near ** 2 * (1 - 4 * _U), far ** 2 * (1 + 4 * _U)
    if kind == "cube":
        low, high = l ** 3, u ** 3
        return low - 4 * _U * low.abs(), high + 4 * _U * high.abs()
    if kind == "reciprocal":
        return 1 / u * (1 - 4 * _U), 1 / l * (1 + 4 * _U)
    low, high = (torch.sigmoid if kind == "sigmoid" else torch.tanh)(torch.stack([l, u]))
    return low - _ELEMENTARY, high + _ELEMENTARY


def _corners(k: int) -> torch.Tensor:
    """The corners of [-1, 1]^k as columns, over their pairwise products: (k + k^2, 2^k)."""
    e = 2.0 * ((torch.arange(2 ** k)[None] >> torch.arange(k)[:, None]) & 1).double() - 1.0
    return torch.cat([e, (e[:, None] * e[None]).reshape(k * k, -1)])


def _below_quadratic(g: torch.Tensor, Q: torch.Tensor):
    """Lower bounds of q(e) = g e + e' Q e over e in [-1, 1]^k, for g (M, k)
    and Q (M, k, k).

    Q is split by the signs of its eigenvalues into P + N. The convex part is
    above each of its tangent planes, e' P e >= 2 z' P e - z' P z, and z is
    chosen near the least point of g e + e' P e. The concave part is least at
    a corner, and at least minus the sum of |N_ij|. The bounds have a reserve
    that is far above the error of the eigenvalues.

    Returns:
        (constant (M,), slope (M, k), least (M,)) with
        q(e) >= constant + slope e and q(e) >= least on the box.
    """
    k = Q.shape[-1]
    S = (Q + Q.transpose(-1, -2)) / 2
    values, vectors = torch.linalg.eigh(S)
    P = (vectors * values.clamp_min(0.0)[:, None]) @ vectors.transpose(-1, -2)
    N = S - P
    reserve = 1e-9 * (S.abs() + P.abs()).sum((-1, -2))
    z = -torch.sign(g)
    for _ in range(3):
        for i in range(k):
            curve = P[:, i, i]
            rest = g[:, i] + 2 * ((P[:, i] * z).sum(-1) - curve * z[:, i])
            z[:, i] = torch.where(curve > 0, -rest / (2 * curve + 1e-300), -torch.sign(rest)).clamp(-1.0, 1.0)
    Pz = (P @ z[..., None]).squeeze(-1)
    slope, base = g + 2 * Pz, -(z * Pz).sum(-1) - reserve
    constant = base - N.abs().sum((-1, -2))
    least = constant - slope.abs().sum(-1)
    if k <= _CORNERS:
        at_corners = torch.cat([slope, N.reshape(-1, k * k)], 1) @ _corners(k)
        size = slope.abs().sum(-1) + N.abs().sum((-1, -2))
        least = torch.maximum(least, base + at_corners.amin(1) - 1e-12 * size)
    return constant, slope, least


class GraphBatch:
    """The bounds of all operations of a network over B boxes.

    Args:
        net: The network.
        lb: The lower ends of the boxes, (B, n).
        ub: The upper ends of the boxes, (B, n).
        vary: For each box the numbers of k different inputs, (B, k), among
            them all that change in it. By default as few as possible.
        tighten: Bound the arguments of undecided ReLUs, and of the other
            nonlinear operations, by backward passes too.

    Attributes:
        lo, hi: For each operation the bounds of its values, (B, width).
        valid: False for a box on which an operation has no finite bounds.
    """

    def __init__(self, net: GraphNet, lb, ub, vary: Optional[np.ndarray] = None, tighten: bool = False):
        self.net = net
        lb, ub = (np.asarray(end, dtype=np.float64) for end in (lb, ub))
        self.vary = torch.as_tensor(changing_inputs(lb, ub) if vary is None else vary)
        lb, ub = torch.as_tensor(lb), torch.as_tensor(ub)
        self.boxes, n = lb.shape
        self.k = k = self.vary.shape[1]
        self.K = 2 * _SAFETY * _gamma(net.terms + 4 * k + 2 * k ** 2 + 16)
        self.valid = torch.ones(self.boxes, dtype=torch.bool)
        self.c: List[torch.Tensor] = []
        self.A: List[torch.Tensor] = []
        self.r: List[torch.Tensor] = []
        self.lo: List[torch.Tensor] = []
        self.hi: List[torch.Tensor] = []
        self.half: List[torch.Tensor] = []          # at least |v - c|
        self.size: List[torch.Tensor] = []          # at least |v|, and at least the sum of the parts of the form
        self.cost: Dict[int, torch.Tensor] = {}     # for affine operations: M |x| + |b|
        self.lines: Dict[int, tuple] = {}           # for the others: what the backward pass needs
        self.joint: Dict[int, tuple] = {}           # for products: which are bounded jointly, and what that leaves
        centre, self.radius = _middle(lb, ub)
        A = torch.zeros((self.boxes, k, n), dtype=torch.float64)
        A.scatter_(2, self.vary[..., None], self.radius.gather(1, self.vary)[..., None])
        self._store(centre, A, torch.zeros_like(centre), lb, ub)
        for j, op in enumerate(net.ops[1:], start=1):
            if op.kind == "affine":
                self._affine(j, op)
                continue
            if tighten:
                for source in op.of:
                    self._tighten(source, op.kind)
            (self._product if op.kind == "product" else self._unary)(j, op)

    # ---- forward ----

    def _store(self, c, A, r, lo=None, hi=None) -> None:
        reach = A.abs().sum(1)
        size = (c.abs() + reach + r) * (1 + self.K)
        half = reach + r + self.K * size
        low, high = c - half, c + half
        self.c.append(c)
        self.A.append(A)
        self.r.append(r)
        self.half.append(half)
        self.lo.append(low if lo is None else torch.maximum(low, lo))
        self.hi.append(high if hi is None else torch.minimum(high, hi))
        self.size.append(size)

    def _affine(self, j, op) -> None:
        """The form of W x + b, cut with the interval of W x + b for x in its interval."""
        B, k = self.boxes, self.k
        both = torch.zeros((B * (k + 2), op.width), dtype=torch.float64)
        sizes = torch.zeros((3 * B, op.width), dtype=torch.float64)
        for linear, s in zip(op.maps, op.of):
            middle, radius = _middle(self.lo[s], self.hi[s])
            both = both + linear.forward(torch.cat([self.c[s][:, None], middle[:, None], self.A[s]], 1).reshape(B * (k + 2), -1))
            sizes = sizes + linear.size(torch.cat([self.r[s], self.size[s], radius]))
        both = both.reshape(B, k + 2, op.width)
        r, size, radius = sizes.reshape(3, B, op.width)
        self.cost[j] = (size + op.b_size) * (1 + self.K)
        # The middle and the radius are at most twice the size.
        middle, radius = both[:, 1] + op.b, radius + 4 * self.K * self.cost[j]
        self._store(both[:, 0] + op.b, both[:, 2:].contiguous(), r * (1 + self.K) + self.K * self.cost[j],
                    middle - radius, middle + radius)

    def _unary(self, j, op) -> None:
        s, = op.of
        l, u = self.lo[s], self.hi[s]
        if op.kind == "reciprocal":
            bad = (l < 1e-100) | (u > 1e100)
            self.valid &= ~bad.any(1)
            l, u = torch.where(bad, 1.0, l), torch.where(bad, 1.0, u)
        slope, low, high = _lines(op.kind, l, u)
        first = _relu_relax(l, u)[0] if op.kind == "relu" else slope
        size = torch.maximum(first.abs(), slope.abs()) * self.size[s] + low.abs() + high.abs()
        self.lines[j] = first, slope, low, high, size
        self._store(slope * self.c[s] + (low + high) / 2, slope[:, None] * self.A[s],
                    slope.abs() * self.r[s] + (high - low) / 2 + self.K * size, *_range(op.kind, l, u))

    def _product(self, j, op) -> None:
        a, b = op.of
        (p, s), (q, t) = _middle(self.lo[a], self.hi[a]), _middle(self.lo[b], self.hi[b])
        # Around the centres of the forms, unless an interval is clearly better.
        joint = self.half[a] * self.half[b] <= 1.5 * s * t
        p, s = torch.where(joint, self.c[a], p), torch.where(joint, self.half[a], s)
        q, t = torch.where(joint, self.c[b], q), torch.where(joint, self.half[b], t)
        size = q.abs() * self.size[a] + p.abs() * self.size[b] + (p * q).abs() + s * t
        self.lines[j] = q, p, -p * q, s * t, size
        # What is left of s t without the product of the linear parts, where that one is bounded jointly.
        rest = s * t - self.A[a].abs().sum(1) * self.A[b].abs().sum(1)
        self.joint[j] = joint, rest.clamp_min(0.0) + self.K * s * t
        ends = torch.stack([x * y for x in (self.lo[a], self.hi[a]) for y in (self.lo[b], self.hi[b])])
        pad = 4 * _U * ends.abs().amax(0)
        self._store(q * self.c[a] + p * self.c[b] - p * q, q[:, None] * self.A[a] + p[:, None] * self.A[b],
                    q.abs() * self.r[a] + p.abs() * self.r[b] + s * t + self.K * size,
                    ends.amin(0) - pad, ends.amax(0) + pad)

    # ---- backward ----

    def _tighten(self, source: int, kind: str, block: int = 4096) -> None:
        """Bound the arguments of a nonlinear operation by backward passes, on
        each box for the _ROWS entries whose lines are furthest apart."""
        if self.net.ops[source].kind == "input":
            return
        lo, hi = self.lo[source], self.hi[source]
        is_open = (lo < 0) & (hi > 0) if kind == "relu" else hi > lo
        if lo.shape[1] > _ROWS:
            apart = torch.where(is_open, torch.minimum(-lo, hi) if kind == "relu" else hi - lo, 0.0)
            is_open &= apart >= torch.topk(apart, _ROWS, dim=1).values[:, -1:]
        lo, hi = lo.clone(), hi.clone()
        for rows in torch.nonzero(is_open).split(block):
            if not len(rows):
                break
            box, entry = rows.unbind(1)
            C = torch.zeros((len(rows), 2, lo.shape[1]), dtype=torch.float64)
            C[torch.arange(len(rows)), 0, entry] = 1.0
            C[torch.arange(len(rows)), 1, entry] = -1.0
            low = self.backward(source, C, box)[2]
            lo[box, entry] = torch.maximum(lo[box, entry], low[:, 0])
            hi[box, entry] = torch.minimum(hi[box, entry], -low[:, 1])
        self.lo[source], self.hi[source] = lo, hi

    def backward(self, last: int, rows: torch.Tensor, box: Optional[torch.Tensor] = None, losses: Optional[dict] = None):
        """Lower bounds of rows of operation `last`.

        Args:
            last: The number of the operation.
            rows: The coefficients, (N, R, width).
            box: For each of the N the number of its box. None for all boxes in order.
            losses: Receives for each nonlinear operation how far each row
                can lie above the line in use, entry by entry, (N, R, width).

        Returns:
            (low (N, R), C (N, R, n), sharp (N, R)): the coefficients C of the
            inputs in a linear function that is below the rows, its least value
            on the box, and a bound of the rows that can be better.
        """
        def of(x):
            return (x if box is None else x[box]).unsqueeze(1)

        L: Dict[int, torch.Tensor] = {last: rows}
        shape, total, cost = rows.shape[:2], 0.0, 0.0
        k = self.k
        Q, single, rests, products = 0.0, 0.0, 0.0, False

        def add(j, part):
            nonlocal cost
            if j in L:
                part = L[j] + part
                cost = cost + (part.abs() * of(self.size[j])).sum(-1)
            L[j] = part

        for j in range(last, 0, -1):
            if j not in L:
                continue
            op, C = self.net.ops[j], L.pop(j)
            size = C.abs()
            if op.kind == "affine":
                total = total + C @ op.b
                cost = cost + (size * of(self.cost[j])).sum(-1)
                for linear, s in zip(op.maps, op.of):
                    add(s, linear.adjoint(C.reshape(-1, op.width)).reshape(*shape, -1))
                continue
            first, slope, low, high, sizes = map(of, self.lines[j])
            cost = cost + (size * sizes).sum(-1)
            if op.kind == "product":                    # low and high are here the constant and the radius
                loss = size * high
                total = total + (C * low).sum(-1)
                single = single + loss.sum(-1)
                if k <= _JOINT:
                    joint, rest = map(of, self.joint[j])
                    a, b = ((x if box is None else x[box]) for x in (self.A[op.of[0]], self.A[op.of[1]]))
                    Q = Q + torch.einsum("nrkw,nlw->nrkl", (C * joint)[:, :, None] * a[:, None], b)
                    rests = rests + torch.where(joint, size * rest, loss).sum(-1)
                products = True
                if losses is not None:
                    losses[j] = loss
                add(op.of[0], C * first)
                add(op.of[1], C * slope)
                continue
            positive = C > 0
            if losses is not None:
                gap = high - low
                if op.kind == "relu":                   # the largest distance of the lower line, where it is used
                    l, u = of(self.lo[op.of[0]]), of(self.hi[op.of[0]])
                    gap = torch.where(positive, torch.minimum(-l, u).clamp_min(0.0), high)
                losses[j] = size * gap
            total = total + (C * torch.where(positive, low, high)).sum(-1)
            add(op.of[0], C * torch.where(positive, first, slope))
        C = L.pop(0, None)
        if C is None:
            C = rows.new_zeros((*shape, self.net.inputs))
        cost = cost + (C.abs() * of(self.size[0])).sum(-1)
        total = total + (C * of(self.c[0])).sum(-1) - 1.01 * self.K * cost - 1e-290
        reach = (C.abs() * of(self.radius)).sum(-1)
        low = total - single - reach
        sharp = low
        if products and k <= _JOINT and bool((some := Q.abs().sum((-1, -2)) > 0).any()):
            some &= torch.isfinite(low)
            row = torch.nonzero(some)[:, 0]
            columns, radius = (x if box is None else x[box] for x in (self.vary, self.radius))
            columns = columns[row]
            radius = radius[row].gather(1, columns)
            constant, slope, least = _below_quadratic(C[some].gather(1, columns) * radius, Q[some])
            base = total[some] - rests[some]
            joint = base + constant - slope.abs().sum(-1) * (1 + 4 * k * _U)
            better = joint > low[some]
            sharp = low.clone()
            sharp[some] = torch.maximum(torch.maximum(low[some], joint), base + least)
            low[some] = torch.where(better, joint, low[some])
            turned = torch.where(radius > 0, slope / torch.where(radius > 0, radius, 1.0), 0.0)
            C[some] = torch.where(better[:, None], C[some].scatter(1, columns, turned), C[some])
        return low, C, sharp

    def outputs(self, rows: torch.Tensor, g: torch.Tensor, losses: Optional[dict] = None):
        """Lower bounds of rows y - g over each box, for rows (B, R, m) and g
        (B, R): (the least value of a linear function below them, its
        coefficients of the inputs, a bound that can be better)."""
        low, C, sharp = self.backward(len(self.net.ops) - 1, rows, losses=losses)
        margin, sharp = (torch.where(self.valid[:, None], x - g - 4 * _U * (x.abs() + g.abs()), -np.inf) for x in (low, sharp))
        return margin, C, sharp

    def effects(self, C: torch.Tensor, losses: dict, weights: torch.Tensor) -> torch.Tensor:
        """How much each changing input matters for the bound of a sum of the
        rows with the weights (B, R), (B, k): its part of the linear function,
        and its share in the intervals on which the operations leave their
        lines."""
        weights = weights[:, None]
        effect = (weights @ C)[:, 0].gather(1, self.vary).abs() * self.radius.gather(1, self.vary)
        for j, loss in losses.items():
            for s in self.net.ops[j].of:
                parts = self.A[s].abs()
                share = parts / (parts.sum(1, keepdim=True) + self.r[s][:, None] + 1e-300)
                effect = effect + (share * (weights @ loss)).sum(-1)
        return effect
