"""
Splits of the input boxes of many regions at once, for a `GraphNet`.

`verify_regions` decides for each region, a box with unsafe sets of outputs,
whether an input of the box has an unsafe output. The boxes of all regions
share the waves of one search, so a property with thousands of small regions
costs a few batched passes. A region is safe when each of its parts is, and a
part is safe when for every unsafe set the bounds (`GraphBatch`) refute a row
of it over the whole part. A part that is not safe is halved.

Two searches take turns. The first bounds with the forms and one backward
pass, the second bounds the arguments of undecided operations by backward
passes too. Each covers every region by itself, so either may close a region.
"""

import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from n2v.refine.graph import GraphNet
from n2v.refine.graph_bounds import GraphBatch
from n2v.refine.input_split import _largest_effect, _split_dimension, _Tree
from n2v.refine.types import LinearSpec, Status

_BYTES = 200_000_000        # for the numbers of one wave
_MIN_WIDTH = 1e-9


@dataclass
class Region:
    """A box, and the unsafe sets of outputs {y : G y <= g for all rows}."""

    lb: np.ndarray
    ub: np.ndarray
    specs: Sequence[LinearSpec]


@dataclass
class RegionsResult:
    """`status` for each region, a counterexample for the regions with SAT,
    and the number of boxes that were bounded."""

    status: List[Status]
    points: List[Optional[np.ndarray]]
    boxes: int


class _Rows:
    """The rows of all regions as one array. Equal rows of a region are one."""

    def __init__(self, regions: Sequence[Region], outputs: int):
        found = []
        for region in regions:
            number, of = {}, []
            for spec in region.specs:
                if spec.g.size == 0:
                    raise ValueError("an unsafe set without a row holds every output")
                rows = np.column_stack([spec.G, np.ravel(spec.g)])
                of.append([number.setdefault(row.tobytes(), len(number)) for row in rows + 0.0])
            found.append((np.array([np.frombuffer(row) for row in number]), of))
        R, S = max(len(rows) for rows, _ in found), max(len(of) for _, of in found)
        self.G, self.g = torch.zeros((len(regions), R, outputs), dtype=torch.float64), torch.zeros((len(regions), R), dtype=torch.float64)
        self.member = torch.zeros((len(regions), S, R), dtype=torch.bool)       # which rows a set has
        self.used = np.zeros((len(regions), S), dtype=bool)
        for p, (rows, of) in enumerate(found):
            self.G[p, :len(rows)] = torch.as_tensor(rows[:, :-1].copy())
            self.g[p, :len(rows)] = torch.as_tensor(rows[:, -1].copy())
            self.used[p, :len(of)] = True
            for s, numbers in enumerate(of):
                self.member[p, s, numbers] = True


class _Search(_Tree):
    """The open parts of all regions in one search."""

    def __init__(self, rule, tighten: bool, regions: int):
        self.rule, self.tighten, self.pending, self.slivers = rule, tighten, 0, False
        self._chunks: list = []
        self.count = np.zeros(regions, dtype=np.int64)          # open parts of each region
        self.stuck = np.zeros(regions, dtype=bool)              # regions with a part too thin to halve
        self.wave, self.seconds = 1, 0.0


def wave_size(net: GraphNet, inputs: int, rows: int) -> int:
    """The number of boxes whose numbers fit in _BYTES."""
    numbers = sum(op.width for op in net.ops) * (inputs + 8) + max(
        op.width + max((m.columns for m in op.maps), default=0) for op in net.ops) * (2 * inputs + 2 * rows + 6)
    return int(np.clip(_BYTES // (8 * numbers), 1, 4096))


def verify_regions(net: GraphNet, regions: Sequence[Region], seconds: float, *, sweep_only: bool = False,
                   tighten: Tuple[bool, ...] = (False, True), max_boxes: Optional[int] = None) -> RegionsResult:
    """Decide regions by splits of their boxes.

    Args:
        net: The network.
        regions: The regions, with finite boxes.
        seconds: The limit. It is checked before every wave.
        sweep_only: Bound each region once, without splits.
        tighten: For each search whether it bounds the arguments of the
            nonlinear operations by backward passes.
        max_boxes: A limit on the number of boxes.

    Returns:
        UNSAT for a region is a proof, rounding included. SAT comes with an
        input whose float64 output is unsafe, which is still to be checked on
        the file. The rest is UNKNOWN.
    """
    end = time.monotonic() + seconds
    LB, UB = (np.vstack([np.asarray(x, dtype=np.float64).reshape(1, -1) for x in side]) for side in (
        [r.lb for r in regions], [r.ub for r in regions]))
    status, points = [Status.UNKNOWN] * len(regions), [None] * len(regions)
    if not (np.isfinite(LB).all() and np.isfinite(UB).all() and (LB <= UB).all()):
        return RegionsResult(status, points, 0)
    rows = _Rows(regions, net.outputs)
    vary = np.flatnonzero((UB > LB).any(0))
    largest = wave_size(net, len(vary), rows.G.shape[1])
    boxes, is_open = 0, np.ones(len(regions), dtype=bool)

    def bound(search, lb, ub, depth, sets, owner):
        """Bound a wave, and give the search the halves of the open boxes.
        Returns which boxes are not safe yet."""
        nonlocal boxes
        o = owner[:, 0]
        low, high = LB[o], UB[o]
        low[:, vary], high[:, vary] = lb, ub
        batch, losses = GraphBatch(net, low, high, vary, search.tighten), {}
        G, g = rows.G[o], rows.g[o]
        margin, C = batch.outputs(G, g, losses)
        member, was_open = rows.member[o], torch.as_tensor(sets)
        best = torch.where(member, margin[:, None], -np.inf).amax(-1)       # the best row of each set
        left = was_open & ~(best > 0)
        boxes += len(o)
        not_safe = left.any(1)
        some = torch.nonzero(not_safe).flatten()
        if not len(some):
            return not_safe.numpy()
        # The row that decides on the split: the best one of the set that is furthest from being refuted.
        hard = torch.where(left, best, np.inf).argmin(1)
        at = torch.arange(len(o))
        row = torch.where(member[at, hard], margin, -np.inf).argmax(1)
        effect = batch.effects(C, losses, row)[some].numpy()
        # A point where the linear function is least, and the middle of the box.
        parts = some.numpy()
        corner = np.where(C[at, row].numpy() >= 0, low, high)[parts]
        for x in (corner, (low + (high - low) / 2)[parts]):
            y = net(torch.as_tensor(x))
            unsafe = (torch.einsum("brm,bm->br", G[some], y) <= g[some])
            hit = ((unsafe[:, None] | ~member[some]).all(-1) & torch.as_tensor(rows.used[o])[some]).any(-1)
            for i in torch.nonzero(hit).flatten().tolist():
                p = int(o[parts[i]])
                if is_open[p]:
                    is_open[p], status[p], points[p] = False, Status.SAT, x[i].copy()
        some, effect = parts[is_open[o[parts]]], effect[is_open[o[parts]]]
        if sweep_only or not len(some):
            return not_safe.numpy()
        width = ub[some] - lb[some]
        thin = ~(width > _MIN_WIDTH).any(1)
        search.stuck[o[some[thin]]] = True
        some, effect = some[~thin], effect[~thin]
        if len(some):
            before = search.pending
            search.halve(lb[some], ub[some], depth[some], left.numpy()[some], np.nan_to_num(effect), _MIN_WIDTH, owner[some])
            assert search.pending == before + 2 * len(some)
            np.add.at(search.count, o[some], 2)
        return not_safe.numpy()

    def timed(search, *chunk):
        start = time.monotonic()
        not_safe = bound(search, *chunk)
        search.seconds += (used := time.monotonic() - start)
        full = len(chunk[0]) >= search.wave
        if used > 1.0:
            search.wave = max(1, min(search.wave, len(chunk[0])) // 2)
        elif used < 0.4 and full:
            search.wave = min(largest, 2 * search.wave)
        return not_safe

    searches: List[_Search] = []
    with torch.no_grad():
        while is_open.any() and time.monotonic() < end and (max_boxes is None or boxes < max_boxes):
            if len(searches) < len(tighten) and (not searches or not sweep_only) and all(s.seconds > 1.0 for s in searches):
                # A new search first goes once over all open regions.
                search = _Search(_largest_effect, tighten[len(searches)], len(regions))
                search.wave = min(largest, 64)
                searches.append(search)
                todo, whole = np.flatnonzero(is_open), True
                while len(todo):
                    if time.monotonic() > end:
                        whole = False
                        break
                    now, todo = todo[:search.wave], todo[search.wave:]
                    not_safe = timed(search, LB[now][:, vary], UB[now][:, vary], np.zeros(len(now), dtype=np.int64),
                                     rows.used[now], now[:, None])
                    for p in now[~not_safe]:
                        is_open[p], status[p] = False, Status.UNSAT
                if not whole or sweep_only:
                    break
                continue
            # The search that had less time goes on.
            alive = [s for s in searches if s.pending]
            if not alive:
                if len(searches) == len(tighten):
                    break
                for s in searches:
                    s.seconds = np.inf
                continue
            search = min(alive, key=lambda s: s.seconds)
            lb, ub, depth, sets, owner = search.take(min(search.wave, search.pending))
            np.subtract.at(search.count, owner[:, 0], 1)
            keep = is_open[owner[:, 0]] & ~search.stuck[owner[:, 0]]
            if not keep.any():
                continue
            timed(search, lb[keep], ub[keep], depth[keep], sets[keep], owner[keep])
            touched = np.unique(owner[keep, 0])
            for p in touched[(search.count[touched] == 0) & ~search.stuck[touched] & is_open[touched]]:
                is_open[p], status[p] = False, Status.UNSAT
    return RegionsResult(status, points, boxes)
