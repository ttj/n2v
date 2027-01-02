"""Search for an input at which many conditions on the outputs hold together, with linear programs.

Around almost every input a ReLU network is linear. With the conditions G y <= g on its outputs y, and the slopes J of
G y at the input x, the conditions at x + dx are exceeded by e + J dx as long as no ReLU changes its sign. A small
linear program finds the step after which the worst condition is exceeded least,

    minimize t   with   e + J dx <= t,   x + dx in the box,   |dx| <= r times the sides of the box.

It weighs all conditions against each other. A gradient step follows the worst condition, or a sum, and the next step
undoes what it did for another one. And a step by signs moves every input towards an end of its range, while the
inputs that meet many conditions lie partly inside.

The network is then run at some points along the step, and the best one is the start of the next program. Where a
ReLU changes its sign before the end of the step, the slopes on the other side join the program, which then knows both
sides of the kink (a bundle method). A descent ends where no step helps, and the search goes on from another input.

The idea is the one of Bastani, Ioannou, Lampropoulos, Vytiniotis, Nori and Criminisi, "Measuring Neural Net
Robustness with Constraints", NeurIPS 2016, arXiv 1605.07262, who search the linear region of an input with a linear
program.

A network with other layers is linear nowhere, and then a program describes it only near x. So a program decides
nothing. A point counts by the outputs of the network there, and a search that finds none has shown nothing.
"""

from typing import Any, Callable, List, NamedTuple, Optional, Tuple

import numpy as np
import torch

from n2v._budget import check_time, out_of_memory
from n2v.utils.lpsolver import solve_lp

_STEPS = 40                             # the most programs of one descent
# The points along a step at which the network runs, as shares of the step.
_ALONG = (1.0, 0.75, 0.5, 0.3, 0.15, 0.07, 0.03, 0.01, 0.003, 0.0008, 0.0002)
_BEYOND = 3                             # of these, where the slopes are taken when none is better than the start
# The size r of a step as a share of the box: at first, the least, and its change after a good and after a bad step.
_FIRST, _LEAST, _GROWS, _FALLS = 0.5, 1e-6, 2.0, 0.35
_SHORT = 0.1                            # a step of which less than this share was good was too long
_PIECES = 6                             # the most slopes from other points in one program
_GAIN = 1e-3                            # a program that promises less than this share of the excess ends the descent
_PATIENCE, _PROGRESS = 6, 0.9           # so many steps have to bring the excess below this share of what it was
_TINY = 1e-9                            # slopes below this share of the largest one of a row count as zero


class _Piece(NamedTuple):
    """The conditions as a linear function around one input: `excess` + `slopes` (u - `at`), in shares u of the box."""
    at: np.ndarray
    excess: np.ndarray
    slopes: np.ndarray


def slopes(call: Callable, x: torch.Tensor, G: torch.Tensor, most: int) -> torch.Tensor:
    """The slopes d(G y)/dx at each point of a batch: (B, R, n) for the points (B, n), the rows (B, R, m) and the
    network `call` from (B, n) to (B, m). At most `most` rows of all points together go back at once."""
    x = x.detach().requires_grad_(True)
    y = call(x)
    if not y.requires_grad:
        return torch.zeros(*G.shape[:2], x.shape[1], dtype=x.dtype, device=x.device)
    rows = G.transpose(0, 1).to(y.dtype)

    def back(some, **together):
        grad, = torch.autograd.grad(y, x, some, retain_graph=True, allow_unused=True, **together)
        return torch.zeros(*some.shape[:-1], x.shape[1], dtype=x.dtype, device=x.device) if grad is None else grad

    parts: List[torch.Tensor] = []
    for some in rows.split(max(1, most // len(x))):
        try:
            parts.append(back(some, is_grads_batched=True))
        except RuntimeError as e:
            if out_of_memory(e):
                raise
            parts.extend(back(row)[None] for row in some)       # a layer that takes one row at a time
    return torch.nan_to_num(torch.cat(parts).transpose(0, 1), nan=0.0, posinf=0.0, neginf=0.0)


def _program(pieces: List[_Piece], at: np.ndarray, excess: np.ndarray,
             reach: float) -> Optional[Tuple[np.ndarray, float]]:
    """The step from `at` with sides of at most `reach` after which the largest excess of all pieces is least, and
    that excess. None when HiGHS has no answer. At `at` no piece may be above the `excess` measured there: the
    network is not convex, and slopes from elsewhere would otherwise forbid the place where it is."""
    there = [np.minimum(piece.excess + piece.slopes @ (at - piece.at), excess) for piece in pieces]
    matrix, limits = np.vstack([piece.slopes for piece in pieces]), -np.concatenate(there)
    largest = np.abs(matrix).max(1, keepdims=True)
    matrix = np.where(np.abs(matrix) < _TINY * largest, 0.0, matrix)
    low, high = np.maximum(-at, -reach), np.minimum(1.0 - at, reach)
    cost = np.zeros(len(at) + 1)
    cost[-1] = 1.0
    step, least, status, _ = solve_lp(cost, np.hstack([matrix, -np.ones((len(matrix), 1))]), limits,
                                      lb=np.append(low, -np.inf), ub=np.append(high, np.inf), lp_solver='highs')
    return None if status != 'optimal' else (np.clip(step[:-1], low, high), least)


class _Descent:
    """One point on its way, in shares of its box: where it is, how far the next step may go, and what it knows."""

    def __init__(self, at: np.ndarray, excess: np.ndarray):
        self.at, self.excess, self.reach = at, excess, _FIRST
        self.here: Optional[_Piece] = None              # the slopes where it is
        self.others: List[_Piece] = []                  # and beyond the kinks that it met
        self.past = [self.margin]

    @property
    def margin(self) -> float:
        return float(self.excess.max())

    def step(self) -> Optional[np.ndarray]:
        """The next step, None when no step within the box promises enough."""
        for reach in (self.reach, 1.0):
            found = _program([self.here, *self.others], self.at, self.excess, reach)
            if found is not None and self.margin - found[1] > _GAIN * abs(self.margin):
                self.reach = reach
                return found[0]
        return None

    def move(self, points: np.ndarray, excess: np.ndarray) -> Optional[int]:
        """Goes to the best of the points along the step. Returns which of them lies beyond the kink that ended the
        step, None without one."""
        margins = excess.max(1)
        best = int(margins.argmin())
        better = margins[best] < self.margin
        if better:
            self.at, self.excess, self.here = points[best], excess[best], None
            if best == 0:
                self.reach = min(1.0, _GROWS * self.reach)
            elif _ALONG[best] < _SHORT:
                self.reach = max(_LEAST, self.reach / 2)
        else:
            self.reach *= _FALLS
        self.past.append(self.margin)
        return _BEYOND if not better else best - 1 if best else None

    def arrived(self) -> bool:
        """Whether the last steps brought too little to go on."""
        before = self.past[-1 - _PATIENCE] if len(self.past) > _PATIENCE else np.inf
        return self.reach < _LEAST or before - self.margin < (1.0 - _PROGRESS) * abs(before)


def descend(call: Callable, G: torch.Tensor, g: torch.Tensor, x: torch.Tensor, low: torch.Tensor, high: torch.Tensor,
            offer: Callable, *, steps: int = _STEPS, most: int = 4096) -> Tuple[Any, torch.Tensor, torch.Tensor]:
    """Move each point of a batch to where its rows G y <= g hold together, as far as linear programs bring it.

    The limit of `n2v._budget.time_limit` around the call holds, also inside a program.

    Args:
        call: The network on flat inputs, (B, n) to (B, m).
        G: The rows of each point in float64, (B, R, m).
        g: Their limits, (B, R). A row with the limit infinity always holds.
        x: The points, (B, n), in the number type of the network.
        low, high: The box of each point, as `x`.
        offer: Called with points (K, n), by how much each exceeds its rows, (K,), and the numbers (K,) of the points
            of the batch that they come from. Its first result that is not None ends the search.
        steps: The most programs for each point.
        most: The most inputs in one forward pass, and the most rows in one backward pass.

    Returns:
        (what `offer` returned or None, the best points, by how much each exceeds its rows).
    """
    width = high.double() - low.double()
    rows = [np.flatnonzero(row) for row in torch.isfinite(g).cpu().numpy()]
    shares = np.array(_ALONG)[:, None]

    def measured(points: torch.Tensor, of: torch.Tensor) -> torch.Tensor:
        """The excess (b, A, R) of the points (b, A, n) over the rows of the points `of` (b,) of the batch."""
        check_time()
        with torch.no_grad():
            y = torch.cat([call(part).double() for part in points.flatten(0, 1).split(most)])
        excess = y.reshape(*points.shape[:2], -1) @ G[of].transpose(1, 2) - g[of][:, None]
        return torch.nan_to_num(excess, nan=torch.inf, posinf=torch.inf, neginf=-torch.inf)

    def offered(points, excess, of):
        return offer(points.flatten(0, 1), excess.amax(2).flatten(), of.repeat_interleave(points.shape[1]))

    everyone = torch.arange(len(x), device=x.device)
    excess = measured(x[:, None], everyone)
    answer = offered(x[:, None], excess, everyone)
    at = torch.where(width > 0, (x.double() - low) / width, 0.0).cpu().numpy()
    points = [_Descent(a, e[r]) for a, e, r in zip(at, excess[:, 0].cpu().numpy(), rows)]
    x, active, beyond = x.clone(), [i for i, point in enumerate(points) if np.isfinite(point.margin)], []
    for _ in range(steps):
        if answer is not None or not active:
            break
        # Slopes where a point has moved to, and beyond the kinks.
        new = [(i, x[i], points[i].at, points[i].excess) for i in active if points[i].here is None]
        ask = new + [part for part in beyond if part[0] in active]
        if ask:
            of = torch.tensor([part[0] for part in ask], device=x.device)
            found = slopes(call, torch.stack([part[1] for part in ask]), G[of], most).double() * width[of][:, None]
            for number, ((i, _, where, over), J) in enumerate(zip(ask, found.cpu().numpy())):
                piece = _Piece(where, over, J[rows[i]])
                if number < len(new):
                    points[i].here = piece
                else:
                    points[i].others = [*points[i].others, piece][-_PIECES:]
        ahead = {i: step for i in active if (step := points[i].step()) is not None}
        active = list(ahead)
        if not active:
            break
        of = torch.tensor(active, device=x.device)
        along = torch.as_tensor(np.stack([shares * step for step in ahead.values()]), device=x.device)
        tried = (x[of].double()[:, None] + along * width[of][:, None]).to(x.dtype)
        tried = torch.clamp(tried, low[of][:, None], high[of][:, None])
        excess = measured(tried, of)
        answer = offered(tried, excess, of)
        where = torch.where(width[of][:, None] > 0, (tried.double() - low[of][:, None]) / width[of][:, None], 0.0)
        beyond = []
        for i, candidates, places, over in zip(active, tried, where.cpu().numpy(), excess.cpu().numpy()):
            before, over = points[i].here, over[:, rows[i]]
            kink = points[i].move(places, over)
            if points[i].here is not before:
                x[i] = candidates[int(over.max(1).argmin())]
            if kink is not None:
                beyond.append((i, candidates[kink], places[kink], over[kink]))
        active = [i for i in active if not points[i].arrived()]
    return answer, x, torch.tensor([point.margin for point in points], dtype=torch.float64, device=x.device)
