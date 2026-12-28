"""Search for counterexamples from many starting points at once.

A graphics card runs a batch of hundreds of inputs in about the time of one.
So the gradient descents of `n2v.utils.falsify`, one after the other, become
one descent of a batch, over all regions of a question together.

A point that is found only suggests a counterexample. The caller confirms it
on the original network.
"""

import copy
import logging
import time
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from n2v.sets.halfspace import HalfSpace
from n2v.utils.falsify import _model_types

logger = logging.getLogger(__name__)

# (lb, ub, groups): a box and its unsafe set. The groups all hold, and a group holds when one of its half-spaces does.
AttackRegion = Tuple[np.ndarray, np.ndarray, List[List[HalfSpace]]]

_STEPS = 60                             # of one descent
_FIRST_BATCH, _LARGEST_BATCH = 32, 4096
_ROUND = 2.0                            # seconds: a round that takes less may become larger
_CHOICES = 4096                         # the most choices of one half-space per group, over all regions
# A descent starts with steps of this share of the box. The rounds take turns.
_FIRST_STEPS = (0.1, 0.3, 0.03)
_LAST_STEP = 1e-3
# How far inside the unsafe set the sum of the violated rows aims. The set can be thinner than the first value.
_INSIDE = (1e-4, 1e-6)


class _Unsafe:
    """The unsafe sets of all regions, as rows G y <= g. A set is one choice of a half-space per group."""

    def __init__(self, regions: Sequence[AttackRegion], dtype, device):
        rows, self.region = [], []
        for number, (_, _, groups) in enumerate(regions):
            choices = [[]]
            for group in groups:
                choices = [chosen + [h] for chosen in choices for h in group]
                if len(choices) > _CHOICES:
                    raise ValueError("too many choices of one half-space per group")
            for chosen in choices:
                rows.append((np.vstack([h.G for h in chosen]), np.concatenate([np.ravel(h.g) for h in chosen])))
                self.region.append(number)
        most = max(len(g) for _, g in rows)
        # Rows that are missing always hold.
        G, g = np.zeros((len(rows), most, rows[0][0].shape[1])), np.full((len(rows), most), np.inf)
        for i, (matrix, vector) in enumerate(rows):
            G[i, :len(vector)], g[i, :len(vector)] = matrix, vector
        self.G, self.g = torch.as_tensor(G, dtype=dtype, device=device), torch.as_tensor(g, dtype=dtype, device=device)
        self.one_region = len(regions) == 1

    def excess(self, y: torch.Tensor, aim: torch.Tensor) -> torch.Tensor:
        """G y - g for each output and each of its sets, (B, sets, rows), at most 0 inside. These are all sets for a
        single region, and else the set that the start aims at."""
        if self.one_region:
            return (y @ self.G.flatten(0, 1).T).reshape(len(y), *self.g.shape) - self.g
        return (torch.einsum("bro,bo->br", self.G[aim], y) - self.g[aim])[:, None]


def _batched(model, shape, points: torch.Tensor, reference: Callable) -> Optional[Callable]:
    """A function from flat inputs (B, n) to flat outputs (B, m) that agrees with `reference` on the points. A
    converted graph may have the batch size 1 written into it, then the calls are mapped over the batch."""
    def flat(call):
        def run(x):
            out = call(x.reshape(-1, *shape))
            if not isinstance(out, torch.Tensor) or out.shape[:1] != x.shape[:1]:
                raise ValueError("the output has no batch")
            return out.reshape(len(x), -1)
        return run

    want = torch.stack([torch.as_tensor(np.ravel(reference(x.cpu().numpy())), dtype=x.dtype) for x in points])
    size = 1e-3 * (1.0 + want.abs().max())
    for name, call in (("in one batch", model), ("mapped", torch.func.vmap(lambda x: model(x[None])[0])),
                       ("mapped without a batch", torch.func.vmap(model))):
        try:
            run, x = flat(call), points.clone().requires_grad_(True)
            y = run(x)
            torch.autograd.grad(y.sum(), x, allow_unused=True)
            if y.shape == want.shape and bool(((y.detach().cpu() - want).abs() <= size).all()):
                return run
        except Exception as e:  # noqa: BLE001 - this way of calling the graph does not work
            logger.debug("the graph does not run %s: %s", name, e)
    return None


def attack(model, regions: Sequence[AttackRegion], shape, seconds: float, confirm: Callable, *, reference: Callable,
           device="cuda", seed: int = 0) -> Tuple[Optional[Tuple[int, np.ndarray]], int]:
    """Descend from many points of the regions towards their unsafe sets.

    Args:
        model: The network. A copy of it moves to `device`.
        regions: The boxes, with finite bounds, and their unsafe sets.
        shape: The shape of one input without its batch axis.
        seconds: The limit, checked before every step.
        confirm: Called with the number of a region and a flat point of it
            that looks unsafe. Its first result that is not None ends the search.
        reference: The output of the network at one flat point. The batch has
            to agree with it.
        device: Where the batch runs.
        seed: The seed of the starting points.

    Returns:
        (what `confirm` returned, the number of starts), with None when
        nothing was found or the network does not run on a batch.
    """
    end = time.monotonic() + seconds
    dtype, np_type = _model_types(model)
    lo, hi = (torch.as_tensor(np.stack([np.ravel(r[i]).astype(np_type) for r in regions]), device=device)
              for i in (0, 1))
    if not (torch.isfinite(lo).all() and torch.isfinite(hi).all()):
        raise ValueError("the search needs finite bounds")
    unsafe = _Unsafe(regions, dtype, device)
    of_set = torch.as_tensor(unsafe.region, device=device)
    net = copy.deepcopy(model).to(device).eval().requires_grad_(False)
    generator = torch.Generator(device).manual_seed(seed)
    middle = lo[:1] + (hi[:1] - lo[:1]) / 2
    call = _batched(net, tuple(shape), torch.cat([middle, lo[:1], hi[:1]]), reference)
    if call is None:
        logger.info("no search in a batch: the network does not run on one")
        return None, 0
    batch, starts, round_ = _FIRST_BATCH, 0, 0
    while time.monotonic() < end:
        began = time.monotonic()
        try:
            found = _descend(call, unsafe, of_set, lo, hi, batch, starts, round_, generator, end, confirm)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            logger.debug("the batch becomes %d", batch)
            continue
        starts, round_ = starts + batch, round_ + 1
        if found is not None:
            return found, starts
        if time.monotonic() - began < _ROUND:
            batch = min(2 * batch, _LARGEST_BATCH)
    return None, starts


def _descend(call, unsafe, of_set, lo, hi, batch, starts, round_, generator, end, confirm):
    """One descent of a batch. Returns what `confirm` found."""
    on = dict(device=lo.device, dtype=lo.dtype, generator=generator)
    aim = torch.arange(starts, starts + batch, device=lo.device) % len(of_set)
    region = of_set[aim]
    low, high = lo[region], hi[region]
    width = high - low
    where = torch.rand(low.shape, **on)
    corner = torch.arange(batch, device=lo.device) % 2 == 1
    where[corner] = where[corner].round()
    if round_ == 0:
        where[::4] = 0.5
    x = torch.clamp(low + where * width, low, high)
    pull = torch.zeros_like(x)
    # The margin that the next candidate of a region needs. It goes down when the original network refuses one, so
    # that a region with many wrong candidates does not take all the time.
    enough = torch.zeros(len(lo), dtype=x.dtype, device=x.device)
    # Half of the starts go to the nearest set of a single region, the others to their own set.
    nearest = torch.arange(batch, device=lo.device) % 4 < 2
    together = torch.arange(batch, device=lo.device) % 8 < (6 if unsafe.g.shape[1] > 1 else 0)
    first, inside = _FIRST_STEPS[round_ % len(_FIRST_STEPS)], _INSIDE[round_ % len(_INSIDE)]
    for step in range(_STEPS + 1):
        if time.monotonic() > end:
            break
        x.requires_grad_(True)
        excess = unsafe.excess(call(x), aim)
        margins = excess.amax(2)
        best, number = margins.detach().min(1)
        deep = torch.where(best <= enough[region], best, torch.inf)
        for i in torch.argsort(deep)[:3].tolist():
            k = int(region[i])
            if deep[i] == torch.inf or best[i] > enough[k]:
                continue
            answer = confirm(k, x[i].detach().cpu().numpy())
            if answer is not None:
                return answer
            enough[k] = min(1.1 * float(best[i]), -1e-7)
        if step == _STEPS:
            break
        # The way to a set of many rows is their sum. The worst row alone changes from step to step.
        goal = torch.where(together[:, None], (excess + inside).clamp_min(0).sum(2), margins)
        if unsafe.one_region:
            goal = goal.gather(1, torch.where(nearest, number, aim)[:, None])
        grad, = torch.autograd.grad(goal.sum(), x)
        with torch.no_grad():
            grad = torch.nan_to_num(grad)
            pull = 0.75 * pull + grad / grad.abs().sum(1, keepdim=True).clamp_min(torch.finfo(x.dtype).tiny)
            size = first * (_LAST_STEP / first) ** (step / _STEPS)
            x = torch.clamp(x.detach() - size * width * pull.sign(), low, high)
    return None
