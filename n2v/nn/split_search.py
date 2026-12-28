"""Search over parts of a box in which chosen ReLUs have a fixed sign."""
from __future__ import annotations

import time

import torch

_SIGNS = (1, -1)


def improve(value, s, a, b, steps, stop=1e-3, common=()):
    """Adam ascent on the slopes ``a`` in [0, 1] and the multipliers ``b`` >= 0 of each part, and on ``common``
    numbers of all parts. ``value(s, a, b)`` gives the margins. Returns the best a, b and margin of each part."""
    on, steps = (s != 0).to(a.dtype), steps if a.shape[1] else 0
    a, b = (z.clone().requires_grad_(True) for z in (a, b))
    best = [a.detach().clone(), b.detach().clone(), a.new_full((len(s),), -float("inf")).detach()]
    groups = [dict(params=[a], lr=0.1), dict(params=[b], lr=0.02), dict(params=common, lr=0.03)]
    opt = torch.optim.Adam(groups[:3 if common else 2])
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(step < steps):
            v = value(s, a, b * on)
        with torch.no_grad():
            up = v > best[2]
            best = [torch.where(up.reshape(-1, *[1] * (z.dim() - 1)), z, old) for z, old in zip((a, b * on, v), best)]
        if step == steps or bool((best[2] > stop).all()):
            return best
        (-v.clamp_max(10 * stop).sum()).backward()
        opt.step()
        with torch.no_grad():
            a.clamp_(0, 1), b.clamp_(min=0)


def split_search(problem, a, end, wave=256, steps=8, tries=64, log=lambda *_: None):
    """Close every row of ``problem`` by parts with ReLUs h >= 0 and h <= 0. True only when no part stays open.

    ``problem.value(rows, s, a, b)`` gives the 32-bit margins of parts: the row of each, the signs [S, U] of its
    splits, slopes and multipliers. ``problem.sure`` does the same with 64-bit bounds, and only it closes a part.
    ``problem.gains(rows, s, a, b)`` gives the margins and how much each ReLU may bring, 0 for a decided one.
    ``a`` [R, U] holds the first slopes of each row. ``problem.closed`` counts, and keeps on request, the parts.
    """
    dev, real, never = a.device, a.dtype, -float("inf")
    signs = torch.tensor(_SIGNS, device=dev, dtype=torch.int8)
    open_ = (torch.arange(len(a), device=dev), torch.zeros_like(a, dtype=torch.int8), a, torch.zeros_like(a),
             torch.full((len(a),), never, device=dev, dtype=real))

    def close(r, s, a, b, v):
        """What the 64-bit bounds prove among the parts with a positive margin."""
        done = v > 0
        for z in done.nonzero().flatten().split(problem.sure_rows):
            done[z] = problem.sure(r[z], s[z], a[z], b[z]) > 0          # a NaN is no proof
        problem.keep(r[done], s[done])
        return done

    while len(open_[0]):
        if time.monotonic() > end:
            return False
        order = open_[4].argsort(descending=True)
        (r, s, a, b, v), rest = ([z[o] for z in open_] for o in (order[:wave], order[wave:]))
        n = len(r)
        with torch.no_grad():
            now, gain = problem.gains(r, s, a, b)
            k = min(tries, max(1, int((gain > 0).sum(1).max())))
            gain, top = gain.topk(k, 1)
            stuck = gain[:, 0] <= 0                                      # no split can improve these parts
        if bool(stuck.any()):
            r1, s1, a1, b1 = (z[stuck] for z in (r, s, a, b))
            a1, b1, v1 = improve(lambda *z: problem.value(r1, *z), s1, a1, b1, 100)
            with torch.no_grad():
                if not bool(close(r1, s1, a1, b1, v1).all()):
                    return False
            open_ = tuple(torch.cat([old, z[~stuck]]) for old, z in zip(rest, (r, s, a, b, v)))
            continue
        with torch.no_grad():
            trial = s[:, None, None].repeat(1, k, 2, 1)
            trial.scatter_(3, top[..., None, None].expand(-1, -1, 2, -1), signs[:, None].expand(n, k, -1, 1))
            trial, parent = trial.reshape(2 * n * k, -1), torch.arange(n, device=dev).repeat_interleave(2 * k)
            pieces = torch.arange(len(trial), device=dev).split(problem.fast_rows)
            found = torch.cat([problem.value(r[parent[z]], trial[z], a[parent[z]], b[parent[z]]) for z in pieces])
            found = found.reshape(n, k, 2)
            score = found.amin(2) + 0.1 * torch.minimum(found.amax(2), now.abs()[:, None])
            pick = 2 * (torch.arange(n, device=dev) * k + torch.where(gain > 0, score, never).argmax(1))
            pick = torch.cat([pick, pick + 1])                           # both signs, which cover the part
        r, s, a, b = r[parent[pick]], trial[pick], a[parent[pick]], b[parent[pick]]
        a, b, v = improve(lambda *z: problem.value(r, *z), s, a, b, steps)
        with torch.no_grad():
            done = close(r, s, a, b, v)
        open_ = tuple(torch.cat([old, new[~done]]) for old, new in zip(rest, (r, s, a, b, v)))
        log("parts", problem.parts, "open", len(open_[0]), "best", float(open_[4].max()) if len(open_[0]) else None)
    return True
