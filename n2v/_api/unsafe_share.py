"""unsafe_share: when a proof is out of reach, bounds on the share of the inputs that are unsafe.

1. The input box is split in halves, and every part is bounded with linear
   bounds (`n2v.refine.crown_bounds`). A part whose bound rules out the unsafe
   set is proved. The search stops at a time limit and leaves some parts open.
2. Inputs are drawn from the open parts only, k of n are unsafe.
3. The Clopper-Pearson bounds on k of n, times the size of the open parts,
   bound the share of the whole box.

**The population.** An input is drawn as `x = min(lb + (ub - lb) * u, ub)`,
computed in float64, where every entry of `u` is a whole multiple of 2^-53 in
[0, 1), each with the same probability. The formula never decreases in `u`, in
floating point too. So the inputs of a part lie between the images of its two
corners, and a proof for that box covers them without any rounding argument.
Halving an interval of `u` halves its probability exactly.

**Safe and unsafe** are meant for the real-valued function of the network, as
in every proof of n2v. A sampled run bounds its own rounding error. A draw for
which that error could change the answer counts as unsafe for the upper end of
the range, and as safe for the lower end.
"""

import itertools
import math
import time
from collections import deque
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
from typing import List, NamedTuple, Optional

import numpy as np
import torch
import torch.nn as nn

from n2v._api.verify import _handle, _input_shape
from n2v.nn.neural_network import NeuralNetwork
from n2v.errors import UnsupportedError
from n2v.probabilistic.clopper_pearson import clopper_pearson_lower, clopper_pearson_upper
from n2v.probabilistic.joined import _percent
from n2v.refine.chain import linear_relu_chain
from n2v.refine.crown_bounds import CrownBatch, prepare_layers
from n2v.refine.input_split import _split_dimension
from n2v.refine.reach_relaxed import extract_layers
from n2v.specs.types import Spec, in_unsafe_region
from n2v.utils.model_preprocessing import model_number_type, refuse_training_mode
from n2v.utils.ns_certificate import _SAFETY, _gamma

_BITS = 53              # u has this many binary digits
_MAX_DEPTH = 62         # halvings of one part in total, so that the sizes add up exactly in int64
_MAX_CHOICES = 256      # choices of one HalfSpace per group that share one search
_REPLAYS = 100          # unsafe draws that are tried as a counterexample


@dataclass(frozen=True, eq=False)
class UnsafeShare:
    """A range for the share of the inputs of a box that are unsafe.

    Attributes:
        lower: The lower end of the range.
        upper: The upper end. 0 only if the whole box is proved.
        beta: The probability that the range misses the share is at most this.
        proved: Whether every input is proved to be safe. This holds with certainty.
        open_share: The size of the parts without a proof, relative to the box.
            The share is never above it, with certainty.
        parts: The number of parts that were bounded.
        open_parts: The number of parts without a proof.
        draws: The number of inputs drawn from the open parts.
        unsafe_draws: Draws that are unsafe for sure.
        undecided_draws: Draws within the rounding error of their own run.
        counterexample: An unsafe input that the network confirms in its own
            number type, or None.
    """
    lower: float
    upper: float
    beta: float
    proved: bool
    open_share: float
    parts: int
    open_parts: int
    draws: int
    unsafe_draws: int
    undecided_draws: int
    counterexample: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def confidence(self) -> float:
        return 1.0 - self.beta

    def __str__(self) -> str:
        """The answer in one sentence, both ends rounded outward."""
        if self.proved:
            return f"No input is unsafe: proved for the whole box ({self.parts} parts)"
        found = (f"{self.unsafe_draws} of {self.draws} draws are unsafe" if self.unsafe_draws
                 else f"no unsafe input found in {self.draws} draws, but no proof")
        return (f"With confidence 1 - {float(self.beta)}, between {_percent(self.lower, ROUND_FLOOR)} and "
                f"{_percent(self.upper, ROUND_CEILING)} of the inputs are unsafe. Proved to be safe: all but "
                f"{_percent(self.open_share, ROUND_CEILING)} ({found})")


class _Question(NamedTuple):
    """An output is unsafe when all rows `G y <= g` of one region hold; `region` numbers the region of each row."""
    prepared: list
    G: np.ndarray
    g: np.ndarray
    region: np.ndarray
    lb: np.ndarray
    ub: np.ndarray


@dataclass
class _Parts:
    """The open parts: entry j of `u` lies in [index, index + 1) / 2^depth."""
    index: np.ndarray
    depth: np.ndarray
    proved_share: Fraction
    bounded: int

    def weights(self) -> np.ndarray:
        """The size of every part in units of 2^-62."""
        return np.left_shift(np.int64(1), _MAX_DEPTH - self.depth.sum(axis=1).astype(np.int64))

    def open_share(self) -> Fraction:
        return Fraction(int(self.weights().sum()), 2**_MAX_DEPTH) if len(self.index) else Fraction(0)


def unsafe_share(model, spec, *, seconds: float = 10.0, draws: int = 100_000, beta: float = 1e-3,
                 seed: int = 0, max_parts: Optional[int] = None, device: str = 'cpu') -> UnsafeShare:
    """
    Bound the share of the inputs of a box that are unsafe.

    One part of the box is proved, and the rest is sampled. The result says
    more than 'UNKNOWN' when a proof is out of reach: the range is narrower
    than the one from sampling the whole box, by about the size of the open
    parts. That pays off for few inputs (about 10). With many inputs nearly
    everything stays open, and the result is that of plain sampling.

    A small share is no protection against somebody who searches for an unsafe
    input. For that only `proved` counts.

    Args:
        model: An nn.Module, a NeuralNetwork or the path of an ONNX file. The
            network must be a chain of Linear and ReLU layers.
        spec: A Spec with one input box. The share is that of inputs drawn
            uniformly from this box (see the module docstring).
        seconds: The time for the search for a proof. The draws come on top.
        draws: The number of inputs to draw. Fix it before you see a result.
        beta: The probability that the range misses the share is at most this.
        seed: The seed of the draws.
        max_parts: Stop the search after this many parts too. With a generous
            time limit this makes the result repeatable.
        device: The torch device of the bounds and of the sampled runs.

    Raises:
        UnsupportedError: The network has another layer, or the property has
            several input boxes, too many unsafe sets or a nonlinear part.
        ValueError: A setting is out of range, or the sizes don't fit.

    Example:
        >>> print(n2v.unsafe_share(net, Spec.from_box(lb, ub, unsafe), seconds=10))
    """
    if draws < 1:
        raise ValueError(f"draws must be at least 1, got {draws}")
    if not 0.0 < beta < 1.0:
        raise ValueError(f"beta must be in (0, 1), got {beta}")
    if not seconds >= 0:
        raise ValueError(f"seconds must not be negative, got {seconds}")
    if max_parts is not None and max_parts < 1:
        raise ValueError(f"max_parts must be at least 1, got {max_parts}")
    net = _handle(model)
    q = _question(net, spec, device)
    parts = _split(q, seconds, max_parts, device=device)
    share = parts.open_share()
    if not share:
        return UnsafeShare(0.0, 0.0, beta, True, 0.0, parts.bounded, 0, 0, 0, 0)
    rng, surely, perhaps, found = np.random.default_rng(seed), 0, 0, None
    chunk = max(1, min(draws, 50_000_000 // max(sum(e[0].shape[0] for e in q.prepared if e is not None), q.lb.size)))
    for start in range(0, draws, chunk):
        x = _points(q, _draw(parts, min(chunk, draws - start), rng))
        unsafe, undecided = _decide(q, x, device)
        surely, perhaps = surely + int(unsafe.sum()), perhaps + int(undecided.sum())
        if found is None:
            found = _replay(net, spec, x[np.flatnonzero(unsafe)[:_REPLAYS]])
    low = Fraction(clopper_pearson_lower(surely, draws, beta / 2)) * share
    high = Fraction(clopper_pearson_upper(surely + perhaps, draws, beta / 2)) * share
    return UnsafeShare(_down(low), _up(high), beta, False, _up(share), parts.bounded, len(parts.index), draws,
                       surely, perhaps, found)


def _down(share: Fraction) -> float:
    """The share as a float that is not above it."""
    value = float(share)
    return value if Fraction(value) <= share else math.nextafter(value, -1.0)


def _up(share: Fraction) -> float:
    """The share as a float that is not below it."""
    value = float(share)
    return value if Fraction(value) >= share else math.nextafter(value, 2.0)


def _question(model, spec, device: str = 'cpu') -> _Question:
    if not isinstance(spec, Spec):
        raise TypeError(f"spec must be a Spec, got {type(spec).__name__}")
    if len(spec.regions) != 1 or spec.assertions is not None:
        raise UnsupportedError("unsafe_share takes a linear property with one input box. Call it once per box")
    region = spec.regions[0]
    choices = math.prod(len(group) for group in region.unsafe)
    if choices > _MAX_CHOICES:
        raise UnsupportedError(f"The unsafe set has {choices} combinations of HalfSpaces, and unsafe_share "
                               f"takes at most {_MAX_CHOICES}")
    chain = _chain(_handle(model), region.lb.size)
    prepared = prepare_layers(extract_layers(chain), device=device)
    n_out = next(entry[0].shape[0] for entry in reversed(prepared) if entry is not None)
    G, g, of = [], [], []
    for number, chosen in enumerate(itertools.product(*region.unsafe)):
        for h in chosen:
            G.append(np.asarray(h.G, dtype=np.float64)), g.append(np.asarray(h.g, dtype=np.float64).reshape(-1))
            of += [number] * len(g[-1])
    G = np.vstack(G)
    if G.shape[1] != n_out:
        raise ValueError(f"The unsafe set is over {G.shape[1]} outputs, and the network has {n_out} outputs")
    if not np.all(np.isfinite(region.ub - region.lb)):
        raise ValueError("The input box is too wide for float64")
    return _Question(prepared, G, np.concatenate(g), np.array(of), region.lb, region.ub)


def _chain(net: NeuralNetwork, n_in: int) -> nn.Sequential:
    """The network as Linear and ReLU layers in float64, with the weights of the file."""
    refuse_training_mode(net.model)
    shape = _input_shape(net, n_in)
    try:
        graph = net.graph
        with torch.no_grad():
            net.model(torch.zeros((1, *shape), dtype=model_number_type(net.model)))
    except TypeError as error:
        raise UnsupportedError(f"unsafe_share needs a chain of Linear and ReLU layers, and the network can't be "
                               f"traced: {error}") from error
    except RuntimeError as error:
        raise ValueError(f"The network doesn't take the {n_in} inputs of the box: {error}") from error
    chain = linear_relu_chain(graph, (1, *shape))
    if chain is None:
        raise UnsupportedError("unsafe_share needs a network that is a chain of Linear and ReLU layers")
    return chain


def _box(q: _Question, index: np.ndarray, depth: np.ndarray):
    """The images of the two corners of every part."""
    unit = np.ldexp(1.0, -depth)
    return _image(q, index * unit), _image(q, (index + 1) * unit)


def _image(q: _Question, u: np.ndarray) -> np.ndarray:
    return np.minimum(q.lb + (q.ub - q.lb) * u, q.ub)


def _points(q: _Question, grid: np.ndarray) -> np.ndarray:
    return _image(q, grid * 2.0**-_BITS)


def _split(q: _Question, seconds: float, max_parts: Optional[int] = None, max_open: int = 4_000_000, wave: int = 1024,
           device: str = 'cpu') -> _Parts:
    """Prove parts of the box, the largest open ones first, until the time is up."""
    n, regions = q.lb.size, int(q.region.max()) + 1
    widths = [entry[0].shape[0] for entry in q.prepared if entry is not None]
    wave = max(1, min(wave, 2**26 // (max(*widths, len(q.g)) * max(*widths, n))))
    todo = deque([(np.zeros((1, n), dtype=np.int64), np.zeros((1, n), dtype=np.int64))])
    stuck: List[tuple] = []
    waiting, bounded, proved, end = 1, 0, Fraction(0), time.monotonic() + seconds
    while todo and waiting <= max_open and (bounded == 0 or time.monotonic() < end):
        take = wave if max_parts is None else min(wave, max_parts - bounded)
        if take <= 0:
            break
        index, depth = todo.popleft()
        while len(index) < take and todo:
            more = todo.popleft()
            index, depth = np.concatenate([index, more[0]]), np.concatenate([depth, more[1]])
        if len(index) > take:
            todo.appendleft((index[take:], depth[take:]))
            index, depth = index[:take], depth[:take]
        waiting, bounded = waiting - len(index), bounded + len(index)
        low, high = _box(q, index, depth)
        margin, _, smear = CrownBatch(q.prepared, low, high, device=device).margin_report(q.G, q.g)
        above = margin > 0.0
        refuted = np.stack([above[:, q.region == r].any(axis=1) for r in range(regions)], axis=1).all(axis=1)
        total = depth.sum(axis=1)
        for size, count in zip(*np.unique(total[refuted], return_counts=True)):
            proved += Fraction(int(count), 2**int(size))
        index, depth, total, smear, width = (a[~refuted] for a in (index, depth, total, smear, high - low))
        eligible = (depth < _BITS) & (width > 0.0) & (total < _MAX_DEPTH)[:, None]
        can = eligible.any(axis=1)
        stuck.append((index[~can], depth[~can]))
        index, depth = index[can], depth[can]
        if len(index):
            rows = np.arange(len(index))
            effect, size = np.where(np.isfinite(smear), smear, 0.0)[can], np.where(width > 0, width, 1.0)[can]
            d = _split_dimension(effect, size, eligible[can])
            depth[rows, d] += 1
            index[rows, d] *= 2
            upper = index.copy()
            upper[rows, d] += 1
            todo.append((np.concatenate([index, upper]), np.concatenate([depth, depth])))
            waiting += 2 * len(index)
    rest = stuck + list(todo)
    return _Parts(np.concatenate([r[0] for r in rest]), np.concatenate([r[1] for r in rest]), proved, bounded)


def _draw(parts: _Parts, n: int, rng: np.random.Generator) -> np.ndarray:
    """n draws of 2^53 u, uniform over the open parts. Only whole numbers are used, so no probability is rounded."""
    ends = np.cumsum(parts.weights())
    chosen = np.searchsorted(ends, rng.integers(0, ends[-1], n), side='right')
    index, depth = parts.index[chosen], parts.depth[chosen]
    return np.left_shift(index, _BITS - depth) + np.right_shift(rng.integers(0, 2**_BITS, index.shape), depth)


def _outputs(q: _Question, x: torch.Tensor):
    """The outputs of a float64 run, and a bound on their distance to the exact ones."""
    error = torch.zeros_like(x)
    for entry in q.prepared:
        if entry is None:
            x = x.clamp_min(0.0)                # does not increase a distance
            continue
        W, b = entry
        x, error = _affine(W, b, x, error)
    return x, error


def _affine(W, b, x, error):
    """W x + b with its error: the one of x carried on, and the rounding of this step (Higham, gamma_n)."""
    c = _SAFETY * _gamma(W.shape[1] + 2)
    size = W.abs()
    carried = (error @ size.T) * (1.0 + c)
    return x @ W.T + b, carried + c * (x.abs() @ size.T + b.abs()) + 1e-300     # the last term covers underflow


def _decide(q: _Question, x: np.ndarray, device: str):
    """For every input: is it unsafe for sure, and can rounding change the answer?"""
    G, g = (torch.as_tensor(a, dtype=torch.float64, device=device) for a in (q.G, q.g))
    with torch.no_grad():
        value, error = _affine(G, -g, *_outputs(q, torch.as_tensor(x, dtype=torch.float64, device=device)))
        inside, outside = (value + error <= 0.0).cpu().numpy(), (value - error > 0.0).cpu().numpy()
    names = range(int(q.region.max()) + 1)
    unsafe = np.stack([inside[:, q.region == r].all(axis=1) for r in names], axis=1).any(axis=1)
    safe = np.stack([outside[:, q.region == r].any(axis=1) for r in names], axis=1).all(axis=1)
    return unsafe, ~unsafe & ~safe


def _replay(net: NeuralNetwork, spec: Spec, candidates: np.ndarray) -> Optional[np.ndarray]:
    """The first candidate that the given network finds unsafe in its own number type."""
    region, kind = spec.regions[0], model_number_type(net.model)
    shape = (1, *_input_shape(net, region.lb.size))
    for x in candidates:
        t = torch.as_tensor(x, dtype=kind)
        point = t.double().numpy()
        if np.any(point < region.lb) or np.any(point > region.ub):
            continue
        with torch.no_grad():
            y = net.model(t.reshape(shape))
        if in_unsafe_region(y.double().cpu().numpy().reshape(-1), [list(group) for group in region.unsafe]):
            return point
    return None
