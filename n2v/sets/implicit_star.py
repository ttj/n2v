"""
A star that stores how it was computed instead of its generators.

Under smooth_method 'band' every layer of a network is an affine map of the
entries before it plus an error of its own (n2v.reachability.layers._band), so
for every point of the input set the exact values of the network satisfy

    x_k = sum_j W_kj x_j + b_k + r_k e_k,     e_k in [-1, 1] entry by entry,     (1)

for each step k, with j over the steps that k reads. A Star multiplies this
out: it has a generator for every e of every step, and its matrix grows with
the number of entries times the number of all errors. An ImplicitStar keeps (1)
as it is. Its set is that of the Star without the rows that cut an entry to its
interval.

Bounds
    A linear function g x_k of a step is bounded by going back through the
    steps. With (1), g x_k = sum_j (g W_kj) x_j + g b_k + (g r_k) e_k, and the
    last term is at most |g| r_k in size. The steps are visited from the last
    to the first, the coefficients of a step that is read several times are
    added, and the inputs are steps without a map, in a box c -+ h. Per
    function this stores one number per entry of the steps that are still to
    be visited. In real arithmetic the result is the interval estimate of the
    Star, since g_k r_k is the generator of e_k.

Rounding
    The pass computes with float64 numbers. Say it holds the coefficients g of
    step k, and g' is the computed value of g W. Then g W = g' + d with |d| <=
    gamma (|g| |W|) (_structured_maps), and

        (g W) x_j = g' x_j + d x_j,     |d x_j| <= |g| (gamma |W| m_j),

    where m_j bounds the size of the exact x_j over the input set. So the
    rounding of a map costs no more than an error gamma |W| m_j of step k would,
    and this vector, computed once when the step is made, is added to r_k. g' is
    then taken as given. The same holds for the product g b_k and for the sum of
    the coefficients of a step (|d| <= u |sum|). What is left are sums of numbers
    of one sign, which are raised by their own rounding error.
    The bound uses the ranges of the values that occur. It is a small multiple
    of u times their size at each step, and the coefficients g, which cancel
    like the coefficients of the network do, carry it to the output. A pass on
    absolute values alone would multiply the matrices |W| of all layers instead,
    which grows with the depth like a product of norms.
"""

import itertools
from typing import List, Optional, Sequence, Tuple

import numpy as np

from n2v.sets._structured_maps import DiagonalMap, GroupedMap, SelectMap, identity
from n2v.sets.base import affine_operands, float64_copy, refuse_unordered_bounds
from n2v.utils.ns_certificate import _U, _add_dir, _gamma, _mul_dir, outward_center_radius

# Added where a sum of products is raised to a bound: more than all products
# that underflow can lose together, and large enough to keep the numbers that
# are computed with it out of the slow subnormal range.
_FLOOR = 2.0 ** -900
# The memory of the coefficients of one step in one backward pass, in bytes.
_BATCH_BYTES = 1 << 27
# Whether the bounds of a step are cut to the interval that its rule proved.
# The interval estimate of a Star is not, so tests that compare turn it off.
_CUT_TO_INTERVAL = True

_numbers = itertools.count()


def _raised(computed: np.ndarray, terms: int) -> np.ndarray:
    """An upper bound of an exact sum of numbers >= 0, from the sum computed in
    any order with at most `terms` roundings on the way to it. With terms 0 it
    is the sum."""
    if terms == 0:
        return computed
    return np.nextafter(computed * (1.0 + 2.0 * _gamma(terms + 3)) + _FLOOR, np.inf)


class _Step:
    """One step of a computation, equation (1) of the module docstring.

    Attributes:
        dim: The number of entries.
        terms: The steps it reads, each with its map W_kj.
        kept: Where False, the maps do not count for the entry: it is
            constant + error e alone. None where all count.
        constant: b_k.
        error: r_k as the rule gave it.
        width: At least r_k plus the rounding that going back through this
            step costs.
        size: At least the size of the exact value of every entry.
        low, high: Proved bounds of the exact values; infinite where the rule
            gave none.
        estimate: The bounds from the pass, once they were asked for.
        floor: What underflow in the maps can cost at most.
        widest: The largest number of entries of this step and all before it.
    """

    def __init__(self, terms: Sequence[Tuple['_Step', object]], constant: np.ndarray,
                 error: Optional[np.ndarray] = None, kept: Optional[np.ndarray] = None,
                 low: Optional[np.ndarray] = None, high: Optional[np.ndarray] = None):
        self.number = next(_numbers)
        self.constant = np.asarray(constant, dtype=np.float64).reshape(-1)
        m = self.dim = self.constant.size
        self.terms = [] if kept is not None and not kept.any() else list(terms)
        self.kept = None if kept is None or kept.all() else kept
        self.error = np.zeros(m) if error is None else np.asarray(error, dtype=np.float64).reshape(-1)
        self.low = np.full(m, -np.inf) if low is None else np.asarray(low, dtype=np.float64).reshape(-1)
        self.high = np.full(m, np.inf) if high is None else np.asarray(high, dtype=np.float64).reshape(-1)
        self.estimate = None
        self.widest = max([m] + [source.widest for source, _ in self.terms])
        size = _add_dir(np.abs(self.constant), self.error, 1.0)
        # g b_k is a sum of m products.
        lost = np.where(self.constant != 0.0, _raised(_gamma(m) * np.abs(self.constant), 1), 0.0)
        self.floor = _FLOOR
        for source, W in self.terms:
            if W.shape != (m, source.dim):
                raise ValueError(f"a map of the shape {W.shape} from {source.dim} to {m} entries")
            part = _raised(W.absolute(source.size), W.forward_terms)
            if self.kept is not None:
                part = np.where(self.kept, part, 0.0)
            size = _add_dir(size, part, 1.0)
            if W.back_terms:
                lost = _add_dir(lost, _raised(_gamma(W.back_terms) * part, 1), 1.0)
                self.floor += 2.0 * _FLOOR * float(np.sum(source.size))
        self.width = _add_dir(self.error, lost, 1.0)
        self.size = np.minimum(size, np.maximum(np.abs(self.low), np.abs(self.high)))
        if not (np.all(np.isfinite(self.size)) and np.all(np.isfinite(self.width))):
            raise ValueError("a step of an implicit star has an entry without a finite bound")


def _bounds_back(step: _Step, G: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds of G x over the exact values x of a step (module docstring).
    G is one float64 row per function. A bound that cannot be computed is
    infinite."""
    rows = G.shape[0]
    center, spread, lost = np.zeros(rows), np.zeros(rows), np.zeros(rows)
    floor, visited, longest = _FLOOR, 0, 0
    waiting = {step.number: (step, G)}
    with np.errstate(over='ignore', invalid='ignore'):
        while waiting:
            step, g = waiting.pop(max(waiting))
            visited, longest = visited + 1, max(longest, step.dim)
            center = center + g @ step.constant
            lost += _U * np.abs(center)
            spread += np.abs(g) @ step.width
            floor += step.floor
            if step.kept is not None:
                g = np.where(step.kept, g, 0.0)
            for source, W in step.terms:
                back = W.back(g)
                if source.number in waiting:
                    back = back + waiting[source.number][1]
                    lost += _U * (np.abs(back) @ source.size)
                waiting[source.number] = (source, back)
        # Each entry of spread is a sum of at most `longest` products per
        # step, added up over the steps; lost has two such sums per step.
        total = _raised(spread + lost, longest + 4 * visited + 8) + floor
        total = np.nextafter(total, np.inf)
        low, high = _add_dir(center, -total, -1.0), _add_dir(center, total, 1.0)
    unknown = ~(np.isfinite(low) & np.isfinite(high))
    return np.where(unknown, -np.inf, low), np.where(unknown, np.inf, high)


class ImplicitStar:
    """A set of exact values of a network over a box of inputs, stored as the
    steps that compute it (module docstring).

    A bound is computed by a pass from the entries back to the input, which
    costs about as much as `dim` runs of the network, and is then kept.
    """

    def __init__(self, step: _Step):
        self._step = step

    @classmethod
    def from_box(cls, lb, ub) -> 'ImplicitStar':
        """The box [lb, ub].

        Raises:
            ValueError: The ends have different lengths, are not finite, or do
                not state a box.
        """
        lb = float64_copy('lb', lb, finite=True).reshape(-1)
        ub = float64_copy('ub', ub, finite=True).reshape(-1)
        if lb.size != ub.size:
            raise ValueError(f"lb has {lb.size} entries and ub has {ub.size}")
        refuse_unordered_bounds(lb, ub)
        center, half = outward_center_radius(lb, ub)
        return cls(_Step([], center, error=half, low=lb, high=ub))

    @classmethod
    def free(cls, low: np.ndarray, high: np.ndarray) -> 'ImplicitStar':
        """The box [low, high] of values that nothing ties to the input."""
        middle, half = outward_center_radius(low, high)
        return cls(_Step([], middle, half, None, low, high))

    @classmethod
    def combined(cls, parts: Sequence[Tuple['ImplicitStar', object]], constant: np.ndarray,
                 error: Optional[np.ndarray] = None) -> 'ImplicitStar':
        """All sum_j W_j x_j + constant + e with |e| <= error, over the common
        input: parts holds each x_j with its structured map W_j."""
        return cls(_Step([(s._step, W) for s, W in parts], constant, error))

    @property
    def dim(self) -> int:
        return self._step.dim

    def __repr__(self) -> str:
        return f"ImplicitStar(dim={self.dim})"

    def mapped(self, W, constant: Optional[np.ndarray] = None) -> 'ImplicitStar':
        """The image under x -> W x + constant for a structured map W."""
        return self.combined([(self, W)], np.zeros(W.shape[0]) if constant is None else constant)

    def affine_map(self, W: np.ndarray, b: Optional[np.ndarray] = None) -> 'ImplicitStar':
        """The image under x -> W x + b for a matrix W."""
        W, b = affine_operands(W, b, self.dim, finite=True)
        return self.mapped(GroupedMap(W[None]), b)

    def selected(self, rows: np.ndarray) -> 'ImplicitStar':
        """The entries x[rows]. An entry may be named several times."""
        rows = np.asarray(rows, dtype=np.intp).reshape(-1)
        if np.array_equal(rows, np.arange(self.dim)):
            return self
        return self.mapped(SelectMap(rows, self.dim))

    def scaled(self, factor: np.ndarray, offset: np.ndarray, factor_error: np.ndarray,
               offset_error: np.ndarray) -> 'ImplicitStar':
        """The image under x -> s x + t, entry by entry, for every s within
        factor_error of factor and every t within offset_error of offset."""
        error = _add_dir(_mul_dir(factor_error, self._step.size, 1.0), offset_error, 1.0)
        return self.combined([(self, DiagonalMap(factor))], offset, error if error.any() else None)

    def plus(self, other: 'ImplicitStar', sign: float = 1.0) -> 'ImplicitStar':
        """The sums x + sign y of the entries of both sets for one input."""
        if other.dim != self.dim:
            raise ValueError(f"the sum of sets of {self.dim} and {other.dim} entries")
        return self.combined([(self, identity(self.dim)), (other, DiagonalMap(np.full(self.dim, sign)))],
                             np.zeros(self.dim))

    @classmethod
    def stacked(cls, pieces: Sequence['ImplicitStar']) -> 'ImplicitStar':
        """The entries of every set, one set after the other."""
        ends = np.cumsum([0] + [s.dim for s in pieces])
        return cls.combined([(s, SelectMap(np.arange(s.dim), s.dim, start + np.arange(s.dim), ends[-1]))
                             for s, start in zip(pieces, ends)], np.zeros(ends[-1]))

    def within_band(self, error: np.ndarray, low: np.ndarray, high: np.ndarray) -> 'ImplicitStar':
        """All y with low <= y <= high and |y - x| <= error for a point x of
        this set, entry by entry. An entry whose error is not below half of its
        interval is a variable over the interval."""
        s = self._step
        middle, half = outward_center_radius(low, high)
        error = np.asarray(error, dtype=np.float64).reshape(-1)
        tied = np.isfinite(error) & (error < half)
        error = np.where(tied, error, half)
        if s.kept is None and not s.error.any() and s.terms:      # an affine map: no step of its own
            terms, constant = s.terms, s.constant
        else:
            terms, constant = [(s, identity(s.dim))], np.zeros(s.dim)
        return ImplicitStar(_Step(terms, np.where(tied, constant, middle), error, tied, low, high))

    def ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """Bounds of every entry, two arrays of `dim` numbers."""
        s = self._step
        if s.estimate is None:
            batch = max(1, _BATCH_BYTES // (8 * s.widest))
            low, high = np.empty(s.dim), np.empty(s.dim)
            for start in range(0, s.dim, batch):
                at = np.arange(start, min(start + batch, s.dim))
                G = np.zeros((at.size, s.dim))
                G[np.arange(at.size), at] = 1.0
                low[at], high[at] = _bounds_back(s, G)
            s.estimate = low, high
            s.size = np.minimum(s.size, np.maximum(np.abs(low), np.abs(high)))
        low, high = s.estimate
        return (np.maximum(low, s.low), np.minimum(high, s.high)) if _CUT_TO_INTERVAL else (low, high)

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Bounds of every entry, as two columns."""
        low, high = self.ranges()
        return low.reshape(-1, 1), high.reshape(-1, 1)

    def function_bounds(self, C: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Bounds of the linear functions C x, one per row of C."""
        C, _ = affine_operands(C, None, self.dim, finite=True)
        found: List[Tuple[np.ndarray, np.ndarray]] = []
        batch = max(1, _BATCH_BYTES // (8 * self._step.widest))
        for start in range(0, C.shape[0], batch):
            found.append(_bounds_back(self._step, C[start:start + batch]))
        return np.concatenate([f[0] for f in found]), np.concatenate([f[1] for f in found])


__all__ = ['ImplicitStar', 'DiagonalMap', 'GroupedMap', 'SelectMap', 'identity']
