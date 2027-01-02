"""One-sided binomial confidence limits for independent draws."""

import math
from decimal import MAX_EMAX, MIN_EMIN, Decimal, Inexact, ROUND_CEILING, ROUND_FLOOR, getcontext, localcontext
from fractions import Fraction
from numbers import Integral


def float_up(exact):
    """Convert a Decimal or Fraction to binary64 without rounding down."""
    value = float(exact)
    return math.nextafter(value, math.inf) if value < exact else value


def power(base, n):
    """``base ** n`` for ``0 <= base`` and an integer ``n >= 1``, on the context's side of the exact value.

    Decimal computes a power with a few guard digits and rounds twice, so
    about one in a thousand 6-digit results lies on the wrong side by less
    than one unit in the last place.
    """
    ctx = getcontext()
    ctx.flags[Inexact] = False
    value = base ** n
    if not ctx.flags[Inexact]:
        return value
    return value.next_plus() if ctx.rounding == ROUND_CEILING else value.next_minus()


def _cdf(k, n, x, q):
    """Binomial CDF at k, with x and its complement q rounded the same way."""
    # Horner's rule for sum(i=0..k) choose(n,i) x^i q^(n-i). All terms are positive.
    term = total = Decimal(1)
    for i in range(1, k + 1):
        term = term * (n - i + 1) * x / i
        total = total * q + term
    return total * power(q, n - k)


def check_rank(m, ell):
    """A calibration uses a one-based rank in a nonempty sample."""
    if not isinstance(m, Integral) or isinstance(m, bool) or m < 1:
        raise ValueError(f"m must be a positive integer, got {m!r}")
    if not isinstance(ell, Integral) or isinstance(ell, bool) or not 1 <= ell <= m:
        raise ValueError(f"ell must be an integer in [1, m], got ell={ell!r}, m={m}")


def calibration_confidence(m, ell, epsilon):
    """Lower bound on Pr[Bin(m, coverage) < ell] for the requested and displayed coverage."""
    check_rank(m, ell)
    if not 0 <= epsilon <= 1:
        raise ValueError(f"epsilon must be in [0, 1], got {epsilon!r}")
    m, ell, epsilon = int(m), int(ell), float(epsilon)
    # Keep the subtraction exact even at the ends of the binary64 range.
    with localcontext(prec=1100, Emin=MIN_EMIN, Emax=MAX_EMAX) as ctx:
        coverage = max(1 - Decimal.from_float(epsilon), Decimal.from_float(1 - epsilon))
        missed = 1 - coverage
        ctx.prec = 45
        if ell <= m - ell + 1:
            ctx.rounding = ROUND_FLOOR
            confidence = _cdf(ell - 1, m, coverage, missed)
        else:
            # Retain small confidences when subtracting a probability near one.
            ctx.prec = 360
            ctx.rounding = ROUND_CEILING
            failure = _cdf(m - ell, m, missed, coverage)
            ctx.rounding = ROUND_FLOOR
            confidence = max(Decimal(0), 1 - failure)
        return -float_up(-confidence)


def confidence_of(beta):
    """The confidence 1 - beta, rounded down. It stays below 1 for every beta above 0."""
    return -float_up(Fraction(float(beta)) - 1)


def binomial_limit(k, n, beta, *, lower=False):
    """Return a Clopper-Pearson endpoint after checking the binomial tail."""
    from scipy.special import betainccinv, betaincinv

    k, n, beta = int(k), int(n), float(beta)
    if lower:
        k = n - k  # Check the reflected binomial tail at 1 - p.
    if k == n:
        return 0.0 if lower else 1.0
    # Invert directly on the requested side to preserve very small endpoints.
    p = float(betaincinv(n - k, k + 1, beta) if lower else betainccinv(k + 1, n - k, beta))
    # Use the shorter sum. Prove CDF <= beta from above or 1-CDF >= 1-beta from below.
    complement = k >= n - k
    budget = Decimal.from_float(beta)
    prec = 45 - budget.adjusted() if complement else 45
    rounding = ROUND_FLOOR if complement else ROUND_CEILING
    with localcontext(prec=prec, rounding=rounding, Emin=MIN_EMIN, Emax=MAX_EMAX):
        step = math.ulp(p) * (-1 if lower else 1)
        while 0.0 <= p <= 1.0:
            x = Decimal.from_float(p)
            q = 1 - x
            if lower:
                x, q = q, x
            if complement:
                if _cdf(n - k - 1, n, q, x) + budget >= 1:
                    return p
            elif _cdf(k, n, x, q) <= budget:
                return p
            p += step
            step *= 2
    return 0.0 if lower else 1.0
