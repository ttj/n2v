"""
Bounds of exp, expm1, log and log1p at float64 points, for the rules of the
functions that are made of them: Exp, Log, Softplus, LogSigmoid, ELU, CELU,
SELU and Mish.

Accuracy assumed, relative to the exact value: 2^-50 for numpy's exp, plus two
smallest subnormal numbers, as for Softmax (n2v.nn.layer_ops.softmax_reach), and
2^-49 for expm1, log and log1p, plus one smallest subnormal number. NumPy does
not document a bound, so these are assumptions.

Where they come from. A value is within e units in the last place, and such a unit
is at most 2^-52 of the value. The largest errors that Gladman, Innocente,
Mather and Zimmermann know of ("Accuracy of Mathematical Functions in Single,
Double, Double Extended, and Quadruple Precision", edition for glibc 2.42,
Table 3) are in glibc

    exp 0.511, expm1 0.913, log 0.520, log1p 0.899

units, and 1.50, 3.06, 0.95 and 1.74 in the worst of the other libraries there.
On a processor with AVX-512 numpy can call vector code instead, which is made
for an error of at most 4 units, 2^-50 of the value. So 2^-49 leaves a factor of two.

Measured against 200 bits at 400,000 to 700,000 points per function, in units of
2^-53 of the exact value: exp 1.17, expm1 1.01, log 1.09 and log1p 1.10. 2^-49 is
16 of them. For log three in seven of the points are near 1, at distances from 1e-16 on.
There the value is as small as the distance, and the error is relative to it.
"""

import numpy as np

from n2v.nn.layer_ops.softmax_reach import _EXP_RELATIVE, _EXP_SUBNORMAL
from n2v.utils.ns_certificate import _ETA, _add_dir

_RELATIVE = 2.0 ** -49


def _around(value: np.ndarray, relative: float, least) -> tuple:
    """The value moved outward by its error, to both sides."""
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        error = np.abs(value) * relative + least
    return _add_dir(value, -error, -1.0), _add_dir(value, error, 1.0)


def exp_bounds(x: np.ndarray):
    """Bounds of exp(x), the lower one at least 0. Where exp(x) is above every float64
    number, the upper one is infinite and the lower one 0."""
    with np.errstate(over='ignore', under='ignore'):
        value = np.exp(x)
    low, high = _around(value, _EXP_RELATIVE, _EXP_SUBNORMAL)
    return np.maximum(low, 0.0), high


def expm1_bounds(x: np.ndarray):
    """Bounds of exp(x) - 1 for x at most 0, inside [-1, 0]."""
    low, high = _around(np.expm1(x), _RELATIVE, np.where(x == 0.0, 0.0, _ETA))
    return np.maximum(low, -1.0), np.minimum(high, 0.0)


def log_bounds(x: np.ndarray):
    """Bounds of log(x) for x above 0. log(1) = 0 is exact."""
    return _around(np.log(x), _RELATIVE, np.where(x == 1.0, 0.0, _ETA))


def log1p_bounds(x: np.ndarray):
    """Bounds of log(1 + x) for x at least 0, the lower one at least 0."""
    low, high = _around(np.log1p(x), _RELATIVE, np.where(x == 0.0, 0.0, _ETA))
    return np.maximum(low, 0.0), high
