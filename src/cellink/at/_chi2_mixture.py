"""Tail probability of a weighted sum of chi-squared variables, as used by Skat and StructLMM.

The score statistics of SKAT and StructLMM follow, under the null, the distribution of

    Q = sum_j lambda_j * X_j,   X_j ~ chi2(1) independent,   lambda_j >= 0.

`chi2_mixture_sf(q, lambdas)` returns P(Q > q). It replaces Davies' method from `chiscore`,
which returned p-values more than 1e10 times too small below 1e-8 and up to 0.12 off above 0.5.

Method
------
- Equal weights: Q / lambda is chi2(J), so the p-value is `scipy.stats.chi2.sf`.
- Otherwise Imhof's (1961) integral. The part from 0 to 50 / (q / 2) is integrated by QUADPACK
  in decades ([0, 1], [1, 10], ...), so that small statistics, where this range is long and
  the integrand varies on the scale of 1 / lambda_min, are resolved; the oscillating rest is
  integrated to infinity by QUADPACK's Fourier routine (QAWF). The integrand is compiled with
  numba, so a p-value takes about 0.05 to 0.5 ms.
  When a bound on the integrand shows that nothing beyond a point U adds more than 1e-16, and
  U is within 200 periods of sin(q u / 2), the integral is taken directly on [0, U] instead.
  This is the case for high-rank kernels (hundreds to thousands of comparable weights), where
  QAWF fails; a QUADPACK piece that fails outright makes the p-value nan, with a warning.
- Below p = 1e-8 the integral loses relative accuracy. There the result is the saddlepoint
  approximation Phi_bar(w + log(v / w) / w) in Barndorff-Nielsen's r* form, as used by Kuonen
  (1999) (not the classical Lugannani-Rice formula), multiplied by a constant so that it
  equals Imhof's value 1e-8 at the statistic where Imhof gives 1e-8. The p-value is then
  continuous and decreasing in q across the switch; this costs about 20 more Imhof
  evaluations (a few ms), only for p < 1e-8. For a unique largest weight the unscaled
  approximation overestimates p by up to 16.6% as q grows (Gamma(1/2) e^(1/2) / sqrt(pi)); the
  scaling removes that when the largest weight already dominates at 1e-8, but compounds with it
  when the approximation is below the exact value at 1e-8 (spectra with many comparable
  weights), up to about +26% at p = 1e-50.

How it is validated (tests/test_chi2_mixture.py)
------------------------------------------------
Against exact values, not against this function or another approximation:

- Equal weights: chi2(J), p = 0.5 to 1e-50.
- Paired weights (every weight twice): the closed form for a sum of chi2(2) variables, a sum
  of exponentials; weight spreads up to 1e5 : 1, p = 0.5 to 1e-50.
- `tests/data/chi2_mixture_reference.csv`: unequal weights (J = 3 to 200, nearly equal weights,
  SKAT-like spectra) at p = 0.5 to 1e-50, and statistics far below the mean (p close to 1).
  The exact values come from Ruben's (1962) series evaluated with mpmath at 100 digits: the
  upper-tail series for p <= 0.5 and the lower-tail series for p close to 1. Each series sums
  positive terms with a computable bound on what is left (the coefficient mass left for the
  upper tail, the incomplete gamma factor of the next term for the lower tail), and is summed
  until that bound is below 1e-25 of the total. The script that wrote the file is
  `tests/data/make_chi2_mixture_reference.py`. For the 35 original cases, an independent
  re-implementation of the upper-tail series at 120 digits agreed to 1e-16.
- High-rank spectra (2000 and 5000 weights), p = 0.5 to 1e-20: Ruben's series in float64, which
  agrees to 5e-14 with an exact Laplace inversion along a contour through the saddlepoint.

Accuracy required by the tests (relative error): 1e-8 for p >= 1e-3, 1e-5 down to 1e-8,
25% below 1e-8 (the saddlepoint region; observed up to 18% at 1e-50 in these tests, and up to
26% for other spectra, see above), and an absolute error of
1e-12 for p > 0.5. The tests also check that null p-values are uniform, that p decreases in q
across the switch, and edge cases (zero, negative and round-off weights, q <= 0).
"""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
from scipy import LowLevelCallable, integrate, optimize, stats

__all__ = ["chi2_mixture_sf"]

SADDLEPOINT_BELOW = 1e-8
"""Imhof results below this p-value are replaced by the saddlepoint approximation."""

_RELATIVE_ZERO = 1e-10
"""Weights below this fraction of the largest weight are treated as zero."""

_NEGATIVE_TOLERANCE = 1e-6
"""Eigenvalues of a positive semi-definite kernel can come out slightly negative from round-off;
weights down to minus this fraction of the largest weight are treated as zero, more negative ones raise."""

_NEGLIGIBLE_TAIL = 1e-16
"""Imhof's integral is cut where a bound on the rest is below this (p changes by less than 1e-16 / pi)."""

_DIRECT_PERIODS = 200
"""If the cut is within this many periods of sin(w u), the integral is taken directly up to it, without QAWF."""


@cache
def _imhof_integrands() -> tuple[LowLevelCallable, LowLevelCallable, LowLevelCallable]:
    """Compile the three pieces of Imhof's integrand once, on first use.

    Each function receives ``(u, q / 2, lambda_1, ..., lambda_J)``. With
    ``theta(u) = sum_j arctan(lambda_j u) / 2`` and ``rho(u) = prod_j (1 + lambda_j^2 u^2)^(1/4)``,
    Imhof's formula is ``P(Q > q) = 1/2 + (1/pi) int_0^inf sin(theta(u) - q u / 2) / (u rho(u)) du``.
    """
    from numba import carray, cfunc, types

    signature = types.double(types.intc, types.CPointer(types.double))

    def make(kind):
        @cfunc(signature)
        def integrand(n, values):
            a = carray(values, n)
            u = a[0]
            w = a[1]
            if u == 0.0:
                if kind != 0:
                    return 0.0
                total = 0.0
                for j in range(2, n):
                    total += a[j]
                return 0.5 * total - w  # limit of the full integrand at u = 0
            theta = 0.0
            log_rho = 0.0
            for j in range(2, n):
                x = a[j] * u
                theta += 0.5 * np.arctan(x)
                log_rho += 0.25 * np.log1p(x * x)
            denominator = u * np.exp(log_rho)
            if kind == 0:
                return np.sin(theta - w * u) / denominator  # full integrand, on [0, A]
            if kind == 1:
                return np.sin(theta) / denominator  # multiplied by cos(w u) on [A, inf)
            return np.cos(theta) / denominator  # multiplied by sin(w u) on [A, inf)

        return LowLevelCallable(integrand.ctypes)

    return make(0), make(1), make(2)


class _IntegrationFailure(ArithmeticError):
    """A QUADPACK piece of Imhof's integral returned a value no integrand here can produce."""


def _checked(value: float) -> float:
    # Every piece is O(1). When QAWF fails it returns DBL_MAX (1.8e308) for both tail pieces, which
    # cancel in head + tail_cos - tail_sin and leave p = 0.5 exactly, with a small error estimate.
    if not (np.isfinite(value) and abs(value) < 1e3):
        raise _IntegrationFailure
    return value


def _integrand_negligible_beyond(lambdas: np.ndarray) -> float:
    """A point U beyond which Imhof's integrand adds less than `_NEGLIGIBLE_TAIL` to the integral.

    |integrand| <= 1 / (u rho(u)). log(1 + lambda^2 u^2) is convex in log u with slope
    2 s(u), s = lambda^2 u^2 / (1 + lambda^2 u^2), so for u >= U, rho(u) >= rho(U) (u / U)^(S / 2)
    with S = sum_j s_j(U), and the integral of the bound from U to infinity is at most 2 / (S rho(U)).
    """

    def log_bound(u):
        x2 = (lambdas * u) ** 2
        return np.log(2.0 / np.sum(x2 / (1.0 + x2))) - 0.25 * np.sum(np.log1p(x2))

    target = np.log(_NEGLIGIBLE_TAIL)
    lo, hi = 0.0, 1.0  # the largest weight is 1
    while log_bound(hi) > target:
        lo, hi = hi, 4.0 * hi
        if hi > 1e300:
            return np.inf
    while hi > 1.01 * lo:  # the bound decreases in u: bisect to 1%
        mid = 0.5 * hi if lo == 0.0 else np.sqrt(lo * hi)
        lo, hi = (mid, hi) if log_bound(mid) > target else (lo, mid)
    return hi


def _imhof_sf(q: float, lambdas: np.ndarray) -> float:
    # The tolerances (1e-15 absolute) are below what round-off allows on some pieces, so QUADPACK
    # warns that it can't reach them and returns its best estimate. Those estimates are what the
    # tests check against exact values, so the warnings carry no information for users. A piece
    # that failed outright raises _IntegrationFailure instead (see _checked).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", integrate.IntegrationWarning)
        return _imhof_sf_unchecked(q, lambdas)


def _quad(f, a, b, args):
    return _checked(integrate.quad(f, a, b, args=args, limit=200, epsabs=1e-15, epsrel=1e-12)[0])


def _imhof_sf_unchecked(q: float, lambdas: np.ndarray) -> float:
    full, sin_part, cos_part = _imhof_integrands()
    w = q / 2.0
    args = (w, *lambdas)
    split = 50.0 / w
    end = _integrand_negligible_beyond(lambdas)
    if end <= max(split, 2.0 * np.pi * _DIRECT_PERIODS / w):
        # Nothing that matters lies beyond `end`, within a few hundred periods of sin(w u): integrate
        # [0, end] directly, in decades cut into pieces of at most 10 periods, and skip QAWF. This is
        # the case for high-rank kernels (many comparable weights), where theta(u) still turns at a
        # rate close to w beyond the split, so QAWF's assumption of a slowly varying factor fails
        # and it returns DBL_MAX.
        decades = [0.0, *(10.0**k for k in range(int(np.ceil(np.log10(end)))) if 10.0**k < end), end]
        step = 20.0 * np.pi / w
        edges = [0.0]
        for a, b in zip(decades[:-1], decades[1:], strict=True):
            edges += list(np.linspace(a, b, max(1, int(np.ceil((b - a) / step))) + 1)[1:])
        return 0.5 + sum(_quad(full, a, b, args) for a, b in zip(edges[:-1], edges[1:], strict=False)) / np.pi
    # integrate the head in decades: for small q the range is long and the integrand varies on
    # every scale from 1 / lambda_max to 1 / lambda_min, which one adaptive call can miss
    edges = [0.0, *(10.0**k for k in range(int(np.ceil(np.log10(split)))) if 10.0**k < split), split]
    head = sum(_quad(full, a, b, args) for a, b in zip(edges[:-1], edges[1:], strict=False))
    # sin(theta - w u) = sin(theta) cos(w u) - cos(theta) sin(w u): QUADPACK's QAWF integrates
    # each product to infinity, which a plain quadrature can't do for an oscillating integrand
    tail_cos = integrate.quad(sin_part, split, np.inf, args=args, weight="cos", wvar=w, epsabs=1e-14, limlst=200)[0]
    tail_sin = integrate.quad(cos_part, split, np.inf, args=args, weight="sin", wvar=w, epsabs=1e-14, limlst=200)[0]
    return 0.5 + (head + _checked(tail_cos) - _checked(tail_sin)) / np.pi


def _saddlepoint_sf(q: float, lambdas: np.ndarray) -> float:
    """Lugannani-Rice saddlepoint approximation of P(Q > q) (Kuonen 1999)."""

    def cgf(t):
        return -0.5 * np.sum(np.log1p(-2.0 * t * lambdas))

    def cgf1(t):
        return np.sum(lambdas / (1.0 - 2.0 * t * lambdas))

    def cgf2(t):
        return np.sum(2.0 * lambdas**2 / (1.0 - 2.0 * t * lambdas) ** 2)

    if abs(q - lambdas.sum()) < 1e-8 * lambdas.sum():
        return 0.5  # q at the mean: the saddlepoint is t = 0, where the formula is 0 / 0
    upper = (1.0 - 1e-12) / (2.0 * lambdas.max())
    lower = -lambdas.size / (2.0 * q) - 1.0
    while cgf1(lower) > q:
        lower *= 2.0
    t = optimize.brentq(lambda s: cgf1(s) - q, lower, upper, xtol=1e-300, rtol=1e-14, maxiter=500)
    w = np.sign(t) * np.sqrt(2.0 * (t * q - cgf(t)))
    v = t * np.sqrt(cgf2(t))
    return float(stats.norm.sf(w + np.log(v / w) / w))


def chi2_mixture_sf(q: float, lambdas: np.ndarray) -> float:
    """P(sum_j lambda_j X_j > q) for independent X_j ~ chi2(1) and weights lambda_j >= 0.

    Parameters
    ----------
    q
        Observed value of the statistic.
    lambdas
        Weights, for example the eigenvalues of the kernel of a SKAT or StructLMM score
        statistic. Weights below 1e-10 times the largest weight, including round-off
        negatives down to -1e-6 times the largest weight, are treated as zero.

    Returns
    -------
    float
        The upper-tail probability; ``nan`` if no weight is positive or an input isn't finite.
    """
    lambdas = np.asarray(lambdas, dtype=float).ravel()
    q_array = np.asarray(q, dtype=float)
    if q_array.size != 1:
        raise ValueError(f"chi2_mixture_sf takes one statistic, got {q_array.size}.")
    q = q_array.item()
    if lambdas.size == 0 or not np.all(np.isfinite(lambdas)) or not np.isfinite(q):
        return float("nan")
    largest = lambdas.max()
    if largest <= 0.0:
        return float("nan")
    if lambdas.min() < -_NEGATIVE_TOLERANCE * largest:
        raise ValueError("chi2_mixture_sf needs non-negative weights.")
    lambdas = lambdas[lambdas > _RELATIVE_ZERO * largest]
    if q <= 0.0:
        return 1.0
    # rescale so the largest weight is 1; the probability doesn't change
    q, lambdas = q / largest, lambdas / largest
    if np.ptp(lambdas) <= 1e-12:
        return float(stats.chi2.sf(q / lambdas[0], lambdas.size))
    try:
        p = _imhof_sf(q, lambdas)
        if p < SADDLEPOINT_BELOW:
            return _anchored_saddlepoint_sf(q, lambdas, p)
    except _IntegrationFailure:
        warnings.warn(
            f"chi2_mixture_sf: Imhof's integral failed (q / largest weight = {q:.6g}, {lambdas.size} weights); "
            "returning nan.",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("nan")
    return float(min(p, 1.0))


def _anchored_saddlepoint_sf(q: float, lambdas: np.ndarray, p_imhof: float) -> float:
    """The saddlepoint approximation, scaled to equal Imhof's 1e-8 where Imhof gives 1e-8.

    This keeps the p-value continuous and decreasing across the switch. The bracket for that
    statistic runs from the mean (p around 0.3 to 0.5) to a statistic where the saddlepoint
    gives 1e-10, where Imhof is still accurate to about 1e-7 relative.
    """
    target = SADDLEPOINT_BELOW
    mean = lambdas.sum()
    upper = q
    if not (p_imhof > 0 and _saddlepoint_sf(q, lambdas) > target / 100):
        upper = optimize.brentq(
            lambda s: np.log(_saddlepoint_sf(s, lambdas)) - np.log(target / 100), mean, q, rtol=1e-10
        )
    q_switch = optimize.brentq(
        lambda s: np.log(max(_imhof_sf(s, lambdas), 1e-300)) - np.log(target), mean, upper, rtol=1e-12
    )
    return float(target * _saddlepoint_sf(q, lambdas) / _saddlepoint_sf(q_switch, lambdas))
