"""Tests of `chi2_mixture_sf` against exact values; see the module docstring of `cellink.at._chi2_mixture`."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cellink.at._chi2_mixture import SADDLEPOINT_BELOW, chi2_mixture_sf

REFERENCE = Path(__file__).parent / "data" / "chi2_mixture_reference.csv"
TARGETS = [0.5, 0.05, 1e-3, 1e-6, 1e-10, 1e-20, 1e-50]


def _assert_close(p, p_exact, context=""):
    """Imhof is near exact above 1e-8, the anchored saddlepoint within 25% below; p near 1 to 1e-12."""
    if p_exact > 0.5:
        assert abs(p - p_exact) <= 1e-12, (context, p, p_exact)
        return
    rel = 1e-8 if p_exact >= 1e-3 else 1e-5 if p_exact >= SADDLEPOINT_BELOW else 0.25
    assert p == pytest.approx(p_exact, rel=rel, abs=0.0), (context, p, p_exact)


def _paired_sf(q, mu):
    """Exact P(sum_j mu_j * chi2(2) > q) for distinct mu_j: a sum of exponentials."""
    mu = np.asarray(mu, float)
    return sum(np.prod([m / (m - other) for other in mu if other != m]) * np.exp(-q / (2 * m)) for m in mu)


def _q_for(target, sf, lo=1e-6, hi=1e4):
    """Find q with sf(q) = target by bisection in log space."""
    assert sf(lo) > target > sf(hi), "target outside the bracket"
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if sf(mid) > target else (lo, mid)
    return np.sqrt(lo * hi)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("n_weights", [1, 3, 10])
def test_equal_weights_match_chi2(target, n_weights):
    q = stats.chi2.isf(target, n_weights) * 2.5
    assert chi2_mixture_sf(q, np.full(n_weights, 2.5)) == pytest.approx(target, rel=1e-10, abs=0.0)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "mu",
    [[1.0, 0.5, 0.2], [3.0, 1.0, 0.3, 0.1, 0.03, 0.01], [1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5]],
    ids=["spread 5", "spread 300", "spread 1e5"],
)
def test_paired_weights_match_closed_form(target, mu):
    q = _q_for(target, lambda x: _paired_sf(x, mu))
    _assert_close(chi2_mixture_sf(q, np.repeat(mu, 2)), _paired_sf(q, mu), (mu, target))


def test_matches_ruben_series_reference():
    """Unequal, nearly equal, J = 200, SKAT-like, and q far below the mean; see make_chi2_mixture_reference.py."""
    reference = pd.read_csv(REFERENCE)
    assert len(reference) == 65
    assert (reference["p_exact"] > 0.5).sum() >= 16  # the cases with q far below the mean
    for row in reference.itertuples():
        lambdas = np.array(row.lambdas.split(), dtype=float)
        _assert_close(chi2_mixture_sf(row.q, lambdas), row.p_exact, (row.family, row.q))


@pytest.mark.parametrize(
    "n_weights, q, p_exact",
    [
        (2000, 1500.0, 0.4955755751496734),
        (2000, 1650.0, 0.0012841546199969165),
        (2000, 1800.0, 2.6505005065560487e-09),
        (5000, 3750.0, 0.4972017554661487),
        (5000, 4125.0, 9.826506669424484e-07),
        (5000, 4500.0, 1.4936256386610686e-20),
    ],
)
def test_high_rank_kernel(n_weights, q, p_exact):
    """Thousands of comparable weights, as in Skat with up to 5000 variants.

    QUADPACK's QAWF used to fail on the tail of Imhof's integral here and return 1.8e308 for both
    pieces, which cancelled to p = 0.5 at every q. The exact values are Ruben's series in float64
    (positive terms, truncation bounded) and agree to 5e-14 with an exact Laplace inversion along a
    contour through the saddlepoint.
    """
    _assert_close(chi2_mixture_sf(q, np.linspace(1.0, 0.5, n_weights)), p_exact, (n_weights, q))


@pytest.mark.parametrize("lambdas", [[1.0, 0.5], [0.6448, 0.5182, 0.2300], list(np.geomspace(1, 1e-3, 20))])
def test_continuous_and_decreasing_across_the_switch(lambdas):
    """Below 1e-8 the saddlepoint is scaled to meet Imhof, so p has no jump where the method changes."""
    lambdas = np.asarray(lambdas)
    q_switch = _q_for(SADDLEPOINT_BELOW, lambda x: chi2_mixture_sf(x, lambdas), lo=1e-3, hi=1e4)
    above, below = chi2_mixture_sf(q_switch * (1 - 1e-6), lambdas), chi2_mixture_sf(q_switch * (1 + 1e-6), lambdas)
    assert above > below
    assert above / below < 1.001
    # steps of 0.01% in q change p by about 0.3%, far less than the 7 to 10% jump a plain switch makes
    p = [chi2_mixture_sf(q, lambdas) for q in q_switch * np.linspace(0.99, 1.01, 201)]
    assert all(a > b for a, b in zip(p, p[1:], strict=False))


def test_rank_deficient_kernel():
    """The kernel of [A, A] has twice the eigenvalues of A's kernel plus zeros, some of them slightly negative."""
    rng = np.random.default_rng(0)
    A = rng.binomial(2, 0.2, size=(200, 15)).astype(float)
    A -= A.mean(0)
    duplicated = np.linalg.eigvalsh(np.hstack([A, A]).T @ np.hstack([A, A]))
    assert (np.abs(duplicated) < 1e-8 * duplicated.max()).sum() >= 15
    single = 2 * np.linalg.eigvalsh(A.T @ A)
    for q in [1.0, single.sum(), 3 * single.sum()]:
        assert chi2_mixture_sf(q, duplicated) == pytest.approx(chi2_mixture_sf(q, single), rel=1e-9, abs=0.0)


def test_null_p_values_are_uniform():
    rng = np.random.default_rng(0)
    lambdas = np.array([5.0, 2.0, 1.0, 0.5, 0.1])
    q = rng.chisquare(1, size=(2000, lambdas.size)) @ lambdas
    p = np.array([chi2_mixture_sf(x, lambdas) for x in q])
    assert stats.kstest(p, "uniform").pvalue > 0.01
    assert abs((p < 0.05).mean() - 0.05) < 0.015


def test_edge_cases():
    lambdas = np.array([2.0, 1.0])
    assert chi2_mixture_sf(0.0, lambdas) == 1.0
    assert chi2_mixture_sf(-1.0, lambdas) == 1.0
    assert np.isnan(chi2_mixture_sf(1.0, np.zeros(3)))
    assert np.isnan(chi2_mixture_sf(1.0, np.array([])))
    assert np.isnan(chi2_mixture_sf(np.nan, lambdas))
    # zero weights and round-off negatives from an eigen-decomposition don't change the result
    assert chi2_mixture_sf(4.0, [2.0, 1.0, 0.0, -1e-9]) == pytest.approx(
        chi2_mixture_sf(4.0, lambdas), rel=1e-12, abs=0.0
    )
    # a one-element array is accepted as the statistic, as Skat passes it
    assert chi2_mixture_sf(np.array([4.0]), lambdas) == chi2_mixture_sf(4.0, lambdas)
    with pytest.raises(ValueError, match="non-negative"):
        chi2_mixture_sf(4.0, [2.0, -0.5])
    with pytest.raises(ValueError, match="one statistic"):
        chi2_mixture_sf([1.0, 2.0], lambdas)
