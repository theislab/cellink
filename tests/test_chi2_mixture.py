from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cellink.at._chi2_mixture import SADDLEPOINT_BELOW, chi2_mixture_sf

REFERENCE = Path(__file__).parent / "data" / "chi2_mixture_reference.csv"
TARGETS = [0.5, 0.05, 1e-3, 1e-6, 1e-10, 1e-20, 1e-50]


def _tolerance(p_exact):
    """Relative error allowed: Imhof is near exact above 1e-8, the saddlepoint within about 15% below."""
    if p_exact >= 1e-3:
        return 1e-8
    if p_exact >= SADDLEPOINT_BELOW:
        return 1e-5
    return 0.2


def _paired_sf(q, mu):
    """Exact P(sum_j mu_j * chi2(2) > q) for distinct mu_j: a sum of exponentials."""
    mu = np.asarray(mu, float)
    return sum(np.prod([m / (m - other) for other in mu if other != m]) * np.exp(-q / (2 * m)) for m in mu)


def _q_for(target, sf, lo=1e-6, hi=1e4):
    """Find q with sf(q) = target by bisection in log space."""
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if sf(mid) > target else (lo, mid)
    return np.sqrt(lo * hi)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("n_weights", [1, 3, 10])
def test_equal_weights_match_chi2(target, n_weights):
    q = stats.chi2.isf(target, n_weights) * 2.5
    assert chi2_mixture_sf(q, np.full(n_weights, 2.5)) == pytest.approx(target, rel=1e-10)


@pytest.mark.parametrize("target", TARGETS)
def test_nearly_equal_weights_match_chi2(target):
    """Weights 1e-6 apart go through Imhof (or the saddlepoint), not the chi2 shortcut."""
    lambdas = np.array([1.0, 1.0 - 1e-6, 1.0 - 2e-6, 1.0 - 3e-6])
    q = stats.chi2.isf(target, 4)
    assert chi2_mixture_sf(q, lambdas) == pytest.approx(target, rel=max(_tolerance(target), 1e-4))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("mu", [[1.0, 0.5, 0.2], [3.0, 1.0, 0.3, 0.1, 0.03, 0.01]])
def test_paired_weights_match_closed_form(target, mu):
    q = _q_for(target, lambda x: _paired_sf(x, mu))
    p_exact = _paired_sf(q, mu)
    lambdas = np.repeat(mu, 2)
    assert chi2_mixture_sf(q, lambdas) == pytest.approx(p_exact, rel=_tolerance(p_exact))


def test_matches_ruben_series_reference():
    """35 cases with unequal weights; exact values from Ruben's series evaluated with mpmath at 60 digits."""
    reference = pd.read_csv(REFERENCE)
    assert len(reference) == 35
    for row in reference.itertuples():
        lambdas = np.array(row.lambdas.split(), dtype=float)
        p = chi2_mixture_sf(row.q, lambdas)
        assert p == pytest.approx(row.p_exact, rel=_tolerance(row.p_exact)), (row.family, row.q, row.p_exact, p)


def test_null_p_values_are_uniform():
    rng = np.random.default_rng(0)
    lambdas = np.array([5.0, 2.0, 1.0, 0.5, 0.1])
    q = rng.chisquare(1, size=(2000, lambdas.size)) @ lambdas
    p = np.array([chi2_mixture_sf(x, lambdas) for x in q])
    assert stats.kstest(p, "uniform").pvalue > 0.01
    assert abs((p < 0.05).mean() - 0.05) < 0.015


def test_scaling_and_ordering():
    lambdas = np.array([0.9, 0.4, 0.05])
    assert chi2_mixture_sf(3.0, lambdas) == pytest.approx(chi2_mixture_sf(3e5, lambdas * 1e5), rel=1e-10)
    assert chi2_mixture_sf(3.0, lambdas) == pytest.approx(chi2_mixture_sf(3.0, lambdas[::-1]), rel=1e-12)
    p = [chi2_mixture_sf(q, lambdas) for q in np.linspace(0.1, 60, 40)]
    assert all(a > b for a, b in zip(p, p[1:], strict=False))


def test_edge_cases():
    lambdas = np.array([2.0, 1.0])
    assert chi2_mixture_sf(0.0, lambdas) == 1.0
    assert chi2_mixture_sf(-1.0, lambdas) == 1.0
    assert np.isnan(chi2_mixture_sf(1.0, np.zeros(3)))
    assert np.isnan(chi2_mixture_sf(1.0, np.array([])))
    assert np.isnan(chi2_mixture_sf(np.nan, lambdas))
    # zero weights and round-off negatives from an eigen-decomposition don't change the result
    assert chi2_mixture_sf(4.0, [2.0, 1.0, 0.0, -1e-9]) == pytest.approx(chi2_mixture_sf(4.0, lambdas), rel=1e-12)
    # a one-element array is accepted as the statistic, as Skat passes it
    assert chi2_mixture_sf(np.array([4.0]), lambdas) == chi2_mixture_sf(4.0, lambdas)
    with pytest.raises(ValueError, match="non-negative"):
        chi2_mixture_sf(4.0, [2.0, -0.5])
    with pytest.raises(ValueError, match="one statistic"):
        chi2_mixture_sf([1.0, 2.0], lambdas)
