"""Tests of cellink's REML null model, against a dense computation and against limix-core.

The `limix_core` fixture (tests/conftest.py) skips the comparison tests when limix-core,
which is in the `test` extra only, isn't installed.
"""

import subprocess
import sys

import numpy as np
import numpy.linalg as la
import pandas as pd
import pytest
from anndata import AnnData

from cellink.at._chi2_mixture import chi2_mixture_sf
from cellink.at._null_model import (
    CollinearCovariatesError,
    ConstantPhenotypeError,
    NullModel2KronSumLR,
    svd_reduce,
)
from cellink.at.skat import _skat_test
from cellink.at.structlmm import StructLMM

# Starting values of (Cr, Cn) that cellink passed to limix-core
SKAT_INIT = (1e-9, 1.0)
STRUCTLMM_INIT = (0.5, 0.5)


def _fit_limix(limix_core, y, F, G, init):
    gp = limix_core.GP2KronSumLR(Y=y, Cn=limix_core.FreeFormCov(1), G=G, F=F, A=np.ones((1, 1)))
    gp.covar.Cr.setCovariance(init[0] * np.ones((1, 1)))
    gp.covar.Cn.setCovariance(init[1] * np.ones((1, 1)))
    gp.optimize(verbose=False)
    return gp


def _P_limix(gp, X):
    """P X as cellink computed it with limix-core."""
    KiX = gp.covar.solve(X)
    W = gp.mean.W
    return KiX - gp.covar.solve(W @ (la.inv(W.T @ gp.covar.solve(W)) @ (W.T @ KiX)))


def _score_test(P, y, W):
    """Score statistic Q, W^T P W and the p-value, as in StructLMM and Skat."""
    Q = ((W.T @ P(y)) ** 2).sum()
    L = W.T @ P(W)
    return Q, L, chi2_mixture_sf(Q, la.eigvalsh(L))


def _limix_at(limix_core, y, F, G, s2r, s2n):
    """limix-core's model at given variances, without fitting.

    `FreeFormCov` adds a jitter of 1e-4 to Cn, and `Cr = 0` gives NaN in limix-core, so
    the boundary is taken as Cr = 1e-12 s2n.
    """
    Cn = limix_core.FreeFormCov(1)
    gp = limix_core.GP2KronSumLR(Y=y, Cn=Cn, G=G, F=F, A=np.ones((1, 1)))
    gp.covar.Cr.setCovariance(max(s2r, 1e-12 * s2n) * np.ones((1, 1)))
    gp.covar.Cn.setCovariance((s2n - Cn.jitter) * np.ones((1, 1)))
    np.testing.assert_allclose(gp.covar.Cn.K().item(), s2n, rtol=1e-12)
    return gp


def _assert_score_tests_close(P0, P1, y, W, rtol):
    Q0, L0, p0 = _score_test(P0, y, W)
    Q1, L1, p1 = _score_test(P1, y, W)
    np.testing.assert_allclose(L1, L0, rtol=0, atol=rtol * np.abs(L0).max())
    np.testing.assert_allclose(Q1, Q0, rtol=rtol)
    np.testing.assert_allclose(p1, p0, rtol=rtol)


# limix-core's L-BFGS stops when the gradient is small, which on a flat REML optimum can leave
# the variances 1e-4 (relative) away from the optimum, with a REML value worse by 1e-8.
FIT_RTOL = 1e-4


def _assert_matches_limix(
    limix_core, y, F, G, W, init=STRUCTLMM_INIT, lml_rtol=1e-10, same_rtol=1e-8, fit_rtol=FIT_RTOL
):
    """Compare with limix-core, at the same variances and after fitting.

    At cellink's REML variances, limix-core gives the same REML value (to `lml_rtol`) and
    the same W^T P W, score and p-value (to `same_rtol`). Fitted by limix-core from `init`, its
    REML value is not better than cellink's. Where it is worse by more than 1e-6, limix-core
    stopped early or in a worse minimum; it is then refitted from cellink's variances. The
    score tests of that fit agree with cellink's to `fit_rtol`.
    """
    null = NullModel2KronSumLR(y, F, G)
    same = _limix_at(limix_core, y, F, G, null.s2r, null.s2n)
    np.testing.assert_allclose(null.LML, same.LML(), rtol=lml_rtol)
    _assert_score_tests_close(lambda X: _P_limix(same, X), null.P, y, W, rtol=same_rtol)

    tol = max(1e-8, lml_rtol * abs(null.LML))
    gp = _fit_limix(limix_core, y, F, G, init)
    assert null.LML <= gp.LML() + tol
    if gp.LML() > null.LML + max(1e-6, tol):
        gp = _fit_limix(limix_core, y, F, G, (max(null.s2r, 1e-9), null.s2n - 1e-4))
        assert abs(gp.LML() - null.LML) <= max(1e-6, tol)
    _assert_score_tests_close(lambda X: _P_limix(gp, X), null.P, y, W, rtol=fit_rtol)
    return null, gp


def _simulate(rng, n, E, h, p=3):
    """y with a share h of the non-fixed variance explained by E, covariates F with an intercept."""
    F = np.c_[np.ones(n), rng.normal(size=(n, p - 1))]
    u = E @ rng.normal(size=E.shape[1])
    y = F @ rng.normal(size=p) + np.sqrt(h) * u / u.std() + np.sqrt(1 - h) * rng.normal(size=n)
    return y[:, None], F


def _dense_lml(y, F, G, s2r, s2n):
    """REML value from dense matrices, on the QR factor of F so collinear F stays accurate."""
    K = s2r * G @ G.T + s2n * np.eye(len(y))
    Ki = la.inv(K)
    Q, R = la.qr(F)
    A = Q.T @ Ki @ Q
    yPy = (y.T @ Ki @ y - y.T @ Ki @ Q @ la.solve(A, Q.T @ Ki @ y)).item()
    return 0.5 * (la.slogdet(K)[1] + yPy + la.slogdet(A)[1] + 2 * np.log(np.abs(np.diag(R))).sum())


def _grid_lml(null, log_delta):
    return np.array([null._profile(t)[0] for t in log_delta])


# ---------------------------------------------------------------------------
# without limix-core
# ---------------------------------------------------------------------------


def test_lml_and_projection_match_dense_computation():
    rng = np.random.default_rng(0)
    n, k = 60, 4
    E = rng.normal(size=(n, k))
    y, F = _simulate(rng, n, E, h=0.5)
    null = NullModel2KronSumLR(y, F, E)

    K = null.s2r * E @ E.T + null.s2n * np.eye(n)
    Ki = la.inv(K)
    Areml = F.T @ Ki @ F
    P = Ki - Ki @ F @ la.inv(Areml) @ F.T @ Ki
    b = la.solve(Areml, F.T @ Ki @ y)
    # as limix-core's GP.LML: logdet K, y^T K^-1 y, logdet Areml and y^T K^-1 F b
    lml = 0.5 * (la.slogdet(K)[1] + (y.T @ Ki @ y).item() + la.slogdet(Areml)[1] - (y.T @ Ki @ F @ b).item())

    np.testing.assert_allclose(null.LML, lml, rtol=1e-10)
    np.testing.assert_allclose(null.LML, _dense_lml(y, F, E, null.s2r, null.s2n), rtol=1e-10)
    np.testing.assert_allclose(null.Areml, Areml, rtol=1e-10)
    X = rng.normal(size=(n, 3))
    np.testing.assert_allclose(null.solve(X), Ki @ X, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(null.P(X), P @ X, rtol=1e-8, atol=1e-12)
    # REML optimum: no grid point is better
    assert null.LML <= _grid_lml(null, np.linspace(-20, 20, 401)).min() + 1e-10


def test_svd_reduce_drops_duplicated_and_zero_columns():
    rng = np.random.default_rng(1)
    E = rng.normal(size=(30, 3))
    U, S = svd_reduce(np.c_[E, E[:, :1], np.zeros(30)])
    assert U.shape == (30, 3)
    np.testing.assert_allclose(U * S @ U.T, np.c_[E, E[:, :1]] @ np.c_[E, E[:, :1]].T, atol=1e-10)


def test_linearly_dependent_covariates_raise():
    rng = np.random.default_rng(2)
    n = 50
    E = rng.normal(size=(n, 2))
    y, F = _simulate(rng, n, E, h=0.3)
    for F_bad in (np.c_[F, F[:, 1]], np.c_[F, np.zeros(n)], np.c_[F, 2 * np.ones(n)]):
        with pytest.raises(ValueError, match="linearly dependent"):
            NullModel2KronSumLR(y, F_bad, E)


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1e4, 1e8])
def test_result_does_not_depend_on_the_scale_of_G(scale):
    """The search range follows the singular values of G, so G * scale gives the same fit."""
    rng = np.random.default_rng(11)
    n, k = 500, 5
    E = rng.normal(size=(n, k))
    y, F = _simulate(rng, n, E, h=0.5)
    g = rng.binomial(2, 0.3, (n, 1)).astype(float)
    ref = NullModel2KronSumLR(y, np.c_[F, g], E)
    null = NullModel2KronSumLR(y, np.c_[F, g], E * scale)
    np.testing.assert_allclose(null.LML, ref.LML, rtol=1e-10)
    np.testing.assert_allclose(null.s2r * scale**2, ref.s2r, rtol=1e-6)
    p_ref, p = (_score_test(m.P, y, g * E)[2] for m in (ref, null))
    np.testing.assert_allclose(p, p_ref, rtol=1e-6)


def test_covariates_of_very_different_scales_are_not_collinear():
    """The rank check compares each column with its own norm, not with the largest column."""
    rng = np.random.default_rng(12)
    n = 20_000
    F = np.c_[np.ones(n), rng.normal(size=n), 1e12 * rng.normal(size=n), 1.7e9 + rng.normal(size=n)]
    y = rng.normal(size=(n, 1))
    null = NullModel2KronSumLR(y, F, np.ones((n, 1)))
    # rescaling the columns of F changes LML by the log of the scales; the last column is
    # nearly collinear with the intercept (condition number 1e9), which limits the precision
    norms = la.norm(F, axis=0)
    rescaled = NullModel2KronSumLR(y, F / norms, np.ones((n, 1)))
    np.testing.assert_allclose(null.LML, rescaled.LML + np.log(norms).sum(), rtol=1e-6)


def test_invalid_input_raises():
    rng = np.random.default_rng(13)
    n = 30
    E = rng.normal(size=(n, 2))
    y, F = _simulate(rng, n, E, h=0.3)
    y_nan = y.copy()
    y_nan[3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        NullModel2KronSumLR(y_nan, F, E)
    with pytest.raises(ValueError, match="more samples than covariates"):
        NullModel2KronSumLR(y[:3], F[:3], E[:3])
    with pytest.raises(ValueError, match="exactly one of G and US"):
        NullModel2KronSumLR(y, F)


def test_constant_phenotype_gives_p_one():
    """y in the span of F: P y = 0, so the score is 0 and p = 1, as limix-core gave."""
    rng = np.random.default_rng(14)
    n = 300
    X = rng.binomial(2, 0.3, (n, 5)).astype(float)
    F = np.c_[np.ones(n), rng.normal(size=n)]
    for y in (np.zeros((n, 1)), np.ones((n, 1)), F @ [[1.0], [2.0]]):
        with pytest.raises(ConstantPhenotypeError):
            NullModel2KronSumLR(y, F, np.ones((n, 1)))
        with pytest.warns(UserWarning, match="constant"):
            assert _skat_test(y, X, F)[0, 0] == 1.0

    obs = pd.DataFrame({"pheno": np.zeros(n), "env": rng.normal(size=n)}, index=[f"D{i}" for i in range(n)])
    adata = AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"snp{i}" for i in range(5)]))
    with pytest.warns(UserWarning, match="constant"):
        np.testing.assert_array_equal(StructLMM(y="pheno", E="env", data=adata).interaction_test(adata), 1.0)


def test_constant_variant_gets_nan_and_the_scan_goes_on():
    rng = np.random.default_rng(15)
    n = 300
    X = rng.binomial(2, 0.3, (n, 4)).astype(float)
    X[:, 1] = 0.0
    X[:, 2] = 2.0
    obs = pd.DataFrame({"pheno": rng.normal(size=n), "env": rng.normal(size=n)}, index=[f"D{i}" for i in range(n)])
    adata = AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"snp{i}" for i in range(4)]))
    with pytest.warns(UserWarning, match="constant or collinear"):
        p = StructLMM(y="pheno", E="env", data=adata).interaction_test(adata)
    assert np.isnan(p[1:3]).all()
    assert np.isfinite(p[[0, 3]]).all()


def test_collinear_covariates_raise_before_the_scan():
    rng = np.random.default_rng(16)
    n = 100
    obs = pd.DataFrame({"pheno": rng.normal(size=n), "env": rng.normal(size=n), "a": rng.normal(size=n)})
    obs["b"] = 2 * obs["a"]
    obs.index = [f"D{i}" for i in range(n)]
    adata = AnnData(X=rng.binomial(2, 0.3, (n, 2)).astype(float), obs=obs)
    with pytest.raises(CollinearCovariatesError):
        StructLMM(y="pheno", E="env", F="a + b", data=adata)


def test_skat_accepts_1d_phenotype_and_variant():
    """A 1-D y or a single 1-D variant gives the same p-value as the (n, 1) column."""
    rng = np.random.default_rng(19)
    n = 300
    X = rng.binomial(2, 0.3, (n, 5)).astype(float)
    F = np.c_[np.ones(n), rng.normal(size=n)]
    y = rng.normal(size=n)
    p = _skat_test(y[:, None], X, F)[0, 0]
    assert 0.01 < p < 0.99
    assert _skat_test(y, X, F)[0, 0] == pytest.approx(p, rel=1e-12)
    assert _skat_test(pd.Series(y), X, F)[0, 0] == pytest.approx(p, rel=1e-12)
    assert _skat_test(y, X[:, 0], F)[0, 0] == pytest.approx(_skat_test(y[:, None], X[:, [0]], F)[0, 0], rel=1e-12)
    null = NullModel2KronSumLR(y, F, np.ones((n, 1)))
    np.testing.assert_allclose(null.P(y), null.P(y[:, None])[:, 0], rtol=1e-12)


def test_fit_info():
    rng = np.random.default_rng(17)
    n = 200
    X = rng.binomial(2, 0.3, (n, 5)).astype(float)
    y, F = _simulate(rng, n, np.ones((n, 1)), h=0.0)
    _, info = _skat_test(y, X, F, return_info=True)
    null = NullModel2KronSumLR(y, F, np.ones((n, 1)))
    assert info == {"s2r": null.s2r, "s2n": null.s2n, "LML": null.LML}


def test_import_cellink_leaves_scipy_intact():
    """cellink patched scipy.__getattr__ for limix-core, which broke scipy.signal and others."""
    code = "import cellink, cellink.at, scipy; scipy.signal; scipy.io; scipy.datasets; scipy.linalg"
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------------------
# against limix-core
# ---------------------------------------------------------------------------


def test_matches_limix_with_s2r_at_boundary(limix_core):
    rng = np.random.default_rng(3)
    n, k = 400, 5
    E = rng.normal(size=(n, k))
    y, F = _simulate(rng, n, E, h=0.0)
    null, gp = _assert_matches_limix(limix_core, y, F, E, W=rng.binomial(2, 0.3, (n, 1)) * E)
    assert null.s2r == 0
    assert gp.covar.Cr.K().item() < 1e-6 * gp.covar.Cn.K().item()


def test_matches_limix_with_large_s2r_share(limix_core):
    rng = np.random.default_rng(4)
    n, k = 400, 5
    E = rng.normal(size=(n, k))
    y, F = _simulate(rng, n, E, h=0.9)
    null, _ = _assert_matches_limix(limix_core, y, F, E, W=rng.binomial(2, 0.3, (n, 1)) * E)
    assert null.s2r * k / (null.s2r * k + null.s2n) > 0.8


def _two_minima_problem():
    """14 samples in 3 groups of very different scale: the REML surface has two minima."""
    rng = np.random.default_rng(520)
    n, k = int(rng.integers(6, 40)), int(rng.integers(2, 6))
    sizes = rng.integers(1, n // 2 + 1, size=k)
    E = np.zeros((sizes.sum(), k))
    E[np.arange(sizes.sum()), np.repeat(np.arange(k), sizes)] = 1
    E = E * np.exp(rng.normal(scale=2, size=k))
    y = (rng.normal() * 3 * E @ rng.normal(size=k) + rng.normal(size=E.shape[0]))[:, None]
    return y, np.ones((E.shape[0], 1)), E


def test_two_reml_minima_finds_the_better_one(limix_core):
    y, F, E = _two_minima_problem()
    null = NullModel2KronSumLR(y, F, E)
    t = np.linspace(-12, 12, 481)
    lml = _grid_lml(null, t)
    local_minima = [i for i in range(1, len(t) - 1) if lml[i] < lml[i - 1] and lml[i] < lml[i + 1]]
    assert len(local_minima) == 2
    assert null.LML <= lml.min() + 1e-10
    # limix-core stops in the worse minimum from both starting values cellink used
    for init in (SKAT_INIT, STRUCTLMM_INIT):
        gp = _fit_limix(limix_core, y, F, E, init)
        assert null.LML < gp.LML() - 0.5


def test_flat_reml_surface_gives_the_same_projection(limix_core):
    """Skat: G = ones and an intercept in F, so P and the REML value don't depend on s2r."""
    rng = np.random.default_rng(5)
    n = 300
    ones = np.ones((n, 1))
    y, F = _simulate(rng, n, ones, h=0.0)
    X = rng.binomial(2, 0.2, (n, 8)).astype(float)
    for init in (SKAT_INIT, STRUCTLMM_INIT):
        null, _ = _assert_matches_limix(limix_core, y, F, ones, W=X, init=init)
    lml = _grid_lml(null, np.linspace(-20, 20, 41))
    assert np.ptp(lml) < 1e-10
    assert null.s2r == 0


def test_matches_limix_with_collinear_covariates(limix_core):
    rng = np.random.default_rng(6)
    n, k = 400, 4
    E = rng.normal(size=(n, k))
    y, F = _simulate(rng, n, E, h=0.5)
    F = np.c_[F, F[:, 1] + 1e-6 * rng.normal(size=n)]
    assert la.cond(F) > 1e6
    W = rng.binomial(2, 0.3, (n, 1)) * E
    # limix-core inverts F^T K^-1 F (condition number 1e12) and loses up to 3e-4 (relative) in
    # its REML value, W^T P W (which isn't even symmetric) and the score, depending on the BLAS
    # (2.5e-4 in the score on CI's Python 3.12); cellink's match a dense computation on the QR
    # factor of F to 1e-8
    null, _ = _assert_matches_limix(limix_core, y, F, E, W, lml_rtol=2e-5, same_rtol=1e-3, fit_rtol=1e-3)
    np.testing.assert_allclose(null.LML, _dense_lml(y, F, E, null.s2r, null.s2n), rtol=1e-10)
    Ki = la.inv(null.s2r * E @ E.T + null.s2n * np.eye(n))
    Q, _ = la.qr(F)
    P = Ki - Ki @ Q @ la.inv(Q.T @ Ki @ Q) @ Q.T @ Ki
    _assert_score_tests_close(lambda X: P @ X, null.P, y, W, rtol=1e-8)


def test_duplicated_covariate_raises_like_limix(limix_core):
    rng = np.random.default_rng(7)
    n, k = 100, 3
    E = rng.normal(size=(n, k))
    y, F = _simulate(rng, n, E, h=0.5)
    F = np.c_[F, F[:, 1]]
    with pytest.raises(la.LinAlgError):
        _fit_limix(limix_core, y, F, E, STRUCTLMM_INIT)
    with pytest.raises(ValueError, match="linearly dependent"):
        NullModel2KronSumLR(y, F, E)


@pytest.mark.parametrize("extra", ["duplicated", "zero"])
def test_matches_limix_with_rank_deficient_environments(limix_core, extra):
    rng = np.random.default_rng(8)
    n, k = 400, 4
    E = rng.normal(size=(n, k))
    E = np.c_[E, E[:, :1]] if extra == "duplicated" else np.c_[E, np.zeros(n)]
    y, F = _simulate(rng, n, E, h=0.5)
    _assert_matches_limix(limix_core, y, F, E, W=rng.binomial(2, 0.3, (n, 1)) * E)


@pytest.mark.parametrize("k", [50, 200])
def test_matches_limix_with_many_environments(limix_core, k):
    rng = np.random.default_rng(9)
    n = 1000
    E = rng.normal(size=(n, k))
    y, F = _simulate(rng, n, E, h=0.5)
    _assert_matches_limix(limix_core, y, F, E, W=rng.binomial(2, 0.3, (n, 1)) * E)


@pytest.mark.parametrize("n", [1_000, 20_000])
@pytest.mark.parametrize("bins_in_F", [True, False])
def test_matches_limix_with_one_hot_bins_and_donor_genotypes(limix_core, n, bins_in_F):
    """As in the OneK1K tutorial: one row per donor and trajectory bin, genotypes repeated per donor."""
    rng = np.random.default_rng(10)
    k = 6
    donors = n // k
    E = np.kron(np.ones((donors, 1)), np.eye(k))
    donor_covariates = np.repeat(rng.normal(size=(donors, 2)), k, axis=0)
    F0 = np.c_[E, donor_covariates] if bins_in_F else np.c_[np.ones(donors * k), donor_covariates]
    for _ in range(3):
        g = np.repeat(rng.binomial(2, rng.uniform(0.05, 0.5), donors), k)[:, None].astype(float)
        y = F0 @ rng.normal(size=F0.shape[1]) + 0.3 * g[:, 0] + 0.5 * E @ rng.normal(size=k)
        y = (y + rng.normal(size=donors * k))[:, None]
        _assert_matches_limix(limix_core, y, np.c_[F0, g], E, W=g * E)


def test_structlmm_and_skat_match_limix_end_to_end(limix_core):
    """StructLMM.interaction_test and _skat_test give limix-core's p-values."""
    rng = np.random.default_rng(18)
    n, k, m = 400, 3, 5
    obs = pd.DataFrame(rng.normal(size=(n, k + 1)), columns=["e1", "e2", "e3", "cov"])
    obs.index = [f"D{i}" for i in range(n)]
    E = obs[["e1", "e2", "e3"]].to_numpy()
    F = np.c_[np.ones(n), obs["cov"]]
    X = rng.binomial(2, 0.3, (n, m)).astype(float)
    y = F @ [0.5, 1.0] + 0.4 * X[:, 0] * E[:, 0] + 0.5 * E @ rng.normal(size=k) + rng.normal(size=n)
    obs["pheno"] = y
    adata = AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"snp{i}" for i in range(m)]))

    p = StructLMM(y="pheno", E="e1 + e2 + e3 - 1", F="cov", data=adata).interaction_test(adata)
    p_limix = []
    for i in range(m):
        g = X[:, [i]]
        gp = _fit_limix(limix_core, y[:, None], np.c_[F, g], E, STRUCTLMM_INIT)
        p_limix.append(_score_test(lambda Z, gp=gp: _P_limix(gp, Z), y[:, None], g * E)[2])
    np.testing.assert_allclose(p, p_limix, rtol=FIT_RTOL)
    assert p[0] < 1e-3

    gp = _fit_limix(limix_core, y[:, None], F, np.ones((n, 1)), SKAT_INIT)
    p_skat_limix = _score_test(lambda Z: _P_limix(gp, Z), y[:, None], X)[2]
    np.testing.assert_allclose(_skat_test(y[:, None], X, F)[0, 0], p_skat_limix, rtol=FIT_RTOL)
