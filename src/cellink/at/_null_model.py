"""REML fit of the one-trait null model used by `Skat` and `StructLMM`.

The model is::

    y ~ N(F b, s2r G G^T + s2n I)

with phenotype ``y`` (n x 1), covariates ``F`` (n x p) and a low-rank design ``G``
(n x k), the environments ``E`` in `StructLMM` and a column of ones in `Skat`. The tests
only need two things from the fitted model: ``solve(X)``, which is ``K^-1 X``, and the
REML projection ``P = K^-1 - K^-1 F (F^T K^-1 F)^-1 F^T K^-1``.

This code is derived from limix-core 1.0.2 (https://github.com/limix/limix-core,
Apache License 2.0; Copyright 2013-2017 Christoph Lippert, Danilo Horta, Oliver Stegle,
Francesco Paolo Casale). The model,
the names (``Cr`` and ``Cn`` are ``s2r`` and ``s2n`` here, ``Areml``, ``LML``) and the
low-rank solve through the SVD of ``G`` and the Woodbury identity follow
``limix_core.gp.GP2KronSumLR`` and ``limix_core.covar.Cov2KronSumLR``. Changes:

- one trait only, so ``Cr`` and ``Cn`` are scalars;
- REML is profiled over the noise variance ``s2n``, which has a closed form for a
  given ratio ``delta = s2r / s2n``, so the fit is a 1-D search over ``log(delta)``
  instead of L-BFGS on both variances;
- the search evaluates a grid over ``log(delta)`` in [-20, 20] and refines around the
  best grid point, so a REML surface with two minima doesn't trap it; ``delta = 0``
  (no low-rank variance) is always a candidate;
- every n-sized product is computed once per fit; the search works on k x p matrices;
- the covariates enter through the QR factor of ``F``, which keeps ``P`` and ``LML``
  accurate for nearly collinear covariates (limix-core inverts ``F^T K^-1 F``), and
  linearly dependent covariates raise a ``ValueError`` (limix-core raises a
  ``LinAlgError`` from its Cholesky factorization).

``LML`` is the negative restricted log-likelihood without the ``n log(2 pi) / 2`` term, as
in limix-core, so the two can be compared directly.
"""

from __future__ import annotations

import numpy as np
import numpy.linalg as la
import scipy.linalg
from scipy.optimize import minimize_scalar

__all__ = ["NullModel2KronSumLR", "svd_reduce"]

_LOG_DELTA_GRID = np.linspace(-20.0, 20.0, 81)


def svd_reduce(G: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """Return ``U`` and ``S`` with ``G G^T = U diag(S) U^T``, dropping directions G doesn't span.

    As in ``limix_core.util.svd_utils.svd_reduce``, singular values below `tol` are
    dropped, so ``G`` may have duplicated or zero columns. ``S`` holds the squared
    singular values.
    """
    U, s, _ = la.svd(G, full_matrices=False)
    keep = s >= tol
    return U[:, keep], s[keep] ** 2


class NullModel2KronSumLR:
    """REML fit of ``y ~ N(F b, s2r G G^T + s2n I)``.

    Parameters
    ----------
    Y
        Phenotype, shape (n, 1).
    F
        Covariates, shape (n, p), with linearly independent columns.
    G
        Low-rank design, shape (n, k). Leave out and pass `US` instead to reuse the SVD of
        the same ``G`` across fits.
    US
        ``svd_reduce(G)``.

    Attributes
    ----------
    s2r, s2n
        REML estimates of the low-rank and noise variances (``Cr`` and ``Cn`` in limix-core).
    delta
        ``s2r / s2n``.
    LML
        Negative restricted log-likelihood at the estimates, without ``n log(2 pi) / 2``.
    W
        The covariates ``F`` (``gp.mean.W`` in limix-core).
    """

    def __init__(
        self,
        Y: np.ndarray,
        F: np.ndarray,
        G: np.ndarray | None = None,
        *,
        US: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        Y = np.asarray(Y, dtype=float).reshape(-1, 1)
        F = np.asarray(F, dtype=float)
        self.U, self.S = svd_reduce(G) if US is None else US
        self.W = F
        self.n, self.p = F.shape
        # Work with the orthonormal Q of F = Q R: P depends only on the span of F, and LML changes
        # by log|det R|. This keeps both accurate for nearly collinear covariates.
        self._Q, R = scipy.linalg.qr(F, mode="economic", check_finite=False)
        r = np.abs(np.diag(R))
        if r.min() <= max(self.n, self.p) * np.finfo(float).eps * r.max():
            raise ValueError(
                "The covariates have linearly dependent columns, for example a duplicated column or a "
                "variant that is constant or equals a covariate. Remove the redundant columns."
            )
        self._logdetR = np.log(r).sum()
        # n-sized products, computed once; the search below works on k x p matrices only.
        # s2n K^-1 = (I - U U^T) + U D U^T with D = 1 / (1 + delta S), as Cov2KronSumLR.D() in
        # limix-core; the residuals of Q and y after U are computed directly, without cancellation.
        self._UQ, self._Uy = self.U.T @ self._Q, self.U.T @ Y
        RQ, Ry = self._Q - self.U @ self._UQ, Y - self.U @ self._Uy
        self._QRQ, self._QRy, self._yRy = RQ.T @ RQ, RQ.T @ Ry, (Ry.T @ Ry).item()
        self._fit()
        self._KiQ = self.solve(self._Q)
        self._AremlQ = self._Q.T @ self._KiQ
        self.Areml = R.T @ self._AremlQ @ R  # F^T K^-1 F

    def _D(self, delta):
        """``1 / (1 + delta S)``, one row per value of `delta`."""
        return 1.0 / (1.0 + np.multiply.outer(delta, self.S))

    def _profile(self, log_delta):
        """Return ``LML`` and the REML ``s2n`` for ``delta = s2r / s2n = exp(log_delta)``.

        `log_delta` may be an array, so a whole grid is evaluated in one call.
        """
        delta = np.exp(np.atleast_1d(log_delta))
        D = self._D(delta)[:, :, None]  # (m, k, 1)
        A = self._QRQ + self._UQ.T @ (D * self._UQ)  # Q^T (s2n K^-1) Q, (m, p, p)
        c = self._QRy + self._UQ.T @ (D * self._Uy)  # Q^T (s2n K^-1) y, (m, p, 1)
        yKy = self._yRy + (D[:, :, 0] * self._Uy[:, 0] ** 2).sum(1)  # y^T (s2n K^-1) y
        dof = self.n - self.p
        s2n = (yKy - (c * la.solve(A, c)).sum((1, 2))) / dof
        logdetA = la.slogdet(A)[1] + 2 * self._logdetR  # log det F^T (s2n K^-1) F
        lml = 0.5 * (dof * np.log(s2n) + np.log1p(np.multiply.outer(delta, self.S)).sum(1) + logdetA + dof)
        if np.ndim(log_delta) == 0:
            return lml.item(), s2n.item()
        return lml, s2n

    def _fit(self) -> None:
        def lml(t: float) -> float:
            return self._profile(t)[0]

        grid = self._profile(_LOG_DELTA_GRID)[0]
        i = int(np.argmin(grid))
        lo, hi = _LOG_DELTA_GRID[max(i - 1, 0)], _LOG_DELTA_GRID[min(i + 1, len(grid) - 1)]
        res = minimize_scalar(lml, bounds=(lo, hi), method="bounded", options={"xatol": 1e-8})
        log_delta, best = (res.x, res.fun) if res.fun < grid[i] else (_LOG_DELTA_GRID[i], grid[i])
        # Prefer s2r = 0 when it is as good. With an intercept in F and G = ones (Skat), P doesn't
        # depend on s2r and the REML surface is flat.
        if lml(-np.inf) <= best + 1e-8:
            log_delta = -np.inf
        self.LML, self.s2n = self._profile(log_delta)
        self.delta = float(np.exp(log_delta))
        self.s2r = self.delta * self.s2n

    def solve(self, X: np.ndarray) -> np.ndarray:
        """Return ``K^-1 X`` with ``K = s2r G G^T + s2n I`` (Woodbury identity on the SVD of ``G``)."""
        UX = self.U.T @ X
        return (X - self.U @ UX + self.U @ (self._D(self.delta)[:, None] * UX)) / self.s2n

    def P(self, X: np.ndarray) -> np.ndarray:
        """Return ``P X``, with the REML projection ``P = K^-1 - K^-1 F Areml^-1 F^T K^-1``.

        For the mathematical details see the supplementary methods of Lippert et al. (2014),
        https://doi.org/10.1093/bioinformatics/btu504.
        """
        KiX = self.solve(X)
        return KiX - self._KiQ @ la.solve(self._AremlQ, self._KiQ.T @ X)

    @property
    def info(self) -> dict:
        """The fitted variances and the REML value."""
        return {"s2r": self.s2r, "s2n": self.s2n, "LML": self.LML}
