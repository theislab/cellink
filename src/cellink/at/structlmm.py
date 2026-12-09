from __future__ import annotations

from typing import TYPE_CHECKING

import anndata
import numpy as np
import scipy.linalg as la
from tqdm import tqdm

from cellink._core import HiData
from cellink.at._chi2_mixture import chi2_mixture_sf
from cellink.at.base_model import (
    Level,
    Missing,
    align_to_index,
    dense_variant_matrix,
    resolve_slots,
    to_numpy,
    variant_rows,
)
from cellink.at.utils import compute_eigenvals, ensure_float64_array

if TYPE_CHECKING:
    from limix_core.gp import GP2KronSumLR

__all__ = ["StructLMM"]


class StructLMM:
    """Faster version of StructLMM."""

    def __init__(
        self,
        y: str,
        E: str,
        F: str | None = None,
        verbose: bool = False,
        *,
        data: HiData | anndata.AnnData,
        target_level: Level | None = None,
        missing: Missing = "raise",
    ) -> None:
        """Initialize the StructLMM class.

        Parameters
        ----------
        y : str
            Phenotype: a formula string or bare column name resolved against `data`.
        E : str
            Environment (context) design, resolved against `data` as an
            ``(n_samples, n_environments)`` matrix -- not a covariance. A one-hot of a
            cell state is ``"cell_state - 1"``; per-donor cell-type proportions are
            ``"group_mean(celltype) - 1"``. No intercept column is added, since a constant
            environment carries no interaction.
        F : str, optional
            Covariates, resolved against `data` with an intercept column kept. If
            omitted, an intercept-only mean model is used.
        verbose: bool, optional
            Show a progress bar over variants.
        data : HiData or AnnData
            Container `y`/`E`/`F` are resolved against.
        target_level : {"group", "subgroup", "cell"}, optional
            Level to resolve at. Required for a `HiData`: unlike GWAS and Skat, a
            GxE model is meaningful at every level (a group-level `E`, or one row per
            subgroup or cell, such as a cell state), so there is no sensible default
            to pick for you. At the subgroup and cell levels each donor's genotype is
            copied to its rows, which StructLMM treats as independent.
        missing : {"raise", "drop"}, optional
            What to do with rows that have a missing value in `y`, `E` or `F`: raise
            an error (default) or leave them out.
        """
        assert isinstance(data, anndata.AnnData | HiData), "data must be an anndata.AnnData or a HiData"
        assert isinstance(y, str), "y must be a string"
        assert isinstance(E, str), "E must be a string"

        slots = resolve_slots(
            data, {"y": (y, False), "E": (E, False), "F": (F, True)}, target_level=target_level, missing=missing
        )
        y_df = slots["y"]
        self._obs_index = None if y_df.attrs.get("has_dummy_index", False) else y_df.index
        y = to_numpy(y_df)
        E = to_numpy(slots["E"])
        F = np.ones((y.shape[0], 1)) if F is None else to_numpy(slots["F"])

        # type casting
        y = ensure_float64_array(y)
        E = ensure_float64_array(E)
        F = ensure_float64_array(F)

        assert (
            y.shape[0] == E.shape[0] == F.shape[0]
        ), f"y, E and F must have the same number of rows, got {y.shape[0]}, {E.shape[0]}, {F.shape[0]}"

        self.y = y
        self.E = E
        self.F = F

        self._data = data
        self._target_level = target_level
        self.verbose = verbose

    def _variants(self, data: HiData | anndata.AnnData) -> np.ndarray:
        """Pull the variant matrix out of `data`, aligned with the rows of `y`."""
        G = dense_variant_matrix(data)
        rows, row_index = variant_rows(data, self._target_level)
        if rows is not None:
            G = G[rows]
        G = align_to_index(G, row_index, self._obs_index)
        if G.shape[0] != self.y.shape[0]:
            raise ValueError(f"variants have {G.shape[0]} rows but y has {self.y.shape[0]}")
        return G

    def interaction_test(self, data: HiData | anndata.AnnData) -> np.ndarray:
        """Test the genotype x environment interaction for every variant in `data`.

        The variant set is `data.G.X` for a `HiData` and `data.X` for an `AnnData`;
        subset the object beforehand to test a region. When the phenotype has one row
        per subgroup or cell and the variants one row per donor, each donor's genotype
        is copied to that donor's rows. Every variant gets its own exact score test,
        with the null model refitted with the variant's main effect.

        Parameters
        ----------
        data : HiData or AnnData
            Source of the variants to test.
        """
        # Validate and align the variants first, so bad input is rejected even
        # without the optional limix-core backend.
        G = self._variants(data)

        try:
            from limix_core.covar import FreeFormCov  # noqa: F401
            from limix_core.gp import GP2KronSumLR  # noqa: F401
        except ImportError as e:
            raise ImportError("StructLMM requires `limix-core`. Install it with:\n\n    pip install limix-core") from e

        iterator = range(G.shape[1])
        if self.verbose:
            iterator = tqdm(iterator, desc="StructLMM")
        self.pvs = np.array([self.single_interaction_test(G[:, [i]]) for i in iterator])
        return self.pvs

    def _P(
        self,
        X: np.ndarray,
        gp: GP2KronSumLR,
    ) -> np.ndarray:
        """
        Compute the projection of X onto the null space of the mean model.

        Parameters
        ----------
        X : np.ndarray
            Input data to project.
        gp : GP2KronSumLR
            Gaussian process model.
        """
        # type casting
        X = ensure_float64_array(X)

        KiX = gp.covar.solve(X)
        FtKiX = gp.mean.W.T.dot(KiX)
        Areml_inv = la.inv(gp.mean.W.T.dot(gp.covar.solve(gp.mean.W)))
        KiFAiFtKiX = gp.covar.solve(gp.mean.W.dot(Areml_inv.dot(FtKiX)))
        #    KiFAiFtKiX = gp.covar.solve(gp.mean.W.dot(gp.Areml.solve(FtKiX)))
        out = KiX - KiFAiFtKiX
        return out

    def single_interaction_test(
        self,
        g: np.ndarray,
    ) -> np.ndarray:
        """Single interaction test.

        Parameters
        ----------
        g : np.ndarray
            Genotype data for a single variant.
        """
        try:
            from limix_core.covar import FreeFormCov
            from limix_core.gp import GP2KronSumLR
        except ImportError as e:
            raise ImportError("StructLMM requires `limix-core`. Install it with:\n\n    pip install limix-core") from e

        # type casting
        g = ensure_float64_array(g)

        # fit exact null model
        F1 = np.concatenate([self.F, g], 1)
        gp = GP2KronSumLR(Y=self.y, Cn=FreeFormCov(1), G=self.E, F=F1, A=np.ones((1, 1)))
        gp.covar.Cr.setCovariance(0.5 * np.ones((1, 1)))
        gp.covar.Cn.setCovariance(0.5 * np.ones((1, 1)))
        self.info_opt = gp.optimize(verbose=False)

        # make interaction test
        PY = self._P(self.y, gp)

        # score statistics
        W = g * self.E
        WPY = W.T.dot(PY)
        Q = (WPY**2).sum()

        # eigenvalues
        PW = self._P(W, gp)
        Lambda = W.T.dot(PW)
        lambdas = compute_eigenvals(Lambda)
        return chi2_mixture_sf(Q, lambdas)
