import logging
from typing import Literal

import anndata
import numpy as np
import numpy.linalg as la
import pandas as pd
import scipy
import scipy.stats as st

from cellink._core import HiData
from cellink.at._chi2_mixture import chi2_mixture_sf
from cellink.at.base_model import Missing, align_to_index, dense_variant_matrix, resolve_slots, to_numpy, variant_rows
from cellink.at.utils import (
    ensure_float64_array,
    xgower_factor_,
)


def custom_getattr(name):
    if name in scipy.__dict__:
        return getattr(scipy, name)
    return getattr(np, name)


scipy.__getattr__ = custom_getattr


__all__ = ["Skat"]

logger = logging.getLogger(__name__)


def _skat_test(
    y: np.ndarray,
    X: np.ndarray,
    F: np.ndarray | None = None,
    return_info: bool = False,
) -> tuple[float, dict] | float:
    """
    Performs SKAT test for association between y and X.

    Parameters
    ----------
    y : np.array
        Phenotype data
    X : np.array
        Genotype data
    F : np.array, optional
        Covariates data. If not specified, an intercept is assumed.

    Returns
    -------
    float
        p-value of the SKAT test
    dict
        additional information about the fit of the null model

    Notes
    -----
    This method uses a Gaussian process to fit the null model and compute the skat test statistic.
    """
    try:
        from limix_core.covar import FreeFormCov
        from limix_core.gp import GP2KronSumLR
    except ImportError as e:
        raise ImportError("Skat requires `limix-core`. Install it with:\n\n    pip install limix-core") from e

    # fit exact null model
    E = np.ones([X.shape[0], 1])
    if F is None:
        F = np.ones([X.shape[0], 1])

    # type casting
    y = ensure_float64_array(y)
    X = ensure_float64_array(X)
    F = ensure_float64_array(F)

    gp = GP2KronSumLR(Y=y, Cn=FreeFormCov(1), G=E, F=F, A=np.ones((1, 1)))
    gp.covar.Cr.setCovariance(1e-9 * np.ones((1, 1)))
    gp.covar.Cn.setCovariance(np.ones((1, 1)))
    info_opt = gp.optimize(verbose=False)

    def _P(
        X: np.ndarray,
        gp: np.ndarray,
    ) -> np.ndarray:
        """
        Computes the projection matrix P.

        For mathematical details, see the supplementary method of the paper (Lippert et al. 2014):
        https://doi.org/10.1093/bioinformatics/btu504
        """
        KiX = gp.covar.solve(X)
        FtKiX = gp.mean.W.T.dot(KiX)
        Areml_inv = la.inv(gp.mean.W.T.dot(gp.covar.solve(gp.mean.W)))
        KiFAiFtKiX = gp.covar.solve(gp.mean.W.dot(Areml_inv.dot(FtKiX)))
        out = KiX - KiFAiFtKiX
        return out

    # make interaction test
    PY = _P(y, gp)
    # score statistics
    XPY = X.T.dot(PY)
    Q = (XPY**2).sum()

    # eigenvalues
    PX = _P(X, gp)
    Lambda = X.T.dot(PX)
    lambdas = la.eigvalsh(Lambda)
    pv = chi2_mixture_sf(Q, lambdas)
    if return_info:
        return np.array([[pv]]), info_opt
    return np.array([[pv]])


class Skat:
    """SKAT test for association between Y and X."""

    def __init__(self, a: int = 1, b: int = 25, min_threshold: int = 10, max_threshold: int = 5000) -> None:
        """
        SKAT test for association between Y and X.

        Parameters
        ----------
        a : float (default=1)
            Parameter alpha of Beta distribution
        b : float  (default=25)
            Parameter beta of Beta distribution
        min_threshold : int (default=10)
            Minimum number of variants to perform the test
        max_threshold : int (default=5000)
            Maximum number of variants to perform the test
        Values for a, b are chosen accordingly to the SKAT original paper (https://doi.org/10.1016/j.ajhg.2011.05.029)
        While values for min_threshold and max_threshold follow Clarke,Holthamp et al. (https://doi.org/10.1038/s41588-024-01919-z)
        """
        assert a > 0, "Parameter alpha of Beta distribution must be > 0"
        assert b > 0, "Parameter beta of Beta distribution must be > 0"
        self.a = a
        self.b = b
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold

    def run_test(
        self,
        Y: str = None,
        F: str | None = None,
        *,
        data: HiData | anndata.AnnData,
        target_level: Literal["group", "subgroup"] | None = None,
        missing: Missing = "raise",
    ) -> float:
        """Run the SKAT test for association between `Y` and the variants in `data`.

        The variant set is `data.G.X` for a `HiData` and `data.X` for an
        `AnnData`; subset the object beforehand to test a region.

        Parameters
        ----------
        Y : str
            Phenotype: a formula string or bare column name resolved against `data`.
        F : str, optional
            Covariates, resolved against `data` with an intercept column kept.
            If omitted, an intercept-only null model is used.
        data : HiData or AnnData
            Container `Y`/`F` are resolved against, and the source of the variants.
        target_level : {"group", "subgroup"}, optional
            Level `Y`/`F` are resolved at. Defaults to "group" for a `HiData`,
            since SKAT's variants are group-level. ``"subgroup"`` needs at most one
            subgroup per group.
        missing : {"raise", "drop"}, optional
            What to do with rows that have a missing value in `Y` or `F`: raise an
            error (default) or leave them out.

        Returns
        -------
        float
            The SKAT p-value; NaN if no variant reaches `min_threshold` minor alleles or
            more than `max_threshold` variants remain.
        """
        assert isinstance(data, anndata.AnnData | HiData), "data must be an anndata.AnnData or a HiData"
        assert isinstance(Y, str), "Y must be a string"

        # Skat's variants are always group-level; default to that for a HiData
        # rather than requiring every caller to pass target_level explicitly.
        if isinstance(data, HiData) and target_level is None:
            target_level = "group"

        if isinstance(data, HiData) and target_level == "cell":
            raise ValueError(
                "Skat's variants are one row per donor; aggregate a cell-level phenotype to the "
                'donors (Y="group_mean(<gene>)", target_level="group") instead.'
            )
        slots = resolve_slots(data, {"Y": (Y, False), "F": (F, True)}, target_level=target_level, missing=missing)
        Y_df = slots["Y"]
        Y_arr = to_numpy(Y_df)
        F_arr = np.ones((Y_arr.shape[0], 1)) if F is None else to_numpy(slots["F"])
        F_arr = ensure_float64_array(F_arr)

        X_arr = dense_variant_matrix(data)
        rows, row_index = variant_rows(data, target_level)
        if rows is not None:
            if pd.Index(rows).has_duplicates:
                raise ValueError("Skat needs one row per donor, but some donors have several subgroup rows.")
            X_arr = X_arr[rows]
        X_arr = align_to_index(X_arr, row_index, None if Y_df.attrs.get("has_dummy_index", False) else Y_df.index)
        return float(np.ravel(self._run_test(Y_arr, X_arr, F_arr))[0])

    def _run_test(
        self,
        Y: np.ndarray,
        X: np.ndarray,
        F: np.ndarray,
    ) -> float:
        """
        Method to perform SKAT test.

        Variants with a Minor Allele Count (MAC) < 10 are collapsed together.
        If the number of variants is < 10, it returns NaN.
        It also returns NaN if the number of variants is > 5000.
        Same approach as Clarke,Holtkamp, et al. (https://doi.org/10.1038/s41588-024-01919-z)

        Parameters
        ----------
        Y : np.array
            Phenotype data
        F : np.array
            Covariates data
        X : np.array
            Genotype data

        Returns
        -------
        float
            p-value of the SKAT test
        """
        # count the minor allele, so the MAC threshold, the collapsed burden and the
        # Beta(MAF) weights don't depend on which allele the dosage happens to count
        X = np.where(X.mean(0) > 1.0, 2.0 - X, X)
        Ilow = X.sum(0) < self.min_threshold

        if (~Ilow).sum() == 0:
            logger.warning(f"No variants with MAC > {self.min_threshold}. Returning NaN.")
            return np.nan
        else:
            _xlow = X[:, Ilow].sum(1)[:, None]

            if np.all(_xlow == 0):
                logger.info(f"There are no variants with a MAC < {self.min_threshold}; nothing to collapse.")
                _Xskat = X[:, ~Ilow]
                maf = 0.5 * _Xskat.mean(0)
            else:
                _Xskat = np.concatenate([X[:, ~Ilow], _xlow], axis=1)
                maf = 0.5 * _Xskat.mean(0)
                maf[-1] = 0.5 * X[:, Ilow].mean()

            if _Xskat.shape[1] > self.max_threshold:
                logger.warning(f"Number of variants > {self.max_threshold}. Returning NaN.")
                return np.nan
            else:
                _weights = st.beta.pdf(maf, self.a, self.b)
                _Xskat = (_Xskat - _Xskat.mean(0)) * np.sqrt(_weights)
                _Xskat = _Xskat / xgower_factor_(_Xskat)
        return _skat_test(Y, _Xskat, F)
