from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")  # as in CI (MPLBACKEND=agg): a plot test must not open a window and wait for it to close

import numpy as np
import pandas as pd
import pytest
import scipy

from cellink._core.dummy_data import DUMMY_COVARIATES, sim_adata, sim_gdata


@pytest.fixture
def dummy_covariates():
    return DUMMY_COVARIATES


@pytest.fixture
def adata():
    return sim_adata()


@pytest.fixture
def gdata(adata):
    return sim_gdata(adata=adata)


@pytest.fixture
def pickled_parquet(monkeypatch):
    """Make ``pd.read_parquet`` read pickles, so parquet-reading code can be tested without pyarrow.

    Tests using this fixture write their inputs with ``DataFrame.to_pickle`` to the
    ``.parquet`` path the code under test expects.
    """

    def _read_pickle(path, columns=None):
        df = pd.read_pickle(path)
        return df if columns is None else df[columns]

    monkeypatch.setattr(pd, "read_parquet", _read_pickle)


# NumPy functions that limix-core 1.0.2 calls under their old scipy.* names, which SciPy removed.
LIMIX_CORE_SCIPY_ALIASES = (
    "any arange around array concatenate cov diag diagonal dot exp eye inf isfinite isnan ix_ kron linspace log nan "
    "newaxis ones random reshape sin sort sqrt sum tensordot tile trace tril_indices where zeros zeros_like"
).split()


@pytest.fixture
def limix_core(monkeypatch):
    """limix-core's `GP2KronSumLR` and `FreeFormCov`, to compare cellink's null model with.

    limix-core is in the `test` extra only. While the test runs, SciPy gets the NumPy
    aliases limix-core calls; cellink's own code never patches SciPy.
    """
    pytest.importorskip("limix_core", reason="the comparison with limix-core needs the test extra")
    for name in LIMIX_CORE_SCIPY_ALIASES:
        monkeypatch.setattr(scipy, name, getattr(np, name), raising=False)
    from limix_core.covar import FreeFormCov
    from limix_core.gp import GP2KronSumLR

    return SimpleNamespace(FreeFormCov=FreeFormCov, GP2KronSumLR=GP2KronSumLR)
