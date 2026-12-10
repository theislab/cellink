import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix

pytest.importorskip("torch", reason="gene-block tests exercise the seismic torch backend")

from cellink.tl.external import _seismic_torch as seismic


@pytest.fixture
def seismic_inputs(tmp_path):
    rng = np.random.default_rng(42)
    genes = pd.Index([f"g{i}" for i in rng.permutation(217)])
    counts = csr_matrix(rng.poisson(1.0, size=(31, len(genes))).astype(np.float32))
    obs = pd.DataFrame({"type": rng.choice(["B", "A", "C"], size=31)}, index=[f"c{i}" for i in rng.permutation(31)])
    adata = AnnData(counts, obs=obs, var=pd.DataFrame(index=genes))
    path = tmp_path / "magma.tsv"
    pd.DataFrame({"GENE": genes[:4:-1], "ZSTAT": rng.normal(size=len(genes) - 5)}).to_csv(path, sep="\t", index=False)
    return adata, path


@pytest.mark.parametrize("size", [1, 64, 217, 300])
def test_gene_blocks_match_default(seismic_inputs, size, monkeypatch):
    adata, path = seismic_inputs
    calls = []
    score = seismic._score_expression

    def record(block, mask):
        assert block.obs_names.equals(adata.obs_names)
        result = score(block, mask)
        calls.append((block.var_names.tolist(), result.numpy().copy()))
        return result

    monkeypatch.setattr(seismic, "_score_expression", record)
    opts = {"min_genes": 1, "min_cells": 1, "save_results": False}
    default = seismic.run_seismic_torch(adata, path, "type", **opts)
    ((names, expected),) = calls
    assert names == adata.var_names.tolist()
    calls.clear()

    actual = seismic.run_seismic_torch(adata, path, "type", gene_block_size=size, **opts)
    assert [g for block, _ in calls for g in block] == names
    assert max(len(block) for block, _ in calls) <= size
    np.testing.assert_allclose(np.concatenate([s for _, s in calls]), expected, rtol=1e-6, atol=1e-7)
    pd.testing.assert_frame_equal(actual, default, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("size", [0, -1, 1.5, True, "512"])
def test_invalid_gene_block_size(seismic_inputs, size):
    adata, path = seismic_inputs
    with pytest.raises(ValueError, match="gene_block_size must be a positive integer"):
        seismic.run_seismic_torch(adata, path, "type", gene_block_size=size)
