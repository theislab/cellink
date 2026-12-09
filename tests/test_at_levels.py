"""Subgroup level, missing values and variant blocks in the association tests."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from cellink import HiData
from cellink.at.base_model import align_to_index
from cellink.at.gwas import GWAS
from cellink.at.resolver import get_model_matrix
from cellink.at.structlmm import StructLMM


def _three_levels(seed=0, n_donors=30, n_states=3, cells_per_subgroup=2, n_snps=4):
    """Donors (G) with genotypes, donor x state subgroups (S) with a phenotype, and cells (C)."""
    rng = np.random.default_rng(seed)
    donors = pd.Index([f"d{i}" for i in range(n_donors)], name="donor_id")
    X = rng.integers(0, 3, (n_donors, n_snps)).astype(float)
    X[0], X[1] = 0, 2  # every SNP varies
    G = ad.AnnData(
        X=X,
        obs=pd.DataFrame({"age": rng.integers(20, 70, n_donors).astype(float)}, index=donors),
        var=pd.DataFrame(index=[f"snp{j}" for j in range(n_snps)]),
    )
    sub_ids = [f"{d}_s{k}" for d in donors for k in range(n_states)]
    S = ad.AnnData(
        obs=pd.DataFrame(
            {
                "donor_id": np.repeat(donors.to_numpy(), n_states),
                "state": pd.Categorical([f"s{k}" for _ in donors for k in range(n_states)]),
                "expr": rng.standard_normal(len(sub_ids)),
            },
            index=pd.Index(sub_ids, name="sample_id"),
        )
    )
    cell_sub = np.repeat(sub_ids, cells_per_subgroup)
    C = ad.AnnData(
        X=rng.poisson(1.0, (len(cell_sub), 3)).astype(float),
        obs=pd.DataFrame(
            {"sample_id": cell_sub, "donor_id": [s.split("_")[0] for s in cell_sub]},
            index=[f"c{i}" for i in range(len(cell_sub))],
        ),
    )
    return HiData(G=G, S=S, C=C, group_id="donor_id", subgroup_id="sample_id")


def _flat(hd):
    """The same subgroup rows as one AnnData: phenotype and covariates in obs, each donor's genotypes copied."""
    sub = hd.levels["subgroup"]
    rows = hd.G.obs_names.get_indexer(sub.obs["donor_id"].astype(str))
    obs = sub.obs[["state", "expr"]].copy()
    obs["age"] = hd.G.obs["age"].to_numpy()[rows]
    return ad.AnnData(X=np.asarray(hd.G.X)[rows], obs=obs, var=hd.G.var.copy())


def test_subgroup_model_matrix_reads_subgroups_and_repeats_groups():
    hd = _three_levels()
    mm = get_model_matrix(hd, "expr + crepeat(age) - 1", target_level="subgroup")
    sub = hd.levels["subgroup"]
    assert list(mm.index) == list(sub.obs_names)
    np.testing.assert_allclose(mm["expr"], sub.obs["expr"])
    np.testing.assert_allclose(mm["crepeat(age)"], _flat(hd).obs["age"])


def test_subgroup_model_matrix_rejects_group_aggregation():
    hd = _three_levels()
    with pytest.raises(ValueError, match="subgroup-level formula"):
        get_model_matrix(hd, "group_mean(expr)", target_level="subgroup")


def test_subgroup_level_needs_a_subgroup_table():
    hd = _three_levels()
    two_level = HiData(G=hd.G.copy(), C=hd.C.copy(), group_id="donor_id")
    with pytest.raises(ValueError, match="subgroup level"):
        GWAS(Y="age", data=two_level, target_level="subgroup")


def test_structlmm_subgroup_level_matches_copied_genotypes():
    pytest.importorskip("limix_core")
    pytest.importorskip(
        "chiscore", reason="StructLMM p-values need chiscore, install with `conda install -c conda-forge chiscore`"
    )
    hd = _three_levels()
    flat = _flat(hd)
    p_hd = StructLMM(
        y="expr", E="state - 1", F="state + crepeat(age)", data=hd, target_level="subgroup"
    ).interaction_test(hd)
    p_flat = StructLMM(y="expr", E="state - 1", F="state + age", data=flat).interaction_test(flat)
    np.testing.assert_allclose(p_hd, p_flat, rtol=1e-8)


def test_gwas_subgroup_level_with_one_subgroup_per_donor():
    hd = _three_levels(n_states=1)
    flat = _flat(hd)
    g_hd = GWAS(Y="expr", F="crepeat(age)", data=hd, target_level="subgroup")
    g_hd.test_association(hd)
    g_flat = GWAS(Y="expr", F="age", data=flat)
    g_flat.test_association(flat)
    np.testing.assert_allclose(g_hd.getPv(), g_flat.getPv(), rtol=1e-10)


def test_gwas_subgroup_level_rejects_repeated_donors():
    hd = _three_levels(n_states=3)
    gwas = GWAS(Y="expr", F="crepeat(age)", data=hd, target_level="subgroup")
    with pytest.raises(ValueError, match="one row per donor"):
        gwas.test_association(hd)


def test_gwas_blocks_give_the_same_result():
    rng = np.random.default_rng(3)
    A = ad.AnnData(
        X=rng.integers(0, 3, (60, 23)).astype(float),
        obs=pd.DataFrame({"y": rng.standard_normal(60), "age": rng.normal(50, 10, 60)}),
    )
    whole = GWAS(Y="y", F="age", data=A)
    whole.test_association(A)
    blocks = GWAS(Y="y", F="age", data=A, block_size=4)
    blocks.test_association(A)
    np.testing.assert_allclose(blocks.getPv(), whole.getPv(), rtol=1e-12)
    np.testing.assert_allclose(blocks.getBetaSNP(), whole.getBetaSNP(), rtol=1e-12)
    assert blocks.beta_F.shape == whole.beta_F.shape


def _with_missing():
    rng = np.random.default_rng(4)
    obs = pd.DataFrame(
        {
            "y": rng.standard_normal(50),
            "age": rng.normal(50, 10, 50),
            "batch": pd.Categorical(rng.choice(["a", "b"], 50)),
        },
        index=[f"o{i}" for i in range(50)],
    )
    obs.loc["o3", "y"] = np.nan
    obs.loc["o7", "batch"] = np.nan
    return ad.AnnData(X=rng.integers(0, 3, (50, 5)).astype(float), obs=obs)


def test_missing_values_raise_by_default():
    A = _with_missing()
    with pytest.raises(ValueError, match=r"missing values in Y: 1, F: 1 rows"):
        GWAS(Y="y", F="age + batch", data=A)


def test_missing_drop_tests_the_complete_rows():
    A = _with_missing()
    dropped = GWAS(Y="y", F="age + batch", data=A, missing="drop")
    dropped.test_association(A)
    complete = A[~A.obs_names.isin(["o3", "o7"])].copy()
    ref = GWAS(Y="y", F="age + batch", data=complete)
    ref.test_association(complete)
    np.testing.assert_allclose(dropped.getPv(), ref.getPv(), rtol=1e-12)


def test_missing_rejects_unknown_option():
    with pytest.raises(ValueError, match="missing must be"):
        GWAS(Y="y", F="age", data=_with_missing(), missing="ignore")


def test_align_to_index_selects_fitted_rows_by_name():
    values = np.arange(4)[:, None]
    index = pd.Index(["a", "b", "c", "d"])
    np.testing.assert_array_equal(align_to_index(values, index, pd.Index(["c", "a"])).ravel(), [2, 0])
    np.testing.assert_array_equal(align_to_index(values, None, pd.Index(["c"])), values)
    with pytest.raises(ValueError, match="1 of them missing"):
        align_to_index(values, index, pd.Index(["a", "z"]))
