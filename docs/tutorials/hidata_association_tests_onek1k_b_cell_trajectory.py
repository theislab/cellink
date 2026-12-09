# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Tutorial: Association tests on a HiData
#
# `cellink.at.GWAS`, `cellink.at.Skat` and `cellink.at.StructLMM` take a `HiData` or an
# `AnnData` and nothing else. The phenotype, covariates and environments are formula strings
# evaluated against that object, and the variants are whatever the object holds in `G.X`, so
# you choose a region by subsetting the object instead of passing matrices around.
#
# A `HiData` has up to three levels: donors (`G`), subgroups such as samples or cell states
# (`S`), and cells (`C`). `target_level` says which level a model's rows come from:
#
# - `"group"`: one row per donor.
# - `"subgroup"`: one row per subgroup. `crepeat(x)` gives every subgroup the value of its
#   donor, for example the donor's age.
# - `"cell"`: one row per cell. `group_mean(x)`, `group_first(x)`, `group_max(x)` and
#   `group_median(x)` collapse a cell-level variable to one value per donor.
#
# We use real OneK1K data (Yazar et al., *Science*, 2022) to ask one question: does the eQTL
# of *FCRL3* change as B cells mature from naive to memory cells? The study links *FCRL3* to
# multiple sclerosis risk at the 1q23 locus, with naive B cells among the cell types where
# the eQTL explains the risk signal. It also found that 333 of 1,988 B-cell eQTLs it tested
# change along a naive-to-memory trajectory. We build such a trajectory, put one row per
# donor and trajectory bin into the subgroup level, and test the eQTL in each bin with
# `GWAS`, the change across bins with `StructLMM`, and the rare variants of the window in each
# bin with `Skat`.

# %% [markdown]
# ## Load
#
# `get_onek1k()` downloads about 17 GB on first use and needs `PLINK` and `vcf2zarr` on your
# `PATH`. Once the files are cached, loading takes about 7 minutes and 10 GB of RAM. The docs
# build doesn't execute notebooks (`nb_execution_mode = "off"` in `docs/conf.py`), so the
# outputs you see were saved from a local run.
#
# We keep the B cells of the three Azimuth B-cell states.

# %%
import logging
import os
import time
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

from cellink import HiData
from cellink.at import GWAS, Skat, StructLMM, get_model_matrix
from cellink.resources import get_onek1k

logging.getLogger().setLevel(logging.WARNING)  # StructLMM's optimizer logs one line per variant
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

B_STATES = ["B naive", "B intermediate", "B memory"]
STATE_COLORS = {"B naive": "#2f5bea", "B intermediate": "#9a6700", "B memory": "#1a7f4b"}

hd = get_onek1k()
hd = hd[:, :, hd.C.obs["predicted.celltype.l2"].isin(B_STATES).to_numpy(), :].copy()
hd.C.obs["cell_state"] = pd.Categorical(hd.C.obs["predicted.celltype.l2"].astype(str), categories=B_STATES)
hd.C.obs["cell_state"].value_counts(sort=False)

# %% [markdown]
# ## A naive-to-memory trajectory
#
# We compute principal components on the B cells alone. Before choosing the highly variable
# genes we leave out genes that mostly reflect sex, red-cell contamination, stress,
# mitochondrial reads or antibody and receptor rearrangements, so the components describe
# B-cell biology rather than these effects:
#
# - mitochondrial (`MT-`) and HLA (`HLA-`) genes, hemoglobin genes, *MALAT1* and *NEAT1*;
# - immunoglobulin and T-cell receptor segments (biotypes `IG_*` and `TR_*`) and *JCHAIN*;
# - genes on the sex chromosomes that differ between women and men, such as *XIST* and
#   *RPS4Y1*.

# %%
HEMOGLOBIN = ["HBA1", "HBA2", "HBB", "HBD", "HBE1", "HBG1", "HBG2", "HBM", "HBQ1", "HBZ"]
SEX_LINKED = ["XIST", "TSIX", "RPS4Y1", "RPS4Y2", "DDX3Y", "EIF1AY", "KDM5D", "UTY", "ZFY", "USP9Y", "NLGN4Y"]
SEX_LINKED += ["TMSB4Y", "TTTY14", "TTTY15"]


def excluded_genes(var: pd.DataFrame) -> np.ndarray:
    """Genes left out of the highly variable genes, by name and biotype."""
    name = var["feature_name"].astype(str).str.split("_ENSG").str[0].str.upper()
    biotype = var["feature_type"].astype(str)
    return (
        name.str.startswith(("MT-", "HLA-"))
        | name.isin(HEMOGLOBIN + SEX_LINKED + ["MALAT1", "NEAT1", "JCHAIN"])
        | biotype.str.startswith(("IG_", "TR_"))
    ).to_numpy()


B = ad.AnnData(X=hd.C.X.copy(), obs=hd.C.obs[["cell_state"]], var=hd.C.var[["feature_name", "feature_type"]])
sc.pp.normalize_total(B, target_sum=1e4)
sc.pp.log1p(B)
keep = ~excluded_genes(B.var)
hvg = sc.pp.highly_variable_genes(B[:, keep], n_top_genes=2000, flavor="seurat", inplace=False)
B.var["highly_variable"] = False
B.var.loc[B.var_names[keep][hvg["highly_variable"].to_numpy()], "highly_variable"] = True
sc.pp.pca(B, n_comps=30, mask_var="highly_variable")
sc.pp.neighbors(B, n_pcs=20)
sc.tl.umap(B)
print(f"left out {(~keep).sum()} genes; PC1 explains {B.uns['pca']['variance_ratio'][0]:.1%} of the variance")

# %% [markdown]
# The first component separates naive from memory B cells, so we use it as the trajectory,
# oriented to rise from naive to memory cells. *TCL1A*, a naive B-cell marker, should fall
# along it and *CD27*, a memory B-cell marker, should rise. We cut it into six bins with equal
# numbers of cells, as the study did with its trajectory.

# %%
BINS = [f"T{i}" for i in range(1, 7)]
symbol = B.var["feature_name"].astype(str).str.split("_ENSG").str[0]  # some names carry their Ensembl ID
gene_id = pd.Series(B.var_names, index=symbol.to_numpy())


def log_expression(gene: str) -> np.ndarray:
    return np.asarray(B[:, gene_id[gene]].X.todense()).ravel()


trajectory = B.obsm["X_pca"][:, 0].astype(float)
if np.corrcoef(trajectory, log_expression("TCL1A"))[0, 1] > 0:
    trajectory = -trajectory
hd.C.obs["trajectory"] = trajectory
hd.C.obs["traj_bin"] = pd.qcut(trajectory, 6, labels=BINS)

markers = (
    pd.DataFrame({g: log_expression(g) for g in ["TCL1A", "CD27"]}).groupby(hd.C.obs["traj_bin"].to_numpy()).mean()
)
composition = pd.crosstab(hd.C.obs["traj_bin"], hd.C.obs["cell_state"], normalize="index")
pd.concat([markers.add_suffix(" (mean log expression)"), composition.add_suffix(" (fraction)")], axis=1).round(2)

# %%
umap = B.obsm["X_umap"]
show = np.random.default_rng(0).permutation(len(umap))[:60_000]
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
for state, color in STATE_COLORS.items():
    is_state = hd.C.obs["cell_state"].to_numpy()[show] == state
    axes[0].scatter(*umap[show][is_state].T, s=0.3, c=color, label=state, rasterized=True)
axes[0].legend(markerscale=12, frameon=True, fontsize=8, loc="lower left")
axes[0].set_title("Azimuth B-cell state", fontsize=10, loc="left")
points = axes[1].scatter(*umap[show].T, s=0.3, c=trajectory[show], cmap="viridis", rasterized=True)
fig.colorbar(points, ax=axes[1], fraction=0.04, label="trajectory (PC1)")
axes[1].set_title("Naive-to-memory trajectory", fontsize=10, loc="left")
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()

# %% [markdown]
# ## One subgroup per donor and trajectory bin
#
# Cells of the same donor aren't independent, so we test on pseudobulks: one row per donor
# and trajectory bin, keeping rows built from at least 5 cells. The phenotype is *FCRL3*'s log
# counts per million in that row. These rows become the subgroup level `S` of a new
# `HiData`; its cells carry the subgroup they belong to in `sample_id`.
#
# The donor level `G` holds the genotypes within 100 kb of the *FCRL3* transcription start
# site (Ensembl 105, GRCh38), with minor allele frequency at least 5%, together with each
# donor's sex, age and *FCRL3* pseudobulk over all of that donor's B cells. `GWAS` and
# `StructLMM` test these common variants one at a time. The rare variants of the window, with
# minor allele frequency below 5%, go into a second `HiData` with the same subgroups and
# cells, for `Skat`.

# %%
FCRL3 = gene_id["FCRL3"]
MIN_CELLS = 5
WINDOW = 100_000
group_id = hd.group_id

cells = hd.C.obs[[group_id, "traj_bin", "trajectory", "nCount_RNA", "sex", "age"]].copy()
cells[group_id] = cells[group_id].astype(str)
cells["fcrl3_counts"] = np.asarray(hd.C[:, FCRL3].X.sum(axis=1)).ravel()
cells["sample_id"] = cells[group_id] + "_" + cells["traj_bin"].astype(str)


def log_cpm(counts, library):
    return np.log1p(counts / library * 1e6)


samples = cells.groupby("sample_id").agg(
    **{group_id: (group_id, "first")},
    traj_bin=("traj_bin", "first"),
    n_cells=("nCount_RNA", "size"),
    library=("nCount_RNA", "sum"),
    fcrl3_counts=("fcrl3_counts", "sum"),
)
samples = samples[(samples["n_cells"] >= MIN_CELLS) & samples[group_id].isin(hd.G.obs_names)]
samples["traj_bin"] = pd.Categorical(samples["traj_bin"].astype(str), categories=BINS)
samples["FCRL3"] = log_cpm(samples["fcrl3_counts"], samples["library"])

donors = cells.groupby(group_id).agg(
    sex=("sex", "first"), age=("age", "first"), library=("nCount_RNA", "sum"), fcrl3_counts=("fcrl3_counts", "sum")
)
donors = donors.loc[pd.Index(samples[group_id].unique())]
donors["FCRL3_all"] = log_cpm(donors["fcrl3_counts"], donors["library"])

genes = pd.read_csv(
    Path(os.environ.get("CELLINK_DATA", Path.home() / "cellink_data"))
    / "onek1k"
    / "gene_counts_Ensembl_105_phenotype_metadata.tsv.gz",
    sep="\t",
    index_col="gene_id",
)
chrom, tss = str(genes.loc[FCRL3, "chromosome"]), int(genes.loc[FCRL3, "phenotype_pos"])
in_window = ((hd.G.var["chrom"].astype(str) == chrom) & hd.G.var["pos"].between(tss - WINDOW, tss + WINDOW)).to_numpy()
G_window = hd.G[donors.index, in_window]
dosage = G_window.X.compute() if hasattr(G_window.X, "compute") else G_window.X
dosage = np.asarray(dosage, dtype=float)
frequency = dosage.mean(axis=0) / 2
maf = np.minimum(frequency, 1 - frequency)
common, rare = maf >= 0.05, (maf > 0) & (maf < 0.05)
obs = donors[["sex", "age", "FCRL3_all"]]
G = ad.AnnData(X=dosage[:, common], obs=obs, var=G_window.var.iloc[common].copy())
G_rare = ad.AnnData(X=dosage[:, rare], obs=obs, var=G_window.var.iloc[rare].copy())

in_samples = cells["sample_id"].isin(samples.index).to_numpy()
C = ad.AnnData(obs=cells.loc[in_samples, [group_id, "sample_id", "traj_bin"]], obsm={"X_umap": umap[in_samples]})
hd_traj = HiData(
    G=G, S=samples.drop(columns=["library", "fcrl3_counts"]), C=C, group_id=group_id, subgroup_id="sample_id"
)
hd_rare = HiData(G=G_rare, S=hd_traj.S, C=hd_traj.C, group_id=group_id, subgroup_id="sample_id")
print(f"{common.sum()} common and {rare.sum()} rare variants in the window")
hd_traj

# %% [markdown]
# Every model calls `get_model_matrix(data, formula, target_level=...)` on its inputs, and you
# can call it yourself to see what a formula turns into. At the subgroup level, `FCRL3` and
# `traj_bin` come from the subgroup table, and `crepeat(age)` copies each donor's age to that
# donor's subgroups.

# %%
get_model_matrix(hd_traj, "FCRL3 + traj_bin + crepeat(age)", target_level="subgroup").head()

# %% [markdown]
# ## `GWAS`: the lead variant
#
# At the group level the rows are donors. We test every variant in the window against each
# donor's *FCRL3* pseudobulk over all B cells, with sex and age as covariates, and take the
# variant with the smallest p-value. The dosage counts the `a1` allele.

# %%
gwas = GWAS(Y="FCRL3_all", F="sex + age", data=hd_traj, target_level="group")
gwas.test_association(hd_traj)
cis = hd_traj.G.var[["chrom", "pos", "a0", "a1"]].assign(beta=gwas.getBetaSNP().ravel(), p_eqtl=gwas.getPv().ravel())
lead = cis["p_eqtl"].idxmin()
print(f"{len(cis)} variants in the window; lead variant {lead}")
cis.loc[[lead]]

# %% [markdown]
# ## `GWAS`: the eQTL in each trajectory bin
#
# `filter_subgroups` keeps the subgroups of one bin, so every donor has at most one row and
# `GWAS` can run at the subgroup level. Sex and age come from the donor level through
# `crepeat`. `sel(G_var=[lead])` keeps the lead variant as the only variant to test.

# %%
per_bin = []
for b in BINS:
    hd_bin = hd_traj.filter_subgroups(f"traj_bin == '{b}'")
    gwas_bin = GWAS(Y="FCRL3", F="crepeat(sex) + crepeat(age)", data=hd_bin, target_level="subgroup")
    gwas_bin.test_association(hd_bin.sel(G_var=[lead]))
    beta, se, p = (np.ravel(a)[0] for a in (gwas_bin.getBetaSNP(), gwas_bin.getBetaSNPste(), gwas_bin.getPv()))
    per_bin.append({"bin": b, "n_donors": hd_bin.n_groups, "beta": beta, "se": se, "p": p})
per_bin = pd.DataFrame(per_bin).set_index("bin")
per_bin

# %% [markdown]
# The effect of each `a1` allele on *FCRL3* is largest at the naive end of the trajectory and
# shrinks towards the memory end: a line fitted to the six estimates, weighted by their
# standard errors, falls by 0.10 per bin. The same estimate placed on every cell of its bin
# shows where on the UMAP the eQTL is strong.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.25]})
x = np.arange(len(BINS))
axes[0].errorbar(x, per_bin["beta"], yerr=1.96 * per_bin["se"], fmt="o", color="#2f5bea", capsize=3)
axes[0].axhline(0, color="#9aa0ab", lw=1, ls="--")
slope, intercept = np.polyfit(x, per_bin["beta"], 1, w=1 / per_bin["se"])
axes[0].plot(x, intercept + slope * x, color="#2f5bea", lw=1.2, label=f"weighted linear fit, slope {slope:.3f} per bin")
axes[0].legend(frameon=True, fontsize=8)
axes[0].set_xticks(x, BINS)
axes[0].set_xlabel("trajectory bin, naive to memory")
axes[0].set_ylabel(f"effect of each {cis.loc[lead, 'a1']} allele\non FCRL3 log CPM (95% CI)")
cell_effect = hd_traj.C.obs["traj_bin"].map(per_bin["beta"]).astype(float).to_numpy()
umap_traj = hd_traj.C.obsm["X_umap"]
show = np.random.default_rng(0).permutation(len(umap_traj))[:60_000]
points = axes[1].scatter(*umap_traj[show].T, s=0.3, c=cell_effect[show], cmap="viridis", rasterized=True)
fig.colorbar(points, ax=axes[1], fraction=0.04, label="eQTL effect in the cell's bin")
axes[1].set_xticks([])
axes[1].set_yticks([])
fig.tight_layout()

# %% [markdown]
# ## `StructLMM`: does the eQTL change along the trajectory?
#
# The six estimates above are separate tests and don't say whether the differences between
# them are larger than chance. `StructLMM` tests that in one model: it asks whether a
# variant's effect varies with an environment `E`. Here `E` is the one-hot trajectory bin,
# without an intercept, because a constant environment can't change an effect. The bin also
# goes into the covariates `F`, because each bin has its own mean expression and `E` enters
# only as a random effect.
#
# The phenotype has one row per subgroup and the variants one row per donor, so StructLMM
# copies each donor's genotype to that donor's subgroups.

# %%
slmm = StructLMM(
    y="FCRL3", E="traj_bin - 1", F="traj_bin + crepeat(sex) + crepeat(age)", data=hd_traj, target_level="subgroup"
)
p_lead = slmm.interaction_test(hd_traj.sel(G_var=[lead]))[0]
print(f"genotype x trajectory bin at {lead}: p = {p_lead:.2g}")

# %% [markdown]
# StructLMM treats a donor's six rows as independent. To check that this doesn't make the
# test too liberal here, we shuffle the lead variant's genotypes between donors 200 times,
# which keeps each donor's rows together but removes any genotype effect, and test each
# shuffle. About 5% of the p-values should fall below 0.05.

# %%
rng = np.random.default_rng(0)
g = np.asarray(hd_traj.G[:, lead].X).ravel()
shuffled = ad.AnnData(
    X=np.column_stack([rng.permutation(g) for _ in range(200)]),
    obs=hd_traj.G.obs,
    var=pd.DataFrame(index=[f"shuffle_{i}" for i in range(200)]),
)
hd_shuffled = HiData(G=shuffled, S=hd_traj.S, C=hd_traj.C, group_id=group_id, subgroup_id="sample_id")
p_null = slmm.interaction_test(hd_shuffled)
print(f"shuffled genotypes: {np.mean(p_null < 0.05):.1%} of p-values below 0.05, smallest {p_null.min():.2g}")

# %% [markdown]
# 4.5% of the 200 shuffled p-values fell below 0.05, and the smallest was 0.0037, so treating
# a donor's rows as independent didn't make the test too liberal here.
#
# ## A scan of the window, and its speed
#
# `interaction_test` tests every variant in the object, so the whole window is one call.

# %%
start = time.perf_counter()
p_scan = slmm.interaction_test(hd_traj)
seconds = time.perf_counter() - start
cis["p_gxe"] = p_scan
print(f"{len(cis)} variants in {seconds:.1f} s, {seconds / len(cis) * 1000:.0f} ms per variant")

# %%
fig, axes = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True)
mb = cis["pos"] / 1e6
threshold = 0.05 / len(cis)
for ax, column, label in [
    (axes[0], "p_eqtl", "eQTL, all B cells (GWAS)"),
    (axes[1], "p_gxe", "genotype x trajectory (StructLMM)"),
]:
    ax.scatter(mb, -np.log10(cis[column]), s=8, color="#9aa0ab")
    ax.scatter(mb[lead], -np.log10(cis.loc[lead, column]), s=30, color="#2f5bea", label=f"lead variant {lead}")
    ax.axvline(tss / 1e6, color="#c8342b", lw=1, ls="--", label="FCRL3 TSS")
    ax.axhline(-np.log10(threshold), color="#9a6700", lw=1, ls=":", label=f"p = 0.05 / {len(cis)} variants")
    ax.set_ylabel("-log10 p")
    ax.set_title(label, fontsize=10, loc="left")
axes[0].legend(frameon=True, fontsize=8)
axes[1].set_xlabel(f"chromosome {chrom} position (Mb, GRCh38)")
fig.tight_layout()

# %% [markdown]
# The dotted line marks p = 0.05 / 519, a Bonferroni threshold for the 519 variants tested.
# The eQTL is strongest at the *FCRL3* transcription start site, and the lead variant is
# also among the variants whose effect changes most along the trajectory; a few variants just
# downstream of the start site have slightly smaller StructLMM p-values. The study tested its dynamic eQTLs with a linear mixed model per variant, with a
# random intercept per donor and linear and quadratic trajectory terms. A model of that kind in
# `statsmodels` took 2 to 29 s per variant on this data in our runs, while StructLMM took
# 10 ms per variant for the 519 variants above. The mixed model uses the
# repeated rows per donor and the order of the bins, so it can be more powerful; StructLMM is
# the faster choice when you test many variants, genes or environments.

# %% [markdown]
# ## `Skat`: all variants of the window together
#
# `GWAS` tests one variant at a time. `Skat` tests whether a set of variants together
# explains the phenotype. It was designed for rare variants, which are too infrequent to test
# one at a time, so here it tests the 161 rare variants of the window (minor allele frequency
# below 5%) in each trajectory bin. It takes the same inputs as `GWAS`, including the
# covariates `F`. By default each variant is weighted by the Beta(1, 25) density at its minor
# allele frequency, which favours the rarest variants; variants with a minor allele count
# below 10 are summed into one burden. `Skat(a=1, b=1)` gives every variant the same weight.

# %%
for column, skat in [("p_skat", Skat()), ("p_skat_flat", Skat(a=1, b=1))]:
    per_bin[column] = [
        skat.run_test(
            Y="FCRL3",
            F="crepeat(sex) + crepeat(age)",
            data=hd_rare.filter_subgroups(f"traj_bin == '{b}'"),
            target_level="subgroup",
        )
        for b in BINS
    ]
per_bin[["n_donors", "p", "p_skat", "p_skat_flat"]]

# %% [markdown]
# The rare variants are associated with *FCRL3* only at the naive end of the trajectory, in T1
# (p = 0.014) and T2 (p = 0.0014), with either weighting; only T2 passes a correction for the
# 12 tests (0.05 / 12 = 0.0042). The common lead variant alone gives p = 1.5e-15 in T1, so the
# eQTL of *FCRL3* comes mainly from common variants.
