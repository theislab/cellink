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
# # Resolving association-test inputs from a `HiData`
#
# `cellink.at.GWAS`, `cellink.at.Skat` and `cellink.at.StructLMM` take a `HiData` or an
# `AnnData` and nothing else. Phenotype, covariates and environments are formula strings
# evaluated against that object, and the variants are whatever the object holds, so you pick
# a region by subsetting instead of passing a matrix around.
#
# Two families of functions move values between the donor and cell levels:
#
# - `crepeat(x)` copies a donor-level value to each of that donor's rows.
# - `group_mean(x)`, `group_first(x)`, `group_max(x)` and `group_median(x)` collapse a
#   cell-level variable to one value per donor.
#
# We use them on real OneK1K data (Yazar et al., *Science* 376, eabf3041, 2022) to ask one
# question: does the *BLK* eQTL at rs2736336 change as B cells mature? The study reports it as
# one of the strongest B-cell eQTLs, in memory B cells in particular.

# %% [markdown]
# ## Load
#
# `get_onek1k()` downloads about 17 GB on first use and needs `PLINK` and `vcf2zarr` on your
# `PATH`. Once the files are cached, loading takes about 7 minutes and 10 GB of RAM. The docs
# build doesn't execute notebooks (`nb_execution_mode = "off"` in `docs/conf.py`), so the
# outputs you see were saved from a local run.
#
# We keep the three B-cell states from the Azimuth annotation, in maturation order. Treating
# them as ordered stages is a simple stand-in for the study's B-cell trajectory.

# %%
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cellink import HiData
from cellink.at import GWAS, StructLMM, get_model_matrix
from cellink.resources import get_onek1k

B_STATES = ["B naive", "B intermediate", "B memory"]
STATE_COLORS = ["#9ec5f0", "#4f94e0", "#1d5fa8"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

dd = get_onek1k()
dd = dd[:, :, dd.C.obs["predicted.celltype.l2"].isin(B_STATES).to_numpy(), :].copy()
dd.C.obs["cell_state"] = pd.Categorical(
    dd.C.obs["predicted.celltype.l2"].astype(str), categories=B_STATES, ordered=True
)
dd.C.obs["cell_state"].value_counts(sort=False)

# %% [markdown]
# ## The variant
#
# The OneK1K genotypes are on GRCh38, and the variant names hold positions rather than rsIDs,
# so we look rs2736336 up by its GRCh38 position. The dosage in `.X` counts the `a1` allele,
# here `T`. The raw variant name starts with a digit, so we copy the dosage to a
# formula-safe column.

# %%
var = dd.G.var
snp = var.index[(var["chrom"].astype(str) == "8") & (var["pos"] == 11_484_361)]  # rs2736336
assert len(snp) == 1, f"expected one variant at 8:11484361 (GRCh38), found {len(snp)}"

dd.G.obs["rs2736336"] = ad.utils.asarray(dd.G[:, snp[0]].X).ravel().astype(float)
var.loc[snp, ["chrom", "pos", "a0", "a1"]]

# %% [markdown]
# ## The resolver on its own
#
# Every model's `data=` path calls `get_model_matrix(data, formula, target_level=...)`, and you
# can call it yourself to see what a formula turns into. `crepeat` copies each donor's
# genotype to all of that donor's cells, so it can be crossed with the cell state. Without it
# you'd have to tile the genotype yourself and keep it in sync with every cell filter.

# %%
get_model_matrix(dd, "crepeat(rs2736336) * cell_state", target_level="cell").head()

# %% [markdown]
# ## One row per donor and B state
#
# Cells from the same donor aren't independent, so we test on a pseudobulk: one row per donor
# and state, keeping pairs with at least 5 cells. The phenotype is *BLK*'s log counts per
# million in that row.
#
# The rows go into a new `HiData`: the pseudobulk table is its cell level, and the variant is
# its donor level. Because the rows still carry `donor_id`, `crepeat` and `group_mean` work
# on it exactly as they do on cells.

# %%
BLK = "ENSG00000136573"
MIN_CELLS = 5

cells = dd.C.obs[[dd.group_id, "cell_state", "nCount_RNA", "sex", "age"]].copy()
cells["blk_counts"] = ad.utils.asarray(dd.C[:, BLK].X).ravel()
pb = (
    cells.groupby([dd.group_id, "cell_state"], observed=True)
    .agg(
        n_cells=("blk_counts", "size"),
        blk_counts=("blk_counts", "sum"),
        library=("nCount_RNA", "sum"),
        sex=("sex", "first"),
        age=("age", "first"),
    )
    .reset_index()
)
pb = pb[pb["n_cells"] >= MIN_CELLS]
pb["BLK"] = np.log1p(pb["blk_counts"] / pb["library"] * 1e6)
pb[dd.group_id] = pb[dd.group_id].astype(str)
pb.index = pb[dd.group_id] + "|" + pb["cell_state"].astype(str)

donors = pd.Index(pb[dd.group_id].unique())
G = dd.G[donors, snp].copy()
G = ad.AnnData(X=ad.utils.asarray(G.X).astype(float), obs=G.obs, var=G.var)
hd_pb = HiData(G=G, C=ad.AnnData(obs=pb.drop(columns=["blk_counts", "library"])), group_id=dd.group_id)
hd_pb

# %% [markdown]
# Here is the data before any test: *BLK* by rs2736336 dosage, one panel per state. The
# genotype comes from the donor level, copied to each row with `crepeat`.

# %%
dosage = get_model_matrix(hd_pb, "crepeat(rs2736336) - 1", target_level="cell").iloc[:, 0].round().astype(int)

fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, state, color in zip(axes, B_STATES, STATE_COLORS, strict=True):
    in_state = (hd_pb.C.obs["cell_state"] == state).to_numpy()
    groups = [hd_pb.C.obs.loc[in_state & (dosage == k).to_numpy(), "BLK"].to_numpy() for k in (0, 1, 2)]
    parts = ax.violinplot(groups, positions=[0, 1, 2], showextrema=False, widths=0.8)
    for body in parts["bodies"]:
        body.set_facecolor(color)
        body.set_alpha(0.45)
    ax.plot([0, 1, 2], [grp.mean() for grp in groups], "o-", color="#1b1b1b", lw=1.5, ms=5)
    ax.set_xticks([0, 1, 2], ["GG", "GT", "TT"])
    ax.set_title(state, fontsize=10)
    ax.set_xlabel("rs2736336")
axes[0].set_ylabel("BLK, log CPM")
fig.tight_layout()

# %% [markdown]
# ## `GWAS`: the eQTL in each state
#
# Subset the object to one state and `group_mean(BLK)` gives each donor's value in that
# state. `sex` and `age` are donor attributes stored on every row, so the donor-level model
# collapses them with `group_first`. The variants are the object's `.X`, here the single SNP.

# %%
results = []
for state in B_STATES:
    in_state = (hd_pb.C.obs["cell_state"] == state).to_numpy()
    hd_s = hd_pb[pd.Index(hd_pb.C.obs.loc[in_state, dd.group_id].unique()), :, in_state, :]

    gwas = GWAS(Y="group_mean(BLK)", F="group_first(sex) + group_first(age)", data=hd_s, target_level="group")
    gwas.test_association(hd_s)
    beta, se, pv = (np.ravel(a)[0] for a in (gwas.getBetaSNP(), gwas.getBetaSNPste(), gwas.getPv()))
    results.append({"state": state, "n_donors": hd_s.G.n_obs, "beta": beta, "se": se, "p": pv})

gwas_res = pd.DataFrame(results).set_index("state")
gwas_res

# %%
fig, ax = plt.subplots(figsize=(5, 3.2))
x = np.arange(len(B_STATES))
ax.errorbar(x, gwas_res["beta"], yerr=1.96 * gwas_res["se"], fmt="none", ecolor=STATE_COLORS, elinewidth=2)
ax.scatter(x, gwas_res["beta"], color=STATE_COLORS, s=50, zorder=3)
ax.axhline(0, color="#a3a29c", lw=1, ls="--")
ax.set_xticks(x, B_STATES)
ax.set_ylabel("effect of each T allele\non BLK (95% CI)")
fig.tight_layout()

# %% [markdown]
# Each `T` allele lowers *BLK* in all three states, the same direction the study reports. The
# effect is smaller in naive B cells than in intermediate and memory B cells. These are three
# separate tests, though, and they don't tell you whether the difference is real. That is
# what `StructLMM` is for.

# %% [markdown]
# ## `StructLMM`: does the eQTL change across states?
#
# `StructLMM` tests whether a variant's effect varies with an environment. Here the
# environment `E` is the one-hot B state; the intercept is dropped because a constant
# environment can't carry an interaction. The state also goes into the covariates `F`,
# because `E` only enters as a random effect and each state has its own mean expression.
#
# The phenotype has one row per donor and state, and the variant has one row per donor, so
# StructLMM copies each donor's genotype to that donor's rows. You get one p-value per variant.

# %%
slmm = StructLMM(y="BLK", E="cell_state - 1", F="cell_state + sex + age", data=hd_pb, target_level="cell")
p_gxe = slmm.interaction_test(hd_pb, exact=True)
print(f"genotype x B state: p = {p_gxe[0]:.3g}")

# %% [markdown]
# Read this p-value together with the plot above. A small value says the eQTL's effect isn't
# the same in every state, which matches the weaker effect in naive B cells. Two caveats:
# this is three states from one maturation path, not a continuous trajectory, and each donor
# contributes up to three rows, which StructLMM treats as independent, so the p-value is if
# anything optimistic.
#
# ## `Skat`
#
# `Skat` takes the same inputs. To test a set of variants instead of one SNP, keep a window
# of variants in `.G` and call, for example,
# `Skat(a=1, b=1).run_test(Y="group_mean(BLK)", F="group_first(sex) + group_first(age)", data=hd_cis)`.
