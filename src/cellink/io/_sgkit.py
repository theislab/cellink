import logging
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
from anndata import AnnData
from anndata.utils import asarray

from cellink._core.data_fields import DAnn, VAnn
from cellink.io._codecs import check_hard_call_threshold, hard_calls
from cellink.io._multiallelic import Multiallelic, check_multiallelic, plan_records

logger = logging.getLogger(__name__)

warnings.filterwarnings(
    "ignore",
    message="The return type of `Dataset.dims` will be changed",
    category=FutureWarning,
)


@dataclass(frozen=True)
class SgDims:
    """Dims in SgKit Zarr Format"""

    samples: str = "samples"
    variants: str = "variants"


@dataclass(frozen=True)
class SgVars:
    """Vars in SgKit Zarr Format"""

    contig_label: str = "contig_id"  # maps the variant_contig column to chromosome name
    alleles: str = "variant_allele"
    filter: str = "variant_filter"  # idx for vcf genotype filters
    filter_id: str = "filter_id"  # maps variant_filter to filter name
    genotype: str = "call_genotype"
    genotype_alt: str = "call_genotype_probability"  # as sgkit's BGEN reader writes it
    genotype_probability_vcf: str = "call_GP"  # the VCF GP field, as vcf2zarr writes it
    dosage: str = "call_DS"
    dosage_bgen: str = "call_dosage"  # as sgkit's BGEN reader writes it
    mask: str = "call_genotype_mask"
    phased: str = "call_genotype_phased"


SGVAR_TO_GDATA = {
    "variant_MAF": VAnn.maf,
    "variant_position": VAnn.pos,
    "variant_contig": VAnn.contig,
}


def _as_str_array(values) -> np.ndarray:
    """Cast an allele/contig array to fixed-width unicode.

    Handles bytes (``S``), object and numpy's variable-width ``StringDType`` (as zarr
    returns VCF Zarr string arrays), which is cast through ``object``.
    """
    values = np.asarray(values)
    if values.dtype.kind == "T":
        values = values.astype(object)
    return values.astype(str)


def _allele_present(values) -> np.ndarray:
    """True where an allele column holds an allele, False where it is padding (empty or missing)."""
    values = np.asarray(values)
    if values.dtype.kind in "SU":
        return values.astype(str) != ""
    values = values.astype(object)
    return np.array([x not in (None, "", b"") and not (isinstance(x, float) and np.isnan(x)) for x in values])


def _get_snp_index(var: pd.DataFrame) -> pd.Index:
    df = var[[VAnn.chrom, VAnn.pos, VAnn.a0, VAnn.a1]].astype(str)
    index = df.apply("_".join, axis=1)
    return pd.Index(index, name=VAnn.index)


def _to_df_only_dim(gdata, dims):
    df = gdata.drop_dims(set(gdata.sizes.keys()).difference({dims})).to_dataframe()
    df.index = df.index.astype(str)
    return df


def _biallelic_dosage(ds_array: da.Array) -> da.Array:
    """ALT dosage (variants, samples) of biallelic records.

    ds_array: dask array with shape either (variants, samples) (scalar DS)
              or (variants, samples, 1) (one DS per ALT allele).
    """
    if ds_array.ndim == 2:
        return ds_array
    return ds_array.sum(axis=-1)


def _alt_count_from_gt(gt_array: da.Array, mask_array: da.Array | None = None) -> da.Array:
    """ALT allele count of biallelic records.

    gt_array: dask array (variants, samples, ploidy)
    returns the count of non-zero allele indices per variant/sample
    shape -> (variants, samples)
    If mask_array provided (same shape), set entries with any masked allele to nan.
    """
    alt_count = (gt_array > 0).sum(axis=-1).astype("int16")
    if mask_array is not None:
        any_missing = mask_array.any(axis=-1)
        alt_count = alt_count.astype("float32")
        alt_count = da.where(any_missing, da.full_like(alt_count, np.nan, dtype="float32"), alt_count)
    return alt_count


def _hard_calls(X, threshold: float):
    """Apply :func:`cellink.io._codecs.hard_calls` to a dask or NumPy dosage matrix."""
    if isinstance(X, da.Array):
        return X.map_blocks(hard_calls, threshold=threshold, dtype=np.float32)
    return hard_calls(X, threshold)


def _warn_keep_multiallelic(keep_multiallelic: bool) -> None:
    if keep_multiallelic:
        warnings.warn(
            "keep_multiallelic is deprecated and has no effect: records with several ALT alleles are split into one "
            "biallelic record per ALT allele (multiallelic='split').",
            FutureWarning,
            stacklevel=3,
        )


def _n_alt(alleles_arr: np.ndarray) -> np.ndarray:
    """Number of ALT alleles of every record of an sgkit ``variant_allele`` array."""
    return sum(_allele_present(alleles_arr[:, k]).astype(np.int64) for k in range(1, alleles_arr.shape[1]))


def _row_values(values: np.ndarray, like: da.Array) -> da.Array:
    """`values`, one row per variant of `like`, as a Dask array chunked like `like` along the variants."""
    return da.from_array(values, chunks=(like.chunks[0],) + tuple((n,) for n in values.shape[1:]))


def _allele_count_from_gt(gt: da.Array, allele: np.ndarray, mask: da.Array | None = None) -> da.Array:
    """Copies of allele ``allele[i]`` in every call of variant i of a (variants, samples, ploidy) genotype array."""
    count = (gt == _row_values(allele, gt)[:, None, None]).sum(axis=-1).astype("int16")
    if mask is not None:
        count = da.where(mask.any(axis=-1), np.float32(np.nan), count.astype("float32"))
    return count


def _split_dosage(ds: da.Array, allele: np.ndarray) -> da.Array:
    """Dosage of ALT allele ``allele[i]`` of variant i from ``call_DS`` (variants, samples[, ALT alleles])."""
    if ds.ndim == 2:
        if (allele > 1).any():
            raise ValueError(
                "call_DS holds one dosage per record, so records with several ALT alleles cannot be split by ALT "
                "allele; pass multiallelic='drop', or read X_field='GT' or 'GP'."
            )
        return ds
    pick = np.arange(ds.shape[-1]) == (allele - 1)[:, None]
    return da.where(_row_values(pick, ds)[:, None, :], ds, np.float32(0)).sum(axis=-1)


def _genotype_state_alleles(gp_da: xr.DataArray, n_alleles: int) -> np.ndarray:
    """Alleles (genotypes, ploidy) of every genotype of a ``call_genotype_probability`` array."""
    if "genotype_state_allele" in gp_da.attrs:
        return np.asarray(gp_da.attrs["genotype_state_allele"])
    # diploid genotypes in VCF order: 0/0, 0/1, 1/1, 0/2, 1/2, 2/2, ...
    states = np.array([(a, b) for b in range(n_alleles) for a in range(b + 1)])
    if len(states) != gp_da.shape[-1]:
        raise ValueError(
            f"call_genotype_probability holds {gp_da.shape[-1]} genotypes, not the {len(states)} diploid genotypes of "
            f"{n_alleles} alleles; records with several ALT alleles are split only for diploid genotypes."
        )
    return states


def _split_genotype_probabilities(
    gp: da.Array, state_alleles: np.ndarray, n_alleles: np.ndarray, allele: np.ndarray, most_likely: bool
) -> da.Array:
    """ALT allele ``allele[i]`` of variant i from genotype probabilities (variants, samples, genotypes).

    A variant with ``n_alleles[i]`` alleles uses only the genotypes of its own alleles. `most_likely`
    returns the copies of the allele in the most likely genotype, otherwise the expected copies. A call
    with a missing probability is ``nan``.
    """
    valid = (state_alleles[None, :, :] < n_alleles[:, None, None]).all(axis=-1)
    weight = np.where(valid, (state_alleles[None, :, :] == allele[:, None, None]).sum(axis=-1), 0)
    valid = _row_values(valid, gp)[:, None, :]
    weight = _row_values(weight.astype(np.float32), gp)[:, None, :]
    probs = da.where(valid, gp, np.float32(0))
    if most_likely:
        state = da.where(valid, gp, -np.inf).argmax(axis=-1)
        X = ((state[..., None] == np.arange(gp.shape[-1])) * weight).sum(axis=-1)
    else:
        X = (probs * weight).sum(axis=-1)
    return da.where(da.isnan(probs).any(axis=-1), np.float32(np.nan), X.astype(np.float32))


def from_sgkit_dataset(
    sgkit_dataset: xr.Dataset,
    *,
    var_rename: dict | None = None,
    obs_rename: dict | None = None,
    X_field: str = "GT",
    hard_call: bool = True,
    hard_call_threshold: float | None = None,
    keep_multiallelic: bool = False,
    multiallelic: Multiallelic = "split",
    load_call_fields: Iterable[str] | None = None,
) -> AnnData:
    """
    Convert an sgkit xarray.Dataset to AnnData.

    Parameters
    ----------
    sgkit_dataset
        xarray.Dataset from sgkit (lazy/dask-backed)
    var_rename
        mapping from sgkit variant keys (e.g., 'variant_position') to var column names
    obs_rename
        mapping from sgkit's sample annotation keys to desired gdata.obs column
    X_field
        One of: "GT", "DS", "GP", "AC".
        - "GT": ALT allele count from the genotype calls -> X (samples, variants)
        - "DS": ALT dosage from call_DS (VCF) or call_dosage (BGEN) -> X
        - "GP": ALT allele count of the most likely genotype, or the expected count with
          ``hard_call=False``, from call_GP (VCF) or call_genotype_probability (BGEN) -> X
        - "AC": alias for "GT"
    hard_call
        Only used with ``X_field="GP"``: True takes the most likely genotype, False the expected ALT
        dosage (the genotype probabilities weighted by their ALT allele count).
    hard_call_threshold
        Only used with ``X_field="DS"`` or ``"GP"``: call genotypes from the dosage (DS, or the expected
        dosage from GP) as PLINK 2's ``--hard-call-threshold`` does. A dosage within this distance of 0, 1
        or 2 becomes that genotype, one further away ``nan``. Must lie in [0, 0.5]; PLINK 2 uses 0.1 by
        default. Default None keeps DS as dosages and GP as set by `hard_call`.
    keep_multiallelic
        Deprecated and without effect: records with several ALT alleles are split (see `multiallelic`).
    multiallelic
        Records with more than one ALT allele. ``"split"`` (default) writes one biallelic record per
        ALT allele, as ``bcftools norm -m-`` does: `X` counts copies of that ALT allele against all
        other alleles (from GT, from its own DS value, or from GP), and ``var["a1"]`` holds it.
        Layers keep the values of the original record. ``"drop"`` removes such records, with a
        warning, and ``"error"`` raises a ``ValueError``. Records of a multi-allelic site share one
        position; :func:`cellink.pp.multiallelic_sites` marks them.
    load_call_fields
        iterable of call_* keys to load as layers; default None = load all present call_ fields.
        A field with one value per call (e.g. ``call_DS``) becomes the layer ``DS``; a field with
        an extra axis (ploidy, alleles or genotypes, e.g. ``call_genotype`` or ``call_AD``) becomes
        one layer per entry of that axis (``GENOTYPE_0``, ``GENOTYPE_1``, ``AD_0``, ...). Every
        layer has the shape of ``X``, so it follows any selection of samples and variants.
    """
    check_hard_call_threshold(hard_call_threshold)
    check_multiallelic(multiallelic)
    _warn_keep_multiallelic(keep_multiallelic)
    if hard_call_threshold is not None and X_field not in ("DS", "GP"):
        raise ValueError(f"hard_call_threshold applies to X_field 'DS' or 'GP'; {X_field!r} already holds hard calls")
    var_rename = SGVAR_TO_GDATA if var_rename is None else var_rename
    obs_rename = {} if obs_rename is None else obs_rename
    load_call_fields = None if load_call_fields is None else set(load_call_fields)

    ds = sgkit_dataset

    alleles_da = ds.data_vars.get(SgVars.alleles, None)
    if alleles_da is None:
        n_alleles = 2
        alleles_arr = None
    else:
        alleles_arr = asarray(alleles_da)
        n_alleles = int(alleles_arr.shape[1])

    n_alt = max(0, n_alleles - 1)
    plan = None
    if alleles_arr is not None and alleles_arr.shape[1] > 2:
        record_n_alt = _n_alt(alleles_arr)
        plan = plan_records(record_n_alt, multiallelic)
    if plan is not None:
        # one output variant per (record, ALT allele)
        record, allele = plan
        n_alt = 1

    def rows(data):
        return data if plan is None else da.asarray(data)[record]

    gt_da = ds.data_vars.get(SgVars.genotype, None)
    gp_key = next((k for k in (SgVars.genotype_alt, SgVars.genotype_probability_vcf) if k in ds.data_vars), None)
    ds_key = next((k for k in (SgVars.dosage, SgVars.dosage_bgen) if k in ds.data_vars), None)
    gp_da = None if gp_key is None else ds[gp_key]
    ds_da = None if ds_key is None else ds[ds_key]
    mask_da = ds.data_vars.get(SgVars.mask, None)
    phased_da = ds.data_vars.get(SgVars.phased, None)

    inferred_ploidy = None
    if gt_da is not None:
        if gt_da.ndim != 3:
            raise ValueError(f"Unexpected genotype array ndim: {gt_da.ndim}, expected 3 (variants, samples, ploidy).")
        inferred_ploidy = int(gt_da.sizes.get("ploidy", gt_da.shape[-1]))

    X = None
    if X_field in ("GT", "AC"):
        if gt_da is None:
            raise ValueError("X_field='GT' needs call_genotype, which the dataset does not hold.")
        else:
            mask_data = mask_da.data if mask_da is not None else None
            if plan is None:
                X = _alt_count_from_gt(gt_da.data, mask_data).T
            else:
                X = _allele_count_from_gt(rows(gt_da.data), allele, None if mask_data is None else rows(mask_data)).T

    elif X_field == "DS":
        if ds_da is None:
            raise ValueError("X_field='DS' needs call_DS (VCF) or call_dosage (BGEN), which the dataset does not hold.")
        else:
            X = (_biallelic_dosage(ds_da.data) if plan is None else _split_dosage(rows(ds_da.data), allele)).T
            if hard_call_threshold is not None:
                X = _hard_calls(X, hard_call_threshold)

    elif X_field == "GP":
        if gp_da is None:
            raise ValueError(
                "X_field='GP' needs call_GP (VCF) or call_genotype_probability (BGEN), which the dataset does not hold."
            )
        else:
            gp_data = gp_da.data
            if "genotype_state_allele" in gp_da.attrs:
                alleles_state = np.asarray(gp_da.attrs["genotype_state_allele"])
                alt_count_state = (alleles_state > 0).sum(axis=1)
            else:
                alt_count_state = None
            if plan is not None:
                X = _split_genotype_probabilities(
                    rows(gp_data),
                    _genotype_state_alleles(gp_da, n_alleles),
                    record_n_alt[record] + 1,
                    allele,
                    most_likely=hard_call and hard_call_threshold is None,
                ).T
                if hard_call_threshold is not None:
                    X = _hard_calls(X, hard_call_threshold)
            else:
                if alt_count_state is None:
                    # records with one ALT allele use the genotypes 0/0, 0/1, 1/1 (0, 1 for haploid calls)
                    gp_data = gp_data[..., : min(3, gp_data.shape[-1])]
                    alt_count_state = np.arange(gp_data.shape[-1])
                missing = da.isnan(gp_data).any(axis=-1)
                if hard_call and hard_call_threshold is None:
                    X = da.take(alt_count_state, gp_data.argmax(axis=-1))
                else:
                    X = (gp_data * alt_count_state.astype(np.float32)).sum(axis=-1)
                X = da.where(missing, np.float32(np.nan), X.astype(np.float32)).T
                if hard_call_threshold is not None:
                    X = _hard_calls(X, hard_call_threshold)
    else:
        raise ValueError(f"Unknown X_field: {X_field!r}. Must be one of GT/DS/GP/AC.")

    obs_df = _to_df_only_dim(sgkit_dataset, SgDims.samples)
    obs_df = obs_df.rename(columns=obs_rename)
    obs_df.columns = obs_df.columns.str.replace("sample_", "")
    obs_df = obs_df.set_index("id")
    obs_df.index.name = DAnn.donor

    var_df = _to_df_only_dim(sgkit_dataset, SgDims.variants)
    var_df = var_df.rename(columns=var_rename)
    var_df.columns = var_df.columns.str.replace("variant_", "")

    if alleles_arr is not None:
        var_df[VAnn.a0] = _as_str_array(alleles_arr[:, 0])
        if alleles_arr.shape[1] > 1:
            var_df[VAnn.a1] = _as_str_array(alleles_arr[:, 1])

    if SgVars.contig_label in ds.data_vars:
        contigs = _as_str_array(asarray(ds[SgVars.contig_label]))
        if "variant_contig" in ds.data_vars:
            vc = asarray(ds["variant_contig"])
            try:
                var_df["chrom"] = pd.Index(vc).map(dict(enumerate(contigs)))
            except (KeyError, TypeError, ValueError):
                var_df["chrom"] = vc
            var_df["chrom"] = var_df["chrom"].astype(str)
        else:
            pass

    if plan is not None:
        var_df = var_df.iloc[record].copy()
        var_df[VAnn.a1] = _as_str_array(alleles_arr[record, allele])
    var_df.index = _get_snp_index(var_df)

    if X is None:
        n_samples = int(ds.sizes.get("samples", 0))
        X_for_adata = da.empty((n_samples, 0), dtype="float32")
    else:
        X_for_adata = X

    adata = AnnData(X=X_for_adata, obs=obs_df, var=var_df)

    for key, da_var in ds.data_vars.items():
        if not key.startswith("call_"):
            continue
        if load_call_fields is not None and key not in load_call_fields:
            continue
        if (X_field == "DS" and key == ds_key) or (X_field == "GP" and key == gp_key):
            continue

        name = key.replace("call_", "").upper()
        data = rows(da_var.data)
        if data.ndim == 2:
            adata.layers[name] = data.T
        else:
            # one (samples, variants) layer per ploidy/allele/genotype entry
            for k in range(data.shape[-1]):
                adata.layers[f"{name}_{k}"] = data[:, :, k].T

    adata.uns["n_alt"] = n_alt
    if inferred_ploidy is not None:
        adata.uns["ploidy"] = inferred_ploidy

    if phased_da is not None:
        adata.uns["has_phased_flag"] = True
        phased_data = rows(phased_da.data)
        if phased_data.ndim == 3:
            ploidy = inferred_ploidy if inferred_ploidy is not None else phased_data.shape[-1]
            for h in range(ploidy):
                adata.layers[f"PHASE_{h}"] = phased_data[:, :, h].T
        else:
            # 2D (variants, samples): single phased flag per call
            adata.layers["PHASE_0"] = phased_data.T
    else:
        adata.uns["has_phased_flag"] = False

    adata.uns["has_genotype"] = gt_da is not None
    adata.uns["has_genotype_probability"] = gp_da is not None
    adata.uns["has_DS"] = ds_da is not None
    adata.uns["has_mask"] = mask_da is not None

    return adata


def read_sgkit_zarr(
    path: str | Path,
    *,
    var_rename=None,
    obs_rename=None,
    X_field: str = "GT",
    hard_call=True,
    hard_call_threshold: float | None = None,
    keep_multiallelic=False,
    multiallelic: Multiallelic = "split",
    load_call_fields: Iterable[str] | None = None,
    **kwargs,
) -> AnnData:
    """Read SgKit Zarr Format

    Params
    ------
    path
        path to sgkit zarr format
    var_rename
        mapping from sgkit's variant annotation keys to desired gdata.var column
    obs_rename
        mapping from sgkit's sample annotation keys to desired gdata.obs column
    X_field
        One of: "GT", "DS", "GP", "AC".
        - "GT": ALT allele count from the genotype calls -> X (samples, variants)
        - "DS": ALT dosage from call_DS (VCF) or call_dosage (BGEN) -> X
        - "GP": ALT allele count of the most likely genotype, or the expected count with
          ``hard_call=False``, from call_GP (VCF) or call_genotype_probability (BGEN) -> X
        - "AC": alias for "GT"
    hard_call
        Only used with ``X_field="GP"``: True takes the most likely genotype, False the expected ALT
        dosage (the genotype probabilities weighted by their ALT allele count).
    hard_call_threshold
        Only used with ``X_field="DS"`` or ``"GP"``: call genotypes from the dosage (DS, or the expected
        dosage from GP) as PLINK 2's ``--hard-call-threshold`` does. A dosage within this distance of 0, 1
        or 2 becomes that genotype, one further away ``nan``. Must lie in [0, 0.5]; PLINK 2 uses 0.1 by
        default. Default None keeps DS as dosages and GP as set by `hard_call`.
    keep_multiallelic
        Deprecated and without effect: records with several ALT alleles are split (see `multiallelic`).
    multiallelic
        Records with more than one ALT allele. ``"split"`` (default) writes one biallelic record per
        ALT allele, as ``bcftools norm -m-`` does: `X` counts copies of that ALT allele against all
        other alleles (from GT, from its own DS value, or from GP), and ``var["a1"]`` holds it.
        Layers keep the values of the original record. ``"drop"`` removes such records, with a
        warning, and ``"error"`` raises a ``ValueError``. Records of a multi-allelic site share one
        position; :func:`cellink.pp.multiallelic_sites` marks them.
    load_call_fields
        iterable of call_* keys to load as layers; default None = load all present call_ fields.
        A field with one value per call (e.g. ``call_DS``) becomes the layer ``DS``; a field with
        an extra axis (ploidy, alleles or genotypes, e.g. ``call_genotype`` or ``call_AD``) becomes
        one layer per entry of that axis (``GENOTYPE_0``, ``GENOTYPE_1``, ``AD_0``, ...). Every
        layer has the shape of ``X``, so it follows any selection of samples and variants.
    """
    try:
        import sgkit as sg
    except ImportError as e:
        raise ImportError(
            "sgkit is required for `read_sgkit_zarr`. Install with `pip install 'cellink-tools[datasets]'`."
        ) from e

    sgkit_dataset = sg.load_dataset(store=path, **kwargs)
    gdata = from_sgkit_dataset(
        sgkit_dataset,
        var_rename=var_rename,
        obs_rename=obs_rename,
        X_field=X_field,
        hard_call=hard_call,
        hard_call_threshold=hard_call_threshold,
        keep_multiallelic=keep_multiallelic,
        multiallelic=multiallelic,
        load_call_fields=load_call_fields,
    )
    return gdata


def _fam_quantitative_phenotype(fam_path, sep: str) -> np.ndarray | None:
    """Return the phenotypes of a ``.fam`` file as float if they are quantitative, else None.

    As in PLINK, a column holding only 1, 2 and the missing codes 0 and -9 is case/control;
    any other column is quantitative, with -9 and non-numeric values such as ``NA`` missing.
    """
    column = pd.read_csv(fam_path, sep=sep, header=None, usecols=[5], dtype=str, keep_default_na=False).iloc[:, 0]
    values = pd.to_numeric(column, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    if np.isin(values[~np.isnan(values)], [-9, 0, 1, 2]).all():
        return None
    values[values == -9] = np.nan
    return values


def read_plink(
    path: str | Path = None,
    *,
    var_rename=None,
    obs_rename=None,
    X_field: str = "GT",
    hard_call=True,
    keep_multiallelic=False,
    load_call_fields: Iterable[str] | None = None,
    count_a1: bool = True,
    **kwargs,
) -> AnnData:
    """Read a PLINK 1 binary file set (``.bed``/``.bim``/``.fam``) with sgkit.

    With ``count_a1=True`` (default), alleles follow the PLINK 2 convention, in which
    ``.bim`` column 5 (A1) is ALT and column 6 (A2) is REF: ``var["a1"]`` is the column-5
    allele, ``var["a0"]`` the column-6 allele, and ``X`` counts copies of ``a1``. This is
    the layout written by :func:`cellink.io.to_plink` and by ``plink2 --make-bed``. Files
    from PLINK 1.9 without ``--keep-allele-order`` carry the minor allele in column 5, so
    ``a1`` is the minor allele there, not necessarily ALT.

    ``obs["sex"]`` is 1 (male), 2 (female) or -1 (unknown). ``obs["phenotype"]`` is 1
    (control), 2 (case) or -1 (missing) for a case/control ``.fam`` phenotype, and the
    values as float, with ``nan`` for -9 and non-numeric values, for a quantitative one.

    Params
    ------
    path
        Path to the file set without extension (``data`` for ``data.bed``/``.bim``/``.fam``).
        A trailing ``.bed`` is stripped.
    var_rename
        mapping from sgkit's variant annotation keys to desired gdata.var column
    obs_rename
        mapping from sgkit's sample annotation keys to desired gdata.obs column
    X_field
        One of: "GT", "DS", "GP", "AC"; see :func:`from_sgkit_dataset`.
    hard_call
        Only used with ``X_field="GP"``: True takes the most likely genotype, False the expected ALT
        dosage (the genotype probabilities weighted by their ALT allele count).
    keep_multiallelic
        Deprecated and without effect: PLINK 1 binary files hold biallelic records only.
    load_call_fields
        iterable of call_* keys to load as layers; default None = load all present call_ fields.
    count_a1
        If True (default), ``X`` counts the column-5 allele, stored as ``a1``. If False,
        ``X`` counts the column-6 allele, stored as ``a1``, and ``a0`` is column 5. Use
        ``False`` for files with REF in column 5 and ALT in column 6.
    kwargs
        Further keyword arguments, passed to ``sgkit.io.plink.read_plink``. ``fam_sep`` and
        ``bim_sep`` default to any whitespace, as the PLINK formats allow.
    """
    try:
        from sgkit.io import plink as sg_plink
    except ImportError as e:
        raise ImportError(
            "sgkit with its plink extra is required for `read_plink`. Install with `pip install 'cellink-tools[datasets]'`."
        ) from e

    if path is not None and str(path).endswith(".bed"):
        path = str(path)[: -len(".bed")]
    kwargs.setdefault("fam_sep", r"\s+")
    kwargs.setdefault("bim_sep", r"\s+")
    sgkit_dataset = sg_plink.read_plink(path=path, **kwargs)
    # sgkit codes every phenotype other than 1 and 2 as missing
    phenotype = _fam_quantitative_phenotype(kwargs.get("fam_path") or f"{path}.fam", kwargs["fam_sep"])
    if phenotype is not None:
        sgkit_dataset = sgkit_dataset.assign(sample_phenotype=(sgkit_dataset["sample_phenotype"].dims, phenotype))
    # sgkit stores PLINK's unknown-chromosome code 0 as a missing contig name
    contigs = [
        c if isinstance(c, str) and c not in ("None", "nan") else "0"
        for c in sgkit_dataset["contig_id"].values.tolist()
    ]
    sgkit_dataset = sgkit_dataset.assign(contig_id=(sgkit_dataset["contig_id"].dims, np.asarray(contigs, dtype=str)))
    if count_a1:
        # sgkit counts column 6; swap the alleles and the allele index of every called copy
        genotype = sgkit_dataset["call_genotype"]
        flipped = da.where(genotype.data >= 0, 1 - genotype.data, genotype.data).astype(genotype.dtype)
        sgkit_dataset = sgkit_dataset.assign(
            call_genotype=genotype.copy(data=flipped),
            variant_allele=sgkit_dataset["variant_allele"][:, ::-1],
        )
    gdata = from_sgkit_dataset(
        sgkit_dataset,
        var_rename=var_rename,
        obs_rename=obs_rename,
        X_field=X_field,
        hard_call=hard_call,
        keep_multiallelic=keep_multiallelic,
        load_call_fields=load_call_fields,
    )
    return gdata


def read_bgen(*args, **kwargs) -> AnnData:
    """Not available: convert BGEN files to PGEN and read them with :func:`cellink.io.stream_pgen_to_zarr`.

    Convert a BGEN file with PLINK 2, e.g.
    ``plink2 --bgen chr1.bgen ref-first --sample chr1.sample --make-pgen --out chr1``.
    """
    raise NotImplementedError(
        "Reading BGEN files is not available: no sgkit release reads them with zarr 3. Convert the file with "
        "plink2 --bgen file.bgen ref-first --sample file.sample --make-pgen and read it with stream_pgen_to_zarr."
    )
