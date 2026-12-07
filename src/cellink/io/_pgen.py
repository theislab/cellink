import gc
import logging
import warnings
from pathlib import Path
from typing import Literal

import anndata as ad
import dask.array as da
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import zarr
from anndata.experimental import read_dispatched, read_elem_lazy
from anndata.io import read_elem
from dask.base import tokenize
from tqdm.auto import tqdm

from cellink._core.data_fields import VAnn
from cellink.io._codecs import Pack2Bit, check_hard_call_threshold, hard_calls
from cellink.io._genotype_array import GenotypeArray
from cellink.io._multiallelic import Multiallelic, check_multiallelic, plan_records

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _is_matrix_elem(elem_name: str) -> bool:
    """True for ``X`` or any ``layers`` entry, the elements that can be a
    dense, genome/transcriptome-scale array and so need lazy Dask loading.
    """
    return elem_name.endswith("/X") or elem_name.rsplit("/", 1)[0].endswith("/layers")


def _lazy_matrix(elem: zarr.Array | h5py.Dataset, backend: Literal["dask", "zarr"], n_threads: int | None):
    """Back a dense matrix element with :class:`GenotypeArray` (``"zarr"``) or Dask (``"dask"``).

    For int8 genotype stores (blosc, optionally 2-bit packed) the Dask array reads
    each block through :class:`GenotypeArray`; any other array keeps ``da.from_zarr``.
    An HDF5 dataset becomes a Dask array that reads its blocks from the file when they
    are computed: the dataset's own chunks, or at most 4096 per axis. ``backend`` and
    ``n_threads`` do not apply to it.
    """
    if isinstance(elem, h5py.Dataset):
        return read_elem_lazy(elem, chunks=elem.chunks or tuple(min(n, 4096) for n in elem.shape))
    g = GenotypeArray.wrap(elem, n_threads)
    if backend == "zarr":
        return g
    if g._layout() is None:
        return da.from_zarr(elem)
    return da.from_array(
        GenotypeArray.wrap(elem, 1),
        chunks=elem.chunks,
        name="cellink-genotypes-" + tokenize(str(elem.store), elem.path, elem.shape),
        meta=np.empty((0, 0), dtype=np.int8),
    )


def _read_dataframe_columns(elem, columns: list[str]) -> pd.DataFrame:
    """Read only ``columns`` of a stored dataframe, as anndata's own dataframe reader would."""
    idx_key = elem.attrs["_index"]
    df = pd.DataFrame(
        {c: read_elem(elem[c]) for c in columns},
        index=read_elem(elem[idx_key]),
        columns=list(columns) or None,
    )
    if idx_key != "_index":
        df.index.name = idx_key
    return df


def lazy_anndata_zarr_callback(
    func,
    elem_name: str,
    elem,
    iospec,
    backend: Literal["dask", "zarr"] = "dask",
    n_threads: int | None = None,
    var_columns: list[str] | None = None,
):
    """``read_dispatched`` callback that reconstructs an AnnData (at any
    nesting depth, e.g. as ``G``/``C`` inside a larger HiData zarr store or
    HDF5 file) while keeping a dense ``X``/``layers`` entry lazily backed instead
    of materializing it.

    ``backend="dask"`` (default) wraps the dense array in a Dask array.
    ``backend="zarr"`` returns a :class:`cellink.io._genotype_array.GenotypeArray`,
    a `zarr.Array` whose indexing reads genotype chunks in parallel with
    ``n_threads`` threads (default: available cores, at most 16).

    ``var_columns`` restricts a ``var`` dataframe to those columns and its index.
    """
    if iospec.encoding_type == "anndata" or elem_name.endswith("/"):
        return ad.AnnData(
            **{
                k: read_dispatched(
                    v,
                    lambda f, n, e, iospec: lazy_anndata_zarr_callback(
                        f, n, e, iospec, backend=backend, n_threads=n_threads, var_columns=var_columns
                    ),
                )
                for k, v in dict(elem).items()
                if not k.startswith("raw.")
            }
        )
    elif var_columns is not None and elem_name.endswith("/var") and iospec.encoding_type == "dataframe":
        return _read_dataframe_columns(elem, var_columns)
    elif _is_matrix_elem(elem_name) and iospec.encoding_type in (
        "dataframe",
        "csr_matrix",
        "csc_matrix",
        "awkward-array",
    ):
        return read_elem(elem)
    elif _is_matrix_elem(elem_name) and iospec.encoding_type == "array":
        return _lazy_matrix(elem, backend, n_threads)
    else:
        return func(elem)


# value stored in the int8 genotype matrix for a missing call (pgenlib reports -9)
PGEN_MISSING = -1


def _missing_to_nan(X):
    """Return ``X`` as float32 with ``nan`` where it holds the missing-call sentinel."""
    if sp.issparse(X):
        X = X.astype(np.float32)
        X.data[X.data == PGEN_MISSING] = np.nan
        return X
    if isinstance(X, da.Array):
        return da.where(X == PGEN_MISSING, np.float32(np.nan), X.astype(np.float32))
    X = np.asarray(X).astype(np.float32)
    X[X == PGEN_MISSING] = np.nan
    return X


def _read_psam_ids(psam_file: Path) -> pd.DataFrame:
    """Read a ``.psam`` file indexed by sample ID (``{FID}_{IID}`` if it has a FID column, else IID)."""
    if not psam_file.exists():
        raise FileNotFoundError(f"PSAM file not found: {psam_file}")
    psam = pd.read_csv(psam_file, sep="\t", dtype={"#FID": str, "FID": str, "#IID": str, "IID": str})
    psam.columns = [c.lower().replace("#", "") for c in psam.columns]
    if "fid" in psam.columns and "iid" in psam.columns:
        psam["genotype_id"] = psam["fid"].astype(str) + "_" + psam["iid"].astype(str)
        psam = psam.set_index("genotype_id")
    elif "iid" in psam.columns:
        psam.index = psam["iid"].astype(str).to_numpy()
    else:
        raise ValueError(f"{psam_file} has no IID column; expected a PLINK2 .psam header such as '#IID' or '#FID IID'.")
    psam.index = psam.index.astype(str)
    return psam


def read_pgen_zarr(
    store: str | Path,
    backend: Literal["dask", "zarr"] = "dask",
    n_threads: int | None = None,
    var_columns: list[str] | None = None,
) -> ad.AnnData:
    """
    Lazily read an AnnData Zarr v3 store written by `stream_pgen_to_zarr`.

    This function reconstructs an :class:`anndata.AnnData` object from a Zarr
    store while keeping the primary data matrix (`X`) lazily backed rather
    than materializing it. It is designed for large genotype matrices that
    cannot be loaded fully into memory.

    The reader preserves:
      - Dense X stored as a Zarr array (backed by Dask, or the raw Zarr
        array directly; see `backend`)
      - Sparse matrices (CSR/CSC)
      - DataFrames (obs, var)
      - Awkward arrays
      - Standard AnnData container structure

    Parameters
    ----------
    store : str or pathlib.Path
        Path to a Zarr directory created by `stream_pgen_to_zarr`
        or a compatible AnnData Zarr v3 store.
    backend : {"dask", "zarr"}
        How to back a dense `X`/`layers` entry. ``"dask"`` (default) wraps it in a Dask array, useful if
        you need Dask's own lazy-graph chaining on X. ``"zarr"`` returns a
        `zarr.Array` subclass whose indexing reads chunks in parallel and selects
        donors before decoding, the fastest way to subset genotypes.
    n_threads : int, optional
        Threads for ``backend="zarr"`` reads. Default: available cores, at most 16.
    var_columns : list of str, optional
        Columns of `var` to read, e.g. ``["chrom", "pos", "a0", "a1"]``; ``[]`` reads only the
        variant index. All columns by default. Long per-variant annotations, such as a PLINK
        ``INFO`` field, can need more memory than reading the genotypes chunk by chunk.

    Returns
    -------
    anndata.AnnData
        AnnData object with:
        - `X` as a Dask-backed or raw-Zarr-backed array (for dense storage),
          per `backend`
        - `obs` and `var` as pandas DataFrames
        - empty container groups (`uns`, `obsm`, `varm`, `layers`, etc.)
          if present in the store

    Notes
    -----
    - The returned object is **lazy** when X is dense. Computation is triggered
      only when `.compute()` (Dask backend) or ordinary indexing (Zarr
      backend) is requested.
    - For sparse X written via `stream_pgen_to_zarr(..., sparse=True)`,
      the matrix is loaded as a SciPy sparse matrix regardless of `backend`.
    - Stores written with ``genotype_encoding="int8"`` or ``sparse=True`` keep
      missing genotype calls as ``-1`` (2-bit stores as code 3, decoded as ``-1``). If the
      store contains any (recorded by `stream_pgen_to_zarr` in
      ``uns["n_missing"]``), `X` is returned as float32 with ``nan`` for
      missing calls, except with ``backend="zarr"``, which returns the raw int8
      array including the ``-1`` values.
    - Stores written with ``genotype_encoding="dosage"`` hold float32 dosages,
      with ``nan`` for missing calls, whatever the `backend`.
    - This function relies on AnnData's experimental dispatched I/O API.

    Examples
    --------
    >>> import cellink
    >>> adata = cellink.io.read_pgen_zarr("genotypes.zarr")
    >>> adata
    AnnData object with n_obs x n_vars = ...
    >>> fast = cellink.io.read_pgen_zarr("genotypes.zarr", backend="zarr")
    >>> fast.X[donor_idx, :]  # direct Zarr read, no Dask task overhead

    >>> # Trigger computation
    >>> X = adata.X.compute()
    """
    f = zarr.open(str(store), mode="r")
    adata = read_dispatched(
        f,
        callback=lambda func, name, elem, iospec: lazy_anndata_zarr_callback(
            func, name, elem, iospec, backend=backend, n_threads=n_threads, var_columns=var_columns
        ),
    )
    n_missing = int(adata.uns.get("n_missing", 0))
    if n_missing and not (backend == "zarr" and isinstance(adata.X, zarr.Array)):
        adata.X = _missing_to_nan(adata.X)
    return adata


def _read_pvar(pvar_file: Path) -> pd.DataFrame:
    """Read a PLINK2 .pvar file, mapping its ``CHROM POS ID REF ALT ...``
    columns to cellink's canonical ``chrom``/``pos``/``snp_id``/``a0``/``a1``
    variant-annotation field names (see
    :class:`cellink._core.data_fields.VAnn`), whether taken from a
    ``#CHROM`` header line or, if absent, the standard PLINK2 column order.
    """
    n_meta = 0
    header_cols = None
    with open(pvar_file) as f:
        for line in f:
            if line.startswith("##"):
                n_meta += 1
                continue
            if line.startswith("#CHROM"):
                header_cols = line.lstrip("#").rstrip("\n").split("\t")
                n_meta += 1
            break

    standard_cols = ["CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO"]
    if header_cols is None:
        pv = pd.read_csv(pvar_file, sep="\t", comment="#", header=None)
        n = pv.shape[1]
        header_cols = standard_cols[:n] if n <= len(standard_cols) else standard_cols + list(pv.columns[len(standard_cols) :])
        pv.columns = header_cols
    else:
        pv = pd.read_csv(pvar_file, sep="\t", skiprows=n_meta, header=None, names=header_cols, dtype={"CHROM": str})

    rename_map = {"CHROM": VAnn.chrom, "POS": VAnn.pos, "ID": VAnn.index, "REF": VAnn.a0, "ALT": VAnn.a1}
    pv = pv.rename(columns={k: v for k, v in rename_map.items() if k in pv.columns})
    if VAnn.index in pv.columns:
        pv[VAnn.index] = pv[VAnn.index].astype(str)

    if VAnn.chrom in pv.columns:
        pv[VAnn.chrom] = pv[VAnn.chrom].astype(str).astype("category")
    if "FILTER" in pv.columns:
        pv["FILTER"] = pv["FILTER"].astype(str).astype("category")
    if VAnn.a0 in pv.columns:
        pv[VAnn.a0] = pv[VAnn.a0].astype(str).astype("category")
    if VAnn.a1 in pv.columns:
        pv[VAnn.a1] = pv[VAnn.a1].astype(str).astype("category")
    return pv


def _pvar_n_alt(pv: pd.DataFrame) -> np.ndarray:
    """Number of ALT alleles of every ``.pvar`` record (comma-separated ALT alleles; ``.`` counts as one)."""
    if VAnn.a1 not in pv.columns:
        return np.ones(len(pv), dtype=np.int64)
    return pv[VAnn.a1].astype(str).str.count(",").to_numpy(dtype=np.int64) + 1


def _split_pvar(pv: pd.DataFrame, record: np.ndarray, allele: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """The ``.pvar`` rows of the output variants, each with the ALT allele it counts as ``a1``.

    Also returns which output variants come from records with several ALT alleles.
    """
    out = pv.iloc[record].reset_index(drop=True)
    split = _pvar_n_alt(pv)[record] > 1
    a1 = out[VAnn.a1].astype(str).to_numpy(dtype=object)
    a1[split] = [alts.split(",")[k - 1] for alts, k in zip(a1[split], allele[split], strict=True)]
    out[VAnn.a1] = pd.Categorical(a1.astype(str))
    return out, split


def _block_variants(plan, start: int, end: int):
    """Output variants ``[lo, hi)`` of the records ``[start, end)``, and their records' offsets in the block."""
    if plan is None:
        return None, start, end
    lo, hi = np.searchsorted(plan[0], [start, end])
    return plan[0][lo:hi] - start, int(lo), int(hi)


def _select_alleles(block: np.ndarray, reader, plan, cols, lo: int, hi: int, n_samples: int, dosages: bool):
    """The output variants of a block read for the first ALT allele.

    Records are repeated (split) or left out (dropped) as `plan` says; the variants for the second and
    further ALT alleles of a split record are read for their own allele.
    """
    if plan is None:
        return block
    out = block[:, cols]
    record, allele = plan[0][lo:hi], plan[1][lo:hi]
    for k in np.unique(allele[allele > 1]):
        j = np.flatnonzero(allele == k)
        variants = np.ascontiguousarray(record[j], dtype=np.uint32)
        values = np.empty((len(j), reader.get_raw_sample_ct()), dtype=np.float32 if dosages else np.int8)
        if dosages:
            reader.read_dosages_list(variants, values, allele_idx=int(k))
        else:
            reader.read_list(variants, values, allele_idx=int(k))
        out[:, j] = values[:, :n_samples].T
    return out


def stream_pgen_to_zarr(
    pgen_path: str | list[str],
    output_path: str,
    *,
    max_variants: int | None = None,
    max_samples: int | None = None,
    chunk_samples: int = 4096,
    chunk_variants: int = 2048,
    memory_limit_gb: float = 10.0,
    compressor: str | None = "auto",
    compression_level: int | None = None,
    sparse: bool = False,
    sparse_format: Literal["csc", "csr"] = "csc",
    return_adata: bool = False,
    genotype_encoding: Literal["2bit", "int8", "dosage"] = "2bit",
    hard_call_threshold: float | None = None,
    multiallelic: Multiallelic = "split",
) -> ad.AnnData | None:
    """
    Stream one or more PGEN files → a single Zarr v3 AnnData-compatible store.

    When multiple pgen_path entries are provided, they are treated as disjoint
    variant sets for the SAME set of samples (e.g. rare + common split pgens).
    Variants are concatenated column-wise; the sample IDs of every input
    ``.psam`` must be identical and in the same order (a ``ValueError`` is
    raised otherwise), and obs is taken from the first file.

    Records with more than one ALT allele are split into one biallelic record per ALT
    allele (see `multiallelic`). Samples are indexed by ``{FID}_{IID}`` if the ``.psam`` has a FID column,
    otherwise by IID. Genotypes count ALT alleles: hard calls 0, 1, 2 (PLINK's
    hard calls, or genotypes called from the dosages with ``hard_call_threshold``),
    or imputed dosages in [0, 2] with ``genotype_encoding="dosage"``.
    Missing calls are stored as ``-1`` (code 3 in a 2-bit store, ``nan`` in a
    dosage store) and counted in ``uns["n_missing"]``; :func:`read_pgen_zarr`
    returns them as ``nan``.

    Parameters
    ----------
    pgen_path : str or list[str]
        Path(s) to .pgen file(s). Extension optional.
    output_path : str
        Output Zarr v3 directory.
    max_variants : int, optional
        Cap total variants (applied per file, then summed).
    max_samples : int, optional
        Cap samples (applied once from the first file).
    chunk_samples : int
        Zarr chunk size along sample axis.
    chunk_variants : int
        Zarr chunk size along variant axis. For ``genotype_encoding="2bit"``
        it is rounded up to a multiple of 4, with a warning.
    memory_limit_gb : float
        Max RAM per read block in GB.
    compressor : str or None
        Blosc compressor name ('zstd', 'lz4', 'lz4hc', 'zlib'), or None for no
        compression. ``"auto"`` (default) picks 'lz4hc' for 2-bit and 'zstd' for int8 and dosages.
    compression_level : int, optional
        Compression level 1-9. Default: 5 for 2-bit, 7 for int8.
    sparse : bool
        If True, accumulate a scipy CSR matrix and write as AnnData sparse X.
        If False (default), stream directly into a dense Zarr dataset.
        Use sparse=True for rare variants (low density); dense for common.
    sparse_format : {"csc", "csr"}
        Sparse matrix format when ``sparse=True``. Default is 'csc', which is
        more efficient for variant-wise access (e.g. association tests, per-variant
        filtering). Use 'csr' if your workload is primarily sample-wise (e.g.
        per-sample operations).
    return_adata : bool
        If True, return the written `AnnData` as :func:`read_pgen_zarr` loads it
        (Dask-backed `X` for the dense path, missing calls as ``nan``).
        Default is False: this is normally a one-off conversion step, so the data
        isn't re-opened/held onto unless asked for. Load it back later with
        :func:`read_pgen_zarr`.
    genotype_encoding : {"2bit", "int8", "dosage"}
        Storage of the dense genotype matrix.

        - ``"2bit"`` (default) packs four hard calls per byte via the
          ``cellink_pack2bit`` zarr codec (about 2.4x smaller than int8 and
          faster to read with ``read_pgen_zarr(..., backend="zarr")``).
        - ``"int8"`` stores the same hard calls, one byte each.
        - ``"dosage"`` stores the imputed ALT dosages as float32 (PLINK 2 keeps
          them in steps of 1/16384, which float32 holds exactly), for
          association tests on dosages. Calls without a dosage are ``nan``.

        The hard-call stores keep PLINK's hard calls as written in the PGEN
        (PLINK 2 calls a genotype only if its dosage lies within
        ``--hard-call-threshold``, 0.1 by default, of 0, 1 or 2); calls without
        a hard call stay missing. A warning reports when the PGEN also carries
        imputed dosages. Missing calls are ``-1`` in an int8 store and code 3 in
        a 2-bit store; :func:`read_pgen_zarr` returns them as ``nan`` (``-1``
        with ``backend="zarr"``). Ignored for ``sparse=True``, which stores
        PLINK's hard calls and keeps missing calls missing as well.
    hard_call_threshold : float, optional
        For ``"2bit"`` and ``"int8"``: call genotypes from the imputed dosages as
        PLINK 2's ``--hard-call-threshold`` does: a dosage within this distance of
        0, 1 or 2 is called as that genotype, one further away is stored as missing
        (a warning reports how many). Must lie in [0, 0.5]; 0.5 calls every
        dosage, halves to even. Recorded as ``uns["hard_call_threshold"]``.
        Default None takes PLINK's hard calls. Needs ``sparse=False``.
    multiallelic : {"split", "drop", "error"}
        Records with more than one ALT allele in the ``.pvar``. ``"split"`` (default)
        writes one biallelic record per ALT allele, as ``plink2 --make-pgen
        multiallelics=-`` does: `X` counts copies of that ALT allele against all other
        alleles, ``var["a1"]`` holds it, and the `var` index appends it to the record ID
        (``rs1_T``). PLINK 2 stores hard calls only for such records, so a dosage store
        holds their hard calls. ``"drop"`` removes them, with a warning, and ``"error"``
        raises a ``ValueError``. :func:`cellink.pp.multiallelic_sites` marks the records
        of a split site.

    Returns
    -------
    AnnData or None
        The written `AnnData` if `return_adata=True`, otherwise None.
    """
    try:
        import pgenlib
    except ImportError as e:
        raise ImportError(
            "pgenlib is required for `stream_pgen_to_zarr`. Install with `pip install 'cellink-tools[pgen]'`."
        ) from e

    try:
        from zarr.codecs import BloscCodec
    except ImportError as e:
        raise ImportError("zarrv3 is required for `read_pgen_zarr`. Install with `pip install 'cellink-tools[pgen]'`.") from e

    if genotype_encoding not in ("2bit", "int8", "dosage"):
        raise ValueError(f"genotype_encoding must be '2bit', 'int8' or 'dosage', got {genotype_encoding!r}")
    check_hard_call_threshold(hard_call_threshold)
    check_multiallelic(multiallelic)
    dosage = genotype_encoding == "dosage"
    if sparse and (dosage or hard_call_threshold is not None):
        raise ValueError("genotype_encoding='dosage' and hard_call_threshold need sparse=False")
    if dosage and hard_call_threshold is not None:
        raise ValueError("hard_call_threshold sets hard calls; genotype_encoding='dosage' keeps the dosages")
    two_bit = genotype_encoding == "2bit" and not sparse
    if two_bit and chunk_variants % 4:
        rounded = -(-chunk_variants // 4) * 4
        warnings.warn(
            f"genotype_encoding='2bit' packs 4 variants per byte; chunk_variants={chunk_variants} is rounded up to "
            f"{rounded}.",
            UserWarning,
            stacklevel=2,
        )
        chunk_variants = rounded
    if compressor == "auto":
        compressor = "lz4hc" if two_bit else "zstd"
    if compression_level is None:
        compression_level = 5 if two_bit else 7

    if isinstance(pgen_path, str):
        pgen_paths = [pgen_path]
    else:
        pgen_paths = list(pgen_path)

    def _base(p: str) -> str:
        return p[:-5] if p.endswith(".pgen") else p

    readers = []
    n_variants_per_file = []
    pvar_frames = []
    plans = []
    for p in pgen_paths:
        b = _base(p)
        pgen_file = Path(b + ".pgen")
        if not pgen_file.exists():
            raise FileNotFoundError(f"PGEN file not found: {pgen_file}")
        pv = _read_pvar(Path(b + ".pvar"))
        n_alt = _pvar_n_alt(pv)
        # pgenlib reads records with several ALT alleles correctly only with their allele counts
        offsets = None if (n_alt == 1).all() else np.concatenate(([0], np.cumsum(n_alt + 1))).astype(np.uintp)
        reader = pgenlib.PgenReader(bytes(str(pgen_file), "utf-8"), allele_idx_offsets=offsets)
        if offsets is not None and reader.get_variant_ct() != len(pv):
            raise ValueError(f"{b}.pvar lists {len(pv):,} variants but {pgen_file} has {reader.get_variant_ct():,}.")
        nv = reader.get_variant_ct()
        ns = reader.get_raw_sample_ct()
        if max_variants:
            nv = min(nv, max_variants)
        n_variants_per_file.append(nv)
        readers.append((reader, ns, _base(p)))
        pvar_frames.append(pv.iloc[:nv].copy())
        plans.append(plan_records(n_alt[:nv], multiallelic))
        logger.info(f"  {pgen_file.name}: {ns:,} samples x {reader.get_variant_ct():,} variants " f"(using {nv:,})")

    raw_sample_counts = [ns for _, ns, _ in readers]
    if len(set(raw_sample_counts)) > 1:
        raise ValueError(f"All pgen files must have the same number of samples. " f"Got: {raw_sample_counts}")
    n_samples_total = raw_sample_counts[0]
    n_samples = min(max_samples, n_samples_total) if max_samples else n_samples_total
    n_out_per_file = [nv if plan is None else len(plan[0]) for nv, plan in zip(n_variants_per_file, plans, strict=True)]
    n_variants_total = sum(n_out_per_file)

    logger.info(f"Total: {n_samples:,} samples × {n_variants_total:,} variants " f"({'sparse' if sparse else 'dense'})")

    first_base = readers[0][2]
    psam_file = Path(first_base + ".psam")
    logger.info(f"Loading sample metadata from {psam_file} ...")
    psam = _read_psam_ids(psam_file)
    if len(psam) != n_samples_total:
        raise ValueError(f"{psam_file} lists {len(psam)} samples but the .pgen file has {n_samples_total}.")
    for _, _, base in readers[1:]:
        other_ids = _read_psam_ids(Path(base + ".psam")).index
        if not other_ids.equals(psam.index):
            raise ValueError(
                f"{base}.psam does not list the same samples in the same order as {psam_file}; "
                "all input .pgen files must share one sample order (e.g. align them with plink2 --indiv-sort)."
            )
    psam = psam.iloc[:n_samples].copy()
    psam.columns = psam.columns.astype(str)
    psam.index = psam.index.astype(str)

    split_rows = []
    for i, plan in enumerate(plans):
        if plan is None:
            split_rows.append(np.zeros(len(pvar_frames[i]), dtype=bool))
        else:
            pvar_frames[i], split = _split_pvar(pvar_frames[i], *plan)
            split_rows.append(split)
    pvar = pd.concat(pvar_frames, ignore_index=True)
    split_rows = np.concatenate(split_rows)
    if VAnn.index in pvar.columns:
        pvar.index = pvar[VAnn.index].astype(str)
        pvar.index.name = None
        if split_rows.any():
            # the records of a split site share their ID; the ALT allele keeps the index unique
            index = pvar.index.to_numpy(dtype=object)
            index[split_rows] = index[split_rows] + "_" + pvar[VAnn.a1].astype(str).to_numpy(dtype=object)[split_rows]
            pvar.index = pd.Index(index.astype(str))
    else:
        pvar.index = pvar.index.astype(str)

    output_path = Path(output_path)
    shuffle = "noshuffle" if two_bit else ("shuffle" if dosage else "bitshuffle")
    codecs = (
        ()
        if compressor is None
        else (BloscCodec(cname=compressor, clevel=compression_level, shuffle=shuffle, typesize=4 if dosage else 1),)
    )

    if sparse:
        if sparse_format not in ("csr", "csc"):
            raise ValueError(f"sparse_format must be 'csr' or 'csc', got {sparse_format!r}")

        row_chunks: list[np.ndarray] = []
        col_chunks: list[np.ndarray] = []
        data_chunks: list[np.ndarray] = []
        col_base = 0
        n_missing = 0

        for (reader, n_raw, base), nv, plan, n_out in zip(
            readers, n_variants_per_file, plans, n_out_per_file, strict=True
        ):
            pgen_file = Path(base + ".pgen")
            logger.info(f"Reading (sparse) {pgen_file.name} ...")
            bytes_per_variant = n_raw
            max_vblock = max(100, int((memory_limit_gb * 1024**3) / bytes_per_variant))
            vblock = min(chunk_variants, max_vblock, nv)
            n_blocks = (nv + vblock - 1) // vblock

            with tqdm(total=nv, desc=f"  {pgen_file.stem}", unit="var") as pbar:
                for i in range(n_blocks):
                    start = i * vblock
                    end = min(start + vblock, nv)
                    width = end - start
                    buf = np.zeros((n_raw, width), dtype=np.int8)
                    reader.read_range(start, end, geno_int_out=buf, sample_maj=1)
                    cols, lo, hi = _block_variants(plan, start, end)
                    buf = _select_alleles(buf[:n_samples, :], reader, plan, cols, lo, hi, n_samples, dosages=False)
                    is_missing = buf < 0
                    buf[is_missing] = PGEN_MISSING
                    n_missing += int(is_missing.sum())
                    r, c = np.nonzero(buf)
                    if len(r):
                        row_chunks.append(r.astype(np.int32, copy=False))
                        col_chunks.append((c + col_base + lo).astype(np.int32, copy=False))
                        data_chunks.append(buf[r, c])
                    del buf
                    pbar.update(width)
                    if i % 5 == 0:
                        gc.collect()
            col_base += n_out

        logger.info(f"Concatenating {len(row_chunks)} COO chunks ...")
        row = np.concatenate(row_chunks) if row_chunks else np.empty(0, dtype=np.int32)
        col = np.concatenate(col_chunks) if col_chunks else np.empty(0, dtype=np.int32)
        data = np.concatenate(data_chunks) if data_chunks else np.empty(0, dtype=np.int8)
        del row_chunks, col_chunks, data_chunks
        gc.collect()

        coo = sp.coo_matrix((data, (row, col)), shape=(n_samples, n_variants_total))
        del row, col, data
        X = coo.tocsr() if sparse_format == "csr" else coo.tocsc()
        del coo
        logger.info(f"Sparse X: {X.shape}, nnz={X.nnz:,}, " f"density={X.nnz / (X.shape[0] * X.shape[1]) * 100:.4f}%")
        adata = ad.AnnData(X=X, obs=psam, var=pvar, uns={"n_missing": n_missing})
        if n_missing:
            logger.warning(f"{n_missing:,} missing genotype calls stored as {PGEN_MISSING} (read back as nan).")
        logger.info(f"Writing sparse AnnData → {output_path} ...")
        adata.write_zarr(output_path)
        logger.info(f"✓ Done → {output_path}")
        if not return_adata:
            return None
        if n_missing:
            adata.X = _missing_to_nan(adata.X)
        return adata

    else:
        root = zarr.open_group(output_path, mode="w")
        logger.info(
            f"Creating dense X ({n_samples:,} × {n_variants_total:,}) "
            f"chunks=({chunk_samples}, {chunk_variants}) ..."
        )
        Xz = root.create_array(
            "X",
            shape=(n_samples, n_variants_total),
            chunks=(chunk_samples, chunk_variants),
            dtype="f4" if dosage else "i1",
            filters=(Pack2Bit(),) if two_bit else None,
            compressors=codecs,
            fill_value=np.nan if dosage else 0,
        )
        Xz.attrs["encoding-type"] = "array"
        Xz.attrs["encoding-version"] = "0.2.0"

        col_offset, n_uncalled, n_missing, has_dosages = 0, 0, 0, False
        from_dosages = dosage or hard_call_threshold is not None
        for (reader, n_raw, base), nv, plan, n_out in zip(
            readers, n_variants_per_file, plans, n_out_per_file, strict=True
        ):
            pgen_file = Path(base + ".pgen")
            logger.info(f"Reading (dense) {pgen_file.name} ...")
            bytes_per_variant = 9 * n_raw if from_dosages else (5 * n_raw if two_bit else n_raw)
            max_vblock = max(100, int((memory_limit_gb * 1024**3) / bytes_per_variant))
            vblock = min(chunk_variants, max_vblock, nv)
            n_blocks = (nv + vblock - 1) // vblock

            with tqdm(total=nv, desc=f"  {pgen_file.stem}", unit="var") as pbar:
                for i in range(n_blocks):
                    start = i * vblock
                    end = min(start + vblock, nv)
                    width = end - start
                    cols, lo, hi = _block_variants(plan, start, end)
                    if from_dosages or i == 0:
                        dos = np.empty((width, n_raw), dtype=np.float32)
                        reader.read_dosages_range(start, end, dos)
                        dos = dos.T[:n_samples, :]
                        has_dosages |= bool((np.rint(dos) != dos).any())
                        if from_dosages:
                            dos = _select_alleles(dos, reader, plan, cols, lo, hi, n_samples, dosages=True)
                    if dosage:
                        block = np.where(dos == -9, np.float32(np.nan), dos)
                        n_missing += int(np.isnan(block).sum())
                    elif hard_call_threshold is not None:
                        calls = hard_calls(dos, hard_call_threshold, missing_value=-9)
                        uncalled = np.isnan(calls)
                        n_uncalled += int((uncalled & (dos != -9)).sum())
                        n_missing += int(uncalled.sum())
                        block = np.where(uncalled, PGEN_MISSING, calls).astype(np.int8)
                    else:
                        buf = np.zeros((n_raw, width), dtype=np.int8)
                        reader.read_range(start, end, geno_int_out=buf, sample_maj=1)
                        block = _select_alleles(
                            buf[:n_samples, :], reader, plan, cols, lo, hi, n_samples, dosages=False
                        )
                        no_call = block < 0
                        n_missing += int(no_call.sum())
                        block[no_call] = PGEN_MISSING
                    if hi > lo:
                        Xz[:, col_offset + lo : col_offset + hi] = block
                    del block
                    pbar.update(width)
                    if i % 5 == 0:
                        gc.collect()

            col_offset += n_out

        if has_dosages and not from_dosages:
            warnings.warn(
                "The PGEN carries imputed dosages; the store keeps PLINK's hard calls, and calls without a hard call "
                "stay missing. Pass genotype_encoding='dosage' to keep the dosages, or hard_call_threshold to call "
                "genotypes from them.",
                UserWarning,
                stacklevel=2,
            )
        if n_uncalled:
            warnings.warn(
                f"{n_uncalled:,} dosages lie more than hard_call_threshold={hard_call_threshold} from 0, 1 and 2 and "
                "are stored as missing.",
                UserWarning,
                stacklevel=2,
            )
        if n_missing and two_bit:
            warnings.warn(
                f"{n_missing:,} genotype calls are missing; the 2-bit store keeps them missing (code 3), and "
                "read_pgen_zarr returns them as nan (-1 with backend='zarr').",
                UserWarning,
                stacklevel=2,
            )
        elif n_missing:
            logger.warning(f"{n_missing:,} missing genotype calls stored as {'nan' if dosage else PGEN_MISSING}.")
        logger.info("Writing obs / var / metadata ...")
        ad.io.write_elem(root, "obs", psam)
        ad.io.write_elem(root, "var", pvar)
        uns = {"n_missing": n_missing}
        if hard_call_threshold is not None:
            uns["hard_call_threshold"] = hard_call_threshold
        ad.io.write_elem(root, "uns", uns)
        # empty elements with AnnData's encoding metadata
        for gname in ["obsm", "varm", "obsp", "varp", "layers"]:
            ad.io.write_elem(root, gname, {})
        root.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
        zarr.consolidate_metadata(root.store)

        logger.info(f"✓ Done → {output_path}")
        return read_pgen_zarr(output_path) if return_adata else None
