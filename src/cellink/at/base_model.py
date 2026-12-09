from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Literal

import anndata
import numpy as np
import pandas as pd
import scipy.sparse

from cellink._core import HiData
from cellink.at.require import SlotRequirement
from cellink.at.resolver import get_model_matrix
from cellink.at.utils import ensure_float64_array

__all__ = [
    "BaseModel",
    "align_to_index",
    "fetch_raw_slot",
    "level_index",
    "observation_index",
    "resolve_slots",
    "to_numpy",
    "dense_variant_matrix",
    "variant_rows",
]

Level = Literal["group", "subgroup", "cell"]
Missing = Literal["raise", "drop"]


def dense_variant_matrix(data, columns: slice | None = None) -> np.ndarray:
    """Load the variants of `data` into memory as a dense float64 ``(n_obs, n_variants)`` array.

    The variants are ``data.G.X`` for a `HiData` and ``data.X`` for an `AnnData`. A sparse
    matrix is densified (``.toarray()``) and a dask array, as `read_sgkit_zarr` returns, is
    computed, so the result takes ``8 * n_obs * n_variants`` bytes. Pass `columns` to load
    only a block of variants; `GWAS` does this in blocks of `block_size`.
    """
    if not isinstance(data, anndata.AnnData | HiData):
        raise TypeError(
            f"expected a HiData or AnnData, got {type(data).__name__}. "
            "Wrap a derived matrix in an AnnData before testing it."
        )
    X = data.G.X if isinstance(data, HiData) else data.X
    if columns is not None:
        X = X[:, columns]
    if scipy.sparse.issparse(X):
        X = X.toarray()
    elif hasattr(X, "compute"):  # dask, e.g. from read_sgkit_zarr
        X = X.compute()
    return ensure_float64_array(X)


def n_variants(data) -> int:
    """Number of variants (columns of the variant matrix) in `data`."""
    return data.G.n_vars if isinstance(data, HiData) else data.n_vars


def observation_index(data) -> pd.Index | None:
    """The observation names of the axis a variant matrix is indexed by."""
    if isinstance(data, HiData):
        return data.G.obs_names
    return getattr(data, "obs_names", None)


def level_index(data, target_level: Level | None) -> pd.Index | None:
    """The row names a slot resolved at `target_level` has before any row is dropped."""
    if isinstance(data, HiData):
        if target_level == "cell":
            return data.C.obs_names
        if target_level == "subgroup":
            return _subgroup_level(data).obs_names
        return data.obs_names
    return getattr(data, "obs_names", None)


def _subgroup_level(data: HiData) -> anndata.AnnData:
    if data.S is None:
        raise ValueError("target_level='subgroup' needs a HiData with a subgroup level (`hd.S`).")
    return data.levels["subgroup"]


def variant_rows(data, target_level: Level | None) -> tuple[np.ndarray | None, pd.Index | None]:
    """Map each phenotype row at `target_level` to its row of the variant matrix.

    Variants are one row per group (donor). A cell- or subgroup-level phenotype has
    several rows per group, and each of them gets its group's genotype, the same
    expansion `crepeat()` performs in a formula. Returns the row indexer (``None``
    when the rows are the groups themselves) and the names of the phenotype rows.
    """
    if not isinstance(data, HiData) or target_level in (None, "group"):
        return None, observation_index(data)
    if target_level == "cell":
        group_ids, names = data.C.obs[data.group_id], data.C.obs_names
    else:
        level = _subgroup_level(data)
        group_ids, names = level.obs[data.group_id], level.obs_names
    if isinstance(group_ids.dtype, pd.CategoricalDtype):
        group_ids = group_ids.astype(group_ids.cat.categories.dtype)
    rows = data.G.obs_names.get_indexer(pd.Index(group_ids.astype(str)))
    if (rows < 0).any():
        raise ValueError(f"{int((rows < 0).sum())} {target_level} rows belong to a group missing from `hd.G`.")
    return rows, names


def align_to_index(values: np.ndarray, index, fitted_index, slot: str = "variants") -> np.ndarray:
    """Select and reorder the rows of `values` so they match the observations the model was fitted on.

    `values` may cover more observations than the model (for example when rows with
    missing values were dropped); they are selected by name. If either index is
    unknown, `values` is returned as it is. An observation the model was fitted on
    but `values` lacks raises, since testing a differently-populated matrix against
    the fitted null silently produces plausible but wrong statistics.
    """
    if fitted_index is None or index is None:
        return values
    if index.equals(fitted_index):
        return values
    rows = index.get_indexer(fitted_index) if index.is_unique else np.full(len(fitted_index), -1)
    if (rows < 0).any():
        missing = fitted_index[rows < 0]
        raise ValueError(
            f"{slot} cover {len(index)} observations, but the model was fitted on "
            f"{len(fitted_index)} ({len(missing)} of them missing, e.g. {list(missing[:3])}). "
            "Subset both to the same observations before testing."
        )
    return values[rows]


def to_numpy(raw) -> np.ndarray:
    """Convert a resolved slot (ndarray, Series, or DataFrame) to a plain numpy array."""
    if isinstance(raw, pd.Series | pd.DataFrame):
        return raw.to_numpy()
    if isinstance(raw, np.ndarray):
        return raw
    return np.asarray(raw)


def fetch_raw_slot(
    data,
    obj,
    slot: str,
    *,
    target_level: Level | None = None,
    add_intercept: bool = False,
):
    """Resolve one slot's value against ``data``, returning a DataFrame with a dummy-index flag.

    ``obj`` is either already array-like (``np.ndarray``/``pd.Series``/``pd.DataFrame``,
    used as-is) or a formula/column-name string, resolved against ``data`` via
    :func:`cellink.at.resolver.get_model_matrix`. ``add_intercept=True`` keeps an
    intercept column for string formulas: pass ``True`` for covariate-like slots
    such as ``F``, ``False`` for outcome-like slots such as ``Y``, so a bare
    column name doesn't spuriously pick up an intercept column.
    """

    def _get_df(p):
        if isinstance(p, pd.DataFrame):
            df, is_dummy = p, False
        elif isinstance(p, pd.Series):
            df, is_dummy = p.to_frame(), False
        else:
            df, is_dummy = pd.DataFrame(p), True
        df.attrs["has_dummy_index"] = is_dummy
        return df

    if isinstance(obj, np.ndarray | pd.Series | pd.DataFrame):
        return _get_df(obj)

    if isinstance(obj, str):
        if data is None:
            raise ValueError("Mandatory to provide `data` to use formula/column-name syntax.")
        formula = obj if add_intercept else f"{obj} - 1"
        df = get_model_matrix(data, formula, target_level=target_level)
        df.attrs["has_dummy_index"] = False
        return df

    raise TypeError(f"Cannot fetch slot '{slot}' from {obj!r} (expected ndarray, Series, DataFrame, or str)")


def resolve_slots(
    data,
    slots: dict[str, tuple[object, bool]],
    *,
    target_level: Level | None = None,
    missing: Missing = "raise",
) -> dict[str, pd.DataFrame]:
    """Resolve several slots against `data` and treat missing values the same way in all of them.

    `slots` maps a slot name to ``(spec, add_intercept)``; a ``None`` spec is skipped.
    A row with a missing value in any slot is reported (``missing="raise"``, the
    default) or removed from every slot (``missing="drop"``), so the slots keep the
    same rows in the same order.
    """
    if missing not in ("raise", "drop"):
        raise ValueError(f"missing must be 'raise' or 'drop', got {missing!r}")
    raws = {
        name: fetch_raw_slot(data, spec, name, target_level=target_level, add_intercept=add_intercept)
        for name, (spec, add_intercept) in slots.items()
        if spec is not None
    }
    expected = level_index(data, target_level) if isinstance(data, HiData | anndata.AnnData) else None
    lacking = {}
    for name, df in raws.items():
        if df.attrs["has_dummy_index"]:
            nan = np.asarray(pd.isna(df)).any(axis=1)
            if nan.any():
                lacking[name] = int(nan.sum())
        elif expected is not None:
            gone = expected.difference(df.index)
            if len(gone):
                lacking[name] = len(gone)
    if not lacking:
        return raws
    detail = ", ".join(f"{name}: {n}" for name, n in lacking.items())
    if missing == "raise":
        raise ValueError(
            f"missing values in {detail} rows. Remove those rows from the data, "
            "or pass missing='drop' to test only the rows that are complete in every slot."
        )
    if expected is None or any(df.attrs["has_dummy_index"] for df in raws.values()):
        raise ValueError("missing='drop' needs every slot resolved from `data`, so rows can be matched by name.")
    keep = expected
    for df in raws.values():
        keep = keep.intersection(df.index, sort=False)
    out = {}
    for name, df in raws.items():
        kept = pd.DataFrame(df).loc[keep]
        kept.attrs["has_dummy_index"] = False
        out[name] = kept
    return out


class BaseModel(ABC):
    """Base class for cellink.at models that fetch every required slot in one ``run()`` call."""

    required_slots: list[str] = []
    slot_requirements: dict[str, Sequence[SlotRequirement]] = {}
    add_intercept_slots: list[str] = []

    def __init__(self, *, data=None, target_level: Level | None = None, **specs) -> None:
        self.data = data
        self._specs = specs
        self.target_level = target_level

        self._post_init()

    @abstractmethod
    def _post_init(self) -> None:
        pass

    def _fetch_raw(self, obj, slot):
        return fetch_raw_slot(
            self.data,
            obj,
            slot,
            target_level=self.target_level,
            add_intercept=slot in self.add_intercept_slots,
        )

    def run(self, **overrides):
        """Fetch data, validate, and run the method."""
        specs = {**self._specs, **overrides}
        missing = [s for s in self.required_slots if s not in specs]
        if missing:
            raise ValueError(f"Missing required slots: {missing}")

        raws = {s: self._fetch_raw(specs[s], s) for s in self.required_slots}
        indices = {k: df.index for k, df in raws.items() if not df.attrs["has_dummy_index"]}
        if indices:
            first_key, first_idx = next(iter(indices.items()))
            for key, idx in indices.items():
                if not first_idx.equals(idx):
                    raise ValueError(f"Mismatched indices between '{first_key}' and '{key}': {first_idx} vs {idx}")
        arrays = {s: to_numpy(raws[s]) for s in self.required_slots}
        for name, arr in arrays.items():
            for req in self.slot_requirements.get(name, []):
                req.validate(name, arr, arrays)
        return self._run(**arrays)

    @abstractmethod
    def _run(self, **arrays):
        pass
