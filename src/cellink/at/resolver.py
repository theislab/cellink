from __future__ import annotations

import re
from typing import Literal

import anndata as ad
import numpy as np
import pandas as pd

from cellink._core import HiData
from cellink.at.fetch import fetch_slot

__all__ = ["get_model_matrix"]


def _find_custom_transforms(text: str, func_name: str) -> list[dict[str, str]]:
    """Find all calls to a specific function (e.g. ``group_mean``) in a string, handling nested parens."""
    calls = []
    for match in re.finditer(rf"(?<![\w.]){re.escape(func_name)}\(", text):
        start_index = match.end()
        paren_level = 1
        i = start_index
        while i < len(text) and paren_level > 0:
            if text[i] == "(":
                paren_level += 1
            elif text[i] == ")":
                paren_level -= 1
            i += 1

        if paren_level == 0:
            inner_content = text[start_index : i - 1]
            full_expression = f"{func_name}({inner_content})"
            calls.append({"full": full_expression, "inner": inner_content})

    return calls


def _call_columns(inner_formula: str, df: pd.DataFrame) -> pd.DataFrame:
    """The columns of the formula inside ``crepeat(...)`` or ``group_mean(...)`` etc.

    They are coded as they would be next to an intercept: a categorical variable gets one
    column per level except the first. One column per level would add up to the intercept of
    the outer formula, so the model matrix would not have full rank.
    """
    from formulaic import Formula

    return Formula(inner_formula).get_model_matrix(df).drop(columns="Intercept", errors="ignore")


def _broadcast_to_rows(group_ids: pd.Series, column: pd.Series) -> np.ndarray:
    """Give every row (cell or subgroup) the value of its group, as ``crepeat()`` does."""
    # `.map()` on a Categorical group_id column (the common case, AnnData/scanpy obs
    # columns are routinely Categorical) inherits Categorical dtype on the result,
    # which formulaic then one-hot encodes instead of treating as the numeric column
    # it actually is. Force plain values through to avoid that.
    if isinstance(group_ids.dtype, pd.CategoricalDtype):
        group_ids = group_ids.astype(group_ids.cat.categories.dtype)
    return np.asarray(group_ids.map(column).to_numpy(), dtype=column.to_numpy().dtype)


def _rewrite_crepeat(formula_str: str, group_df: pd.DataFrame, group_ids: pd.Series, final_df: pd.DataFrame) -> str:
    """Replace each ``crepeat(...)`` call by columns holding the group values per row."""
    for call in _find_custom_transforms(formula_str, "crepeat"):
        original_call_str, inner_formula = call["full"], call["inner"]
        inner_matrix = _call_columns(inner_formula, group_df)
        new_quoted_names = []
        for col in inner_matrix.columns:
            new_col_name = f"crepeat({col})"
            new_quoted_names.append(f"`{new_col_name}`")
            if new_col_name not in final_df:
                final_df[new_col_name] = _broadcast_to_rows(group_ids, inner_matrix[col])
        formula_str = formula_str.replace(original_call_str, f"({' + '.join(new_quoted_names)})")
    return formula_str


GROUP_AGG_FUNCS = {
    "group_mean": "mean",
    "group_max": "max",
    "group_median": "median",
    "group_first": "first",
}
"""Aggregations of a cell-level variable to the group level, and the pandas method each one calls."""

_LEVELS = {
    # level: (table of plain variables, table of the variables inside the calls, the calls, forbidden calls)
    "group": ("G", "C", tuple(GROUP_AGG_FUNCS), ("crepeat",)),
    "cell": ("C", "G", ("crepeat",), tuple(GROUP_AGG_FUNCS)),
    "subgroup": ("S", "G", ("crepeat",), tuple(GROUP_AGG_FUNCS)),
}


def _formula_variables(formula_str: str, parser=None) -> set[str]:
    """Names of the data variables a formula reads.

    formulaic's ``required_variables`` leaves out the arguments of stateful transforms
    (``scale(age)``, ``center(age)``, ``bs(age, df=3)``, ``poly(age, 2)``), so the names in
    each factor's Python expression are added; names used as functions or modules (``np`` in
    ``np.log``) are not variables.
    """
    import ast

    from formulaic import Formula

    formula = Formula(formula_str, _parser=parser) if parser is not None else Formula(formula_str)
    names = set(formula.required_variables)
    parts = [formula] if not hasattr(formula, "rhs") else [formula.lhs, formula.rhs]
    for part in parts:
        for term in part:
            for factor in term.factors:
                if str(getattr(factor.eval_method, "value", factor.eval_method)) != "python":
                    continue  # a plain name (formulaic strips backticks) or a literal
                try:
                    tree = ast.parse(str(factor.expr), mode="eval")
                except SyntaxError:  # a backtick-quoted name; formulaic reports these itself
                    continue
                called = {id(n) for call in ast.walk(tree) if isinstance(call, ast.Call) for n in ast.walk(call.func)}
                names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in called}
    return names


def _expand_tables(formula_str: str, fetched: dict[str, pd.Series | pd.DataFrame]) -> str:
    """Replace the name of a multi-column table (an ``obsm`` entry such as ``gPCs``) by the sum of its columns."""
    for key, value in fetched.items():
        if isinstance(value, pd.DataFrame):
            columns = " + ".join(f"`{c}`" for c in value.columns)
            formula_str = re.sub(rf"(?<![\w.`]){re.escape(key)}(?![\w`])", f"({columns})", formula_str)
    return formula_str


def _as_frame(fetched: dict[str, pd.Series | pd.DataFrame], index: pd.Index) -> pd.DataFrame:
    if not fetched:
        return pd.DataFrame(index=index)
    frames = [v.rename(k) if isinstance(v, pd.Series) else v for k, v in fetched.items()]
    return pd.concat(frames, axis=1)


def _unquoted_names_hint(formula_str: str, names) -> str:
    """A hint for names such as ``HLA-A`` that a formula reads as an expression unless they are in backticks."""
    unquoted = [
        n
        for n in map(str, names)
        if not n.isidentifier() and n in formula_str and re.search(rf"(?<![\w`.]){re.escape(n)}(?![\w`])", formula_str)
    ]
    if not unquoted:
        return ""
    return " Names that are not Python identifiers must be in backticks: " + ", ".join(f"`{n}`" for n in unquoted) + "."


def _fetch(data, key: str, table: str | None, other: str | None, calls: tuple[str, ...]):
    """Fetch one observation-level variable from one table of `data`, with a hint if it lives in the other table."""
    try:
        if table is None:
            return fetch_slot(data, key, axis="obs")
        return fetch_slot(data, key, axis="obs", adatas=(table,))
    except KeyError as e:
        hint = ""
        if other is not None:
            try:
                fetch_slot(data, key, axis="obs", adatas=(other,))
                hint = f" It is in {other}: use {calls[0]}({key})."
            except (KeyError, ValueError):
                pass
        where = f"hd.{table}" if table is not None else "the AnnData"
        raise KeyError(f"{key!r} is not a variable of {where} (obs columns, obsm, or a var name).{hint}") from e


def _hidata_model_matrix(hd: HiData, formula_str: str, target_level: str, parser) -> pd.DataFrame:
    """Model matrix with one row per group, cell or subgroup of `hd`.

    Plain variables come from the table of the target level (``hd.G``, ``hd.C`` or ``hd.S``).
    The variables inside ``group_mean(...)`` etc. (group level) come from ``hd.C`` and are
    aggregated per group; those inside ``crepeat(...)`` (cell and subgroup level) come from
    ``hd.G`` and are repeated for every row of the group.
    """
    from formulaic import Formula

    table, other, calls, forbidden = _LEVELS[target_level]
    if target_level == "subgroup" and hd.S is None:
        raise ValueError("target_level='subgroup' needs a HiData with a subgroup level (`hd.S`).")
    for name in forbidden:
        if f"{name}(" in formula_str:
            if name == "crepeat":
                raise ValueError("Cannot use 'crepeat()' in a group-level formula.")
            raise ValueError(
                f"Group aggregation functions (e.g., group_mean) cannot be used in a {target_level}-level formula."
            )
    level = hd.levels[target_level]
    group_ids = level.obs[hd.group_id] if target_level != "group" else None

    found = [(name, c) for name in calls for c in _find_custom_transforms(formula_str, name)]
    inner_keys = set().union(*(_formula_variables(c["inner"]) for _, c in found)) if found else set()
    outer_formula = formula_str
    for i, (_, c) in enumerate(found):
        outer_formula = outer_formula.replace(c["full"], f"__call{i}__")
    outer_keys = {k for k in _formula_variables(outer_formula, parser) if not re.fullmatch(r"__call\d+__", k)}

    outer = {k: _fetch(hd, k, table, other, calls) for k in sorted(outer_keys)}
    inner = {k: _fetch(hd, k, other, None, calls) for k in sorted(inner_keys)}
    formula_str = _expand_tables(formula_str, {**outer, **inner})
    inner_df = _as_frame(inner, hd.levels["group"].obs_names if other == "G" else hd.C.obs_names)

    final_df = pd.DataFrame(index=level.obs_names)
    if target_level == "group":
        # each function once: a second pass would re-wrap the calls it already rewrote
        for name in dict.fromkeys(name for name, _ in found):
            for call in _find_custom_transforms(formula_str, name):
                inner_matrix = _call_columns(call["inner"], inner_df)
                names = []
                for col in inner_matrix.columns:
                    new_col = f"{name}({col})"
                    names.append(f"`{new_col}`")
                    if new_col not in final_df:
                        grouped = inner_matrix[col].groupby(hd.C.obs[hd.group_id], observed=True)
                        final_df[new_col] = getattr(grouped, GROUP_AGG_FUNCS[name])()
                formula_str = formula_str.replace(call["full"], f"({' + '.join(names)})")
    else:
        formula_str = _rewrite_crepeat(formula_str, inner_df, group_ids, final_df)
    final_df = final_df.join(_as_frame(outer, level.obs_names))
    return Formula(formula_str, _parser=parser).get_model_matrix(final_df)


def get_model_matrix(
    data: HiData | ad.AnnData | pd.DataFrame,
    formula_str: str,
    target_level: Literal["group", "subgroup", "cell"] | None = None,
) -> pd.DataFrame:
    """Resolve a formula and build a model matrix from a HiData, AnnData, or DataFrame object.

    Parameters
    ----------
    data : HiData | AnnData | pandas.DataFrame
        The input data container.
    formula_str : str
        The formulaic formula string. A variable is an ``obs`` column, a var name (its
        values from ``.X``), an ``obsm`` column, or a whole ``obsm`` table such as ``gPCs``
        (one term per column). Names that are not Python identifiers, such as ``HLA-A``,
        must be in backticks. Group/cell-aggregation functions (``group_mean``,
        ``group_max``, ``group_median``, ``group_first``, ``crepeat``) are only valid when
        ``data`` is a :class:`~cellink._core.HiData`.
    target_level : "group" | "subgroup" | "cell" | None, optional
        The target data level. Required only when ``data`` is a HiData. Plain variables
        are read from the table of that level (``hd.G``, ``hd.C`` or ``hd.S``). At the group
        level ``group_mean(x)`` etc. aggregate a variable of ``hd.C`` per group; at the cell
        and subgroup levels ``crepeat(x)`` gives every row the value of its group in ``hd.G``.

    Returns
    -------
    pandas.DataFrame
        The model matrix.
    """
    try:
        from formulaic import Formula
        from formulaic.parser import DefaultFormulaParser
    except ImportError as e:
        raise ImportError(
            "Resolving a formula/column-name string requires `formulaic`. Install it with:\n\n    pip install 'cellink-tools[at]'"
        ) from e

    from cellink.at.formula import FamilyOperatorResolver

    parser = DefaultFormulaParser(operator_resolver=FamilyOperatorResolver())

    if isinstance(data, HiData):
        if target_level not in _LEVELS:
            raise ValueError("`target_level` must be 'group', 'subgroup' or 'cell' when using a HiData object.")
        tables = [t for t in (data.G, data.C, data.S) if t is not None]
        names = [*data.C.var_names, *(c for t in tables for c in (t.obs.columns if hasattr(t, "obs") else t.columns))]
        try:
            return _hidata_model_matrix(data, formula_str, target_level, parser)
        except KeyError as e:
            raise KeyError(e.args[0] + _unquoted_names_hint(formula_str, names)) from e

    if isinstance(data, ad.AnnData):
        if any(f in formula_str for f in ("group_mean(", "crepeat(")):
            raise ValueError(
                "Multi-level functions ('group_mean', 'crepeat', etc.) are not applicable for a single AnnData input."
            )
        try:
            fetched = {k: _fetch(data, k, None, None, ()) for k in sorted(_formula_variables(formula_str, parser))}
        except KeyError as e:
            raise KeyError(e.args[0] + _unquoted_names_hint(formula_str, [*data.var_names, *data.obs.columns])) from e
        final_df = _as_frame(fetched, data.obs_names)
        formula_str = _expand_tables(formula_str, fetched)
    elif isinstance(data, pd.DataFrame):
        if any(f in formula_str for f in ("group_mean(", "crepeat(")):
            raise ValueError(
                "Multi-level functions ('group_mean', 'crepeat', etc.) are not applicable for a pandas DataFrame input."
            )
        final_df = data
    else:
        raise TypeError(f"Input data must be a HiData, AnnData, or DataFrame object, not {type(data)}")

    return Formula(formula_str, _parser=parser).get_model_matrix(final_df)
