import logging
import warnings
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)

Multiallelic = Literal["split", "drop", "error"]


def check_multiallelic(multiallelic: str) -> None:
    """Raise a ``ValueError`` unless `multiallelic` is ``"split"``, ``"drop"`` or ``"error"``."""
    if multiallelic not in ("split", "drop", "error"):
        raise ValueError(f"multiallelic must be 'split', 'drop' or 'error', got {multiallelic!r}")


def plan_records(
    n_alt: np.ndarray, multiallelic: Multiallelic, *, stacklevel: int = 3
) -> tuple[np.ndarray, np.ndarray] | None:
    """Map the output variants to the input records and the ALT allele each one counts.

    Parameters
    ----------
    n_alt
        Number of ALT alleles of every input record.
    multiallelic
        ``"split"`` writes one biallelic record per ALT allele, ``"drop"`` removes the records with
        several ALT alleles, with a warning, and ``"error"`` raises a ``ValueError`` if there are any.
    stacklevel
        Stack level of the warning of ``"drop"``.

    Returns
    -------
    None if no record has more than one ALT allele. Otherwise ``(record, allele)``, with one entry per
    output variant: the index of its input record and the index of the ALT allele it counts (1 for the
    first ALT allele).
    """
    n_alt = np.maximum(np.asarray(n_alt, dtype=np.int64), 1)
    multi = n_alt > 1
    if not multi.any():
        return None
    n_multi = int(multi.sum())
    if multiallelic == "error":
        raise ValueError(
            f"{n_multi:,} records have more than one ALT allele, which cannot be coded as one ALT count. Pass "
            "multiallelic='split' to write one biallelic record per ALT allele, or multiallelic='drop' to remove them."
        )
    if multiallelic == "drop":
        warnings.warn(
            f"Dropped {n_multi:,} records with more than one ALT allele; multiallelic='split' keeps them as one "
            "biallelic record per ALT allele.",
            UserWarning,
            stacklevel=stacklevel,
        )
        record = np.flatnonzero(~multi)
        return record, np.ones(len(record), dtype=np.int64)
    record = np.repeat(np.arange(len(n_alt)), n_alt)
    allele = np.arange(len(record)) - np.repeat(np.cumsum(n_alt) - n_alt, n_alt) + 1
    logger.info(
        f"Split {n_multi:,} records with more than one ALT allele into {int(n_alt[multi].sum()):,} biallelic "
        "records, one per ALT allele."
    )
    return record, allele
