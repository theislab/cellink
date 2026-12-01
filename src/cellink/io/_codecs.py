from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from zarr.abc.codec import ArrayArrayCodec
from zarr.core.array_spec import ArraySpec
from zarr.core.dtype import parse_data_type
from zarr.registry import register_codec

_UINT8 = parse_data_type("uint8", zarr_format=3)
_LUT = np.array([[(b >> 6) & 3, (b >> 4) & 3, (b >> 2) & 3, b & 3] for b in range(256)], dtype=np.int8)
_LUT[_LUT == 3] = -1


@dataclass(frozen=True)
class Pack2Bit(ArrayArrayCodec):
    """Zarr v3 codec storing genotype calls as 2 bits each, four per byte.

    Calls 0, 1 and 2 are stored as codes 0-2 and missing calls (-1) as code 3,
    which decodes back to -1. Packs along the last (variant) axis, first call in
    the two highest bits. Chunks must span a multiple of 4 variants.
    """

    is_fixed_size = True

    @classmethod
    def from_dict(cls, data: dict) -> Pack2Bit:
        return cls()

    def to_dict(self) -> dict:
        return {"name": "cellink_pack2bit"}

    def validate(self, *, shape, dtype, chunk_grid) -> None:
        chunk_shape = getattr(chunk_grid, "chunk_shape", None)
        if chunk_shape is not None and chunk_shape[-1] % 4:
            raise ValueError(f"cellink_pack2bit needs a last-axis chunk size divisible by 4, got {chunk_shape[-1]}")

    def resolve_metadata(self, chunk_spec: ArraySpec) -> ArraySpec:
        *lead, m = chunk_spec.shape
        return ArraySpec(
            shape=(*lead, m // 4),
            dtype=_UINT8,
            fill_value=_UINT8.cast_scalar(0),
            config=chunk_spec.config,
            prototype=chunk_spec.prototype,
        )

    async def _encode_single(self, chunk_array, chunk_spec):
        x = chunk_array.as_numpy_array()
        if x.size and (x.min() < -1 or x.max() > 2):
            raise ValueError("cellink_pack2bit stores genotype calls 0-2 and missing calls (-1) only")
        q = np.where(x < 0, 3, x).astype(np.uint8).reshape(*x.shape[:-1], -1, 4)
        packed = (q[..., 0] << 6) | (q[..., 1] << 4) | (q[..., 2] << 2) | q[..., 3]
        return chunk_spec.prototype.nd_buffer.from_numpy_array(packed)

    async def _decode_single(self, chunk_array, chunk_spec):
        p = chunk_array.as_numpy_array()
        return chunk_spec.prototype.nd_buffer.from_numpy_array(_LUT[p].reshape(*p.shape[:-1], -1))

    def compute_encoded_size(self, input_byte_length: int, _chunk_spec: ArraySpec) -> int:
        return input_byte_length // 4


register_codec("cellink_pack2bit", Pack2Bit)


def to_genotype_codes(x, missing_value: float | None = None) -> tuple[np.ndarray, int, int]:
    """Convert a genotype block to 0/1/2 int8 codes for 2-bit storage.

    - Integer input: values 0-2 are kept, negative values are missing, and
      values above 2 are rejected.
    - Float input: NaN and ``missing_value`` (e.g. PLINK's -9) are missing.
      Other values are rounded to the nearest integer, halves to even (0.5 to 0,
      1.5 to 2), and must lie in [-0.5, 2.5).
    - Missing values become -1, which :class:`Pack2Bit` stores as code 3.

    Returns the codes, the number of non-integer values that were rounded, and
    the number of missing values. Raises ValueError if any value does not round
    to 0, 1 or 2.
    """
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.integer):
        missing = x < 0
        bad = x > 2
        r, n_frac = x, 0
    else:
        x = x.astype(np.float32, copy=False)
        missing = ~np.isfinite(x)
        if missing_value is not None:
            missing |= x == missing_value
        xv = np.where(missing, 0, x)
        bad = (xv < -0.5) | (xv >= 2.5)
        r = np.rint(xv)
        n_frac = int(np.count_nonzero(r != xv))
    if bad.any():
        raise ValueError("values outside the 0-2 genotype range cannot be stored with 2-bit encoding")
    return np.where(missing, -1, r).astype(np.int8), n_frac, int(np.count_nonzero(missing))


def check_hard_call_threshold(threshold: float | None) -> None:
    """Raise ValueError unless ``threshold`` is None or lies in [0, 0.5]."""
    if threshold is not None and not 0 <= threshold <= 0.5:
        raise ValueError(f"hard_call_threshold must lie in [0, 0.5], got {threshold!r}")


def hard_calls(x, threshold: float, missing_value: float | None = None) -> np.ndarray:
    """Call genotypes from dosages as PLINK 2's ``--hard-call-threshold`` does.

    A dosage within ``threshold`` of the nearest integer is called as that
    integer, allowing for float32 rounding (0.9 lies within 0.1 of 1); a dosage
    further away, NaN, or ``missing_value`` (e.g. PLINK's -9) becomes NaN. ``threshold=0.5`` calls every dosage, halves to even. PLINK 2
    uses 0.1 by default.

    Returns a float32 array of 0, 1, 2 and NaN with the shape of ``x``.
    """
    check_hard_call_threshold(threshold)
    x = np.asarray(x, dtype=np.float32)
    missing = ~np.isfinite(x)
    if missing_value is not None:
        missing |= x == missing_value
    r = np.rint(x)
    called = ~missing & (np.abs(x - r) <= np.float32(threshold) + np.float32(1e-6))
    return np.where(called, r, np.float32(np.nan)).astype(np.float32)
