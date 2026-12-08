"""A network's inputs held on an accelerator, each batch gathered there from its row indices alone.

The rows go up once per fit, and a step sends only its row indices; the batch built there is the host's
(`idun.nn.inputs.dense_inputs` through the network's encoding), bit for bit. A packed dataset goes up as its named
factors' inputs ``(n_rows, n_named)``, its obfuscated codes row-major (two a byte, `inputs.codes_row_major`), its
country codes, and two small tables: each code's input value per feature, and each country column's value for 0 and
1. Every input is a function of its column and its raw value alone, so tables made on the host by the network's own
encoding give the host's bits. A `MatrixData` goes up as its encoded matrix.

`gather` builds a batch with the array module it is given (``jax.numpy`` on a TPU), so this module imports no
accelerator library.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from idun.data import PackedDataset
from idun.nn import inputs
from idun.nn.inputs import Data

CODE_VALUES = 16  # a 4-bit code's values: the table holds one input value for each
ENCODE_ROWS = 65536  # rows encoded at a time: an encoding's temporaries (float64 ones too) stay chunk-sized

# A network's encoding of raw inputs: ``encode(values, first)`` maps the float32 raw inputs ``values`` of the
# columns ``first .. first + values.shape[1]`` (named factors with NaN as 0, codes as their values 0..4, the
# country one-hot) to the network's float32 inputs, element by element.
Encoding = Callable[[NDArray[np.float32], int], NDArray[np.float32]]


@dataclass(frozen=True)
class HostInputs:
    """The arrays a fit holds on its accelerator, made on the host (`host_inputs`).

    ``dense`` the inputs of every row's leading columns ``(n_rows, n_dense)``: a packed dataset's named factors, or a
    matrix's every input; a packed dataset also has ``codes`` ``(n_rows, ld)`` (feature ``2j`` in the low nibble of
    byte ``j``), ``code_values`` ``(n_obf, CODE_VALUES)``, ``country`` ``(n_rows,)`` and ``country_values``
    ``(n_countries, 2)``.
    """

    dense: NDArray[np.float32]
    codes: NDArray[np.uint8] | None = None
    code_values: NDArray[np.float32] | None = None
    country: NDArray[np.uint8] | None = None
    country_values: NDArray[np.float32] | None = None

    @property
    def n_inputs(self) -> int:
        """Inputs per row."""
        found = int(self.dense.shape[1])
        if self.code_values is not None and self.country_values is not None:
            found += int(self.code_values.shape[0] + self.country_values.shape[0])
        return found

    def arrays(self) -> dict[str, NDArray[Any]]:
        """Return the arrays by name, the ones a matrix lacks left out."""
        named = {"dense": self.dense, "codes": self.codes, "code_values": self.code_values, "country": self.country,
                 "country_values": self.country_values}  # fmt: skip
        return {name: array for name, array in named.items() if array is not None}


def encode_rows(rows: Callable[[int, int], NDArray[np.float32]], n_rows: int, encode: Encoding) -> NDArray[np.float32]:
    """Return ``encode`` of the raw inputs ``rows(lo, hi)`` of rows ``[0, n_rows)``, `ENCODE_ROWS` rows at a time.

    One float32 array is filled chunk by chunk: an encoding maps each input alone, so the result is the one-pass
    encoding's bits, and its temporaries (float64 copies of its input, for RealMLP's) are a chunk's, never the whole
    matrix's.
    """
    out = np.empty((n_rows, rows(0, 0).shape[1]), np.float32)
    for lo in range(0, n_rows, ENCODE_ROWS):
        hi = min(lo + ENCODE_ROWS, n_rows)
        out[lo:hi] = encode(rows(lo, hi), 0)
    return out


def host_inputs(data: Data, encode: Encoding, codes: NDArray[np.uint8] | None = None) -> HostInputs:
    """Return ``data``'s rows as the arrays `gather` reads, encoded by ``encode`` (rows in chunks, `encode_rows`).

    ``codes``: ``data``'s codes row-major (`inputs.codes_row_major`, rows of at least ``⌈n_obf / 2⌉`` bytes), when
    the caller has them (several networks on one copy); else they are made here. A `MatrixData` takes none.
    """
    if not isinstance(data, PackedDataset):
        if codes is not None:
            raise ValueError("a MatrixData has no codes")
        return HostInputs(encode_rows(lambda lo, hi: np.asarray(data.x[lo:hi], np.float32), data.n_rows, encode))
    n_named, n_obf, n_countries = len(data.named_features), len(data.obfuscated_features), len(data.countries)
    ld = (n_obf + 1) // 2
    if codes is None:
        codes = np.zeros((data.n_rows, ld), np.uint8)
        inputs.codes_row_major(data, codes)
    elif codes.ndim != 2 or codes.shape[0] != data.n_rows or codes.shape[1] < ld or codes.dtype != np.uint8:
        raise ValueError(f"codes must be {data.n_rows} rows of at least {ld} uint8 (inputs.codes_row_major), got a "
                         f"{codes.dtype} array of shape {codes.shape}")  # fmt: skip
    values = data.named_values
    dense = encode_rows(lambda lo, hi: np.nan_to_num(np.asarray(values[:, lo:hi], np.float32).T, nan=0.0), data.n_rows,
                        encode)  # fmt: skip
    raw_codes = np.repeat(np.arange(CODE_VALUES, dtype=np.float32)[:, None], n_obf, axis=1)
    code_values = np.ascontiguousarray(encode(raw_codes, n_named).T, np.float32)
    flags = np.repeat(np.array([[0.0], [1.0]], np.float32), n_countries, axis=1)
    country_values = np.ascontiguousarray(encode(flags, n_named + n_obf).T, np.float32)
    return HostInputs(dense, codes, code_values, np.asarray(data.country, np.uint8), country_values)


def row_weights(weights: NDArray[np.floating] | None, n: int) -> NDArray[np.float32] | None:
    """Return a batch's row weights as float32, or None for none or unit weights (the unweighted step, bit for bit)."""
    if weights is None:
        return None
    found = np.asarray(weights, np.float32)
    if found.shape != (n,):
        raise ValueError(f"need one weight per row ({n}), got shape {found.shape}")
    return None if bool((found == 1.0).all()) else found


def runs(steps: Sequence[tuple[Any, ...]], most: int, n_rows: int, weights_at: int) -> list[list[tuple[Any, ...]]]:
    """Split steps on held inputs into runs of consecutive steps of one batch size and one weighting.

    A step is a tuple: its absolute rows first (1 .. ``most`` of them, each in [0, ``n_rows``)), its rows' weights or
    None at ``weights_at``. Every step is checked before the split, so a bad one raises before any runs; its rows come
    back as int64 and unit weights as None (`row_weights`).
    """
    found: list[list[tuple[Any, ...]]] = []
    for step in steps:
        rows = np.asarray(step[0], np.int64)
        if rows.ndim != 1 or not 0 < rows.size <= most:
            raise ValueError(f"need a batch of 1..{most} rows, got shape {rows.shape}")
        if not (rows.min() >= 0 and rows.max() < n_rows):
            raise ValueError(f"rows must be in [0, {n_rows}), the held inputs' rows")
        items = list(step)
        items[0], items[weights_at] = rows, row_weights(step[weights_at], rows.size)
        checked = tuple(items)
        last = found[-1][0] if found else None
        if last is not None and last[0].size == rows.size and (last[weights_at] is None) == (items[weights_at] is None):
            found[-1].append(checked)
        else:
            found.append([checked])
    return found


def gather(xp: Any, arrays: dict[str, Any], rows: Any) -> Any:
    """Return the ``(len(rows), n_inputs)`` float32 inputs of the absolute ``rows`` (int32) from `HostInputs` arrays.

    ``xp`` is the array module the arrays belong to (``jax.numpy`` on a TPU, NumPy on the host).
    """
    parts = [xp.take(arrays["dense"], rows, axis=0)]
    if "codes" in arrays:
        n_obf = arrays["code_values"].shape[0]
        n_countries = arrays["country_values"].shape[0]
        packed = xp.take(arrays["codes"], rows, axis=0)
        codes = xp.stack([packed & 0x0F, packed >> 4], axis=-1).reshape(packed.shape[0], -1)[:, :n_obf]
        at = xp.arange(n_obf, dtype=xp.int32)[None, :] * CODE_VALUES + codes.astype(xp.int32)
        parts.append(xp.take(arrays["code_values"].reshape(-1), at))
        country = xp.take(arrays["country"], rows).astype(xp.int32)
        flag = (country[:, None] == xp.arange(n_countries, dtype=xp.int32)[None, :]).astype(xp.int32)
        parts.append(xp.take(arrays["country_values"].reshape(-1), xp.arange(n_countries, dtype=xp.int32) * 2 + flag))
    return xp.concatenate(parts, axis=1)


__all__ = [
    "CODE_VALUES",
    "ENCODE_ROWS",
    "Encoding",
    "HostInputs",
    "encode_rows",
    "gather",
    "host_inputs",
    "row_weights",
    "runs",
]
