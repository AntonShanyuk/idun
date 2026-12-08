"""What the booster needs to know about the binned data, and how features map onto histogram bins.

`BinnedData` is the structural interface the booster and backends read: `idun.data.PackedDataset` satisfies it, and
tests satisfy it with small in-memory arrays. Features are in this order: named (uint8 bins), obfuscated (4-bit codes),
categorical; any kind may have no columns. Codes take the values 0 .. ``code_levels`` − 1: binned data may say how
many levels its codes have with an int attribute ``code_levels`` (2..16); without one they have `CODE_LEVELS`, the
packed cache's five.

`take_rows` copies chosen rows of any `BinnedData` into memory as a `BinnedRows` under the same binning id: a row
subset, a row sample, or row copies as integer weights, for a fit whose rows are not one contiguous slice.
"""

from dataclasses import dataclass
from typing import Protocol, Self

import numpy as np
from numpy.typing import NDArray

NAMED = 0  # uint8 bins 0..254, 255 = missing
OBFUSCATED = 1  # 4-bit codes 0 .. code_levels - 1, two rows per byte
CATEGORICAL = 2  # uint8 category codes

NAMED_HIST_BINS = 256  # 255 real bins + the missing bin
MISSING_BIN = 255
OBFUSCATED_BINS = 5  # histogram cells of a code of at most five levels
CODE_LEVELS = 5  # levels of binned data's codes when it does not say (the packed cache's)
MAX_CODE_LEVELS = 16  # a code is a nibble
CODE_WIDTHS = (OBFUSCATED_BINS, 8, MAX_CODE_LEVELS)  # the device kernels' cells per code: the narrowest that fits
MAX_CATEGORIES = 64  # a categorical split is a uint64 bitmask
TAKE_COLUMNS = 64  # obfuscated columns unpacked at a time by `take_rows`


def code_levels(data: object) -> int:
    """Return the levels of ``data``'s codes: its ``code_levels``, or `CODE_LEVELS` when it has none.

    Raises ``ValueError`` for a value that is not an int in 2..16.
    """
    levels = getattr(data, "code_levels", CODE_LEVELS)
    if isinstance(levels, bool) or not isinstance(levels, int | np.integer) or not 2 <= levels <= MAX_CODE_LEVELS:
        raise ValueError(f"code_levels must be an int in 2..{MAX_CODE_LEVELS}, got {levels!r}")
    return int(levels)


def code_width(levels: int) -> int:
    """Return the histogram cells of a code of ``levels`` levels: the narrowest of `CODE_WIDTHS` that holds them.

    The cells past the last level stay empty, and a split never leaves a child empty, so a fit does not depend on the
    width; the kernels are compiled for these widths only.
    """
    return next(width for width in CODE_WIDTHS if levels <= width)


class BinnedData(Protocol):
    """Binned feature columns of a panel (column-major), plus the names that tie a model to its binning."""

    n_rows: int
    binning: str
    feature_names: tuple[str, ...]
    named_features: tuple[str, ...]
    obfuscated_features: tuple[str, ...]
    categories: tuple[tuple[str, ...], ...]  # each categorical column's levels
    named_n_bins: tuple[int, ...]
    named_edges: NDArray[np.float32]  # (n_named, 255)
    named_bins: NDArray[np.uint8]  # (n_named, n_rows)
    obfuscated: NDArray[np.uint8]  # (n_obfuscated, ceil(n_rows / 2))
    categorical: NDArray[np.uint8]  # (n_categorical, n_rows), rows contiguous (a stride of 0 for one column is fine)
    target: NDArray[np.float32]  # (n_rows,)


@dataclass(frozen=True)
class FeatureLayout:
    """Per feature (loader order): its kind, its column within that kind, and its histogram and real bin counts.

    ``code_levels``: the data's code levels (`code_levels`); a code's histogram has `code_width` of them cells.
    """

    kind: NDArray[np.int8]
    column: NDArray[np.int32]
    hist_bins: NDArray[np.int32]  # histogram cells: 256 named, the code width obfuscated, one per category
    real_bins: NDArray[np.int32]  # bins a split can separate: the binning's count, the code levels, the categories
    code_levels: int = CODE_LEVELS

    @property
    def code_width(self) -> int:
        """Histogram cells of each obfuscated feature (`code_width` of `code_levels`)."""
        return code_width(self.code_levels)

    @classmethod
    def of(cls, data: BinnedData) -> Self:
        """Lay out ``data``'s features; raises ``ValueError`` if a count does not fit the model format."""
        n_named, n_obfuscated = len(data.named_features), len(data.obfuscated_features)
        levels = [len(column) for column in data.categories]
        if len(data.feature_names) != n_named + n_obfuscated + len(levels):
            raise ValueError("feature_names must be the named, then the obfuscated, then the categorical features")
        if not all(1 <= n <= MAX_CATEGORIES for n in levels):
            raise ValueError(f"{levels} categories; a categorical split holds 1..{MAX_CATEGORIES} per column")
        if data.categorical.shape != (len(levels), data.n_rows):
            raise ValueError(f"categorical must be (n_categorical, n_rows) = ({len(levels)}, {data.n_rows})")
        if len(data.named_n_bins) != n_named or not all(1 <= b <= MISSING_BIN for b in data.named_n_bins):
            raise ValueError(f"named_n_bins must give 1..{MISSING_BIN} real bins per named feature")
        counts = [n_named, n_obfuscated, len(levels)]
        kind = np.repeat(np.array([NAMED, OBFUSCATED, CATEGORICAL], np.int8), counts)
        column = np.concatenate([np.arange(n) for n in counts]).astype(np.int32)
        codes = code_levels(data)
        hist_bins = np.concatenate([[NAMED_HIST_BINS] * n_named, [code_width(codes)] * n_obfuscated, levels]).astype(
            np.int32
        )
        real_bins = np.concatenate([data.named_n_bins, [codes] * n_obfuscated, levels]).astype(np.int32)
        return cls(kind=kind, column=column, hist_bins=hist_bins, real_bins=real_bins, code_levels=codes)

    @property
    def n_features(self) -> int:
        """Number of features."""
        return int(self.kind.size)

    def offsets(self, features: NDArray[np.int32]) -> tuple[NDArray[np.int32], int]:
        """First histogram cell of each feature in ``features``, and the cells they need in total."""
        sizes = self.hist_bins[features]
        offsets = np.zeros(features.size, np.int32)
        np.cumsum(sizes[:-1], out=offsets[1:])
        return offsets, int(sizes.sum())


@dataclass
class BinnedRows:
    """Rows of binned data held in memory (`BinnedData`), under the binning id of the data they were taken from.

    A plain dataclass, not frozen: the protocol's members are settable attributes.
    """

    n_rows: int
    binning: str
    feature_names: tuple[str, ...]
    named_features: tuple[str, ...]
    obfuscated_features: tuple[str, ...]
    categories: tuple[tuple[str, ...], ...]
    named_n_bins: tuple[int, ...]
    named_edges: NDArray[np.float32]
    named_bins: NDArray[np.uint8]
    obfuscated: NDArray[np.uint8]
    categorical: NDArray[np.uint8]
    target: NDArray[np.float32]
    code_levels: int = CODE_LEVELS


def take_rows(data: BinnedData, rows: NDArray[np.integer]) -> BinnedRows:
    """Return the rows ``rows`` of ``data``, in the order given, as binned data in memory.

    ``rows`` is a 1-D integer array of row indices in ``[0, data.n_rows)``: any order, and a row named twice is there
    twice (integer row weights are row copies). The features, their names, edges, categories and code levels and the
    ``binning`` id are ``data``'s, so a booster trained on the result predicts ``data`` and any data binned the same
    way; ``target`` holds the rows' targets. The result is a dataset of its own: its rows are numbered from 0, and a
    fit's per-row draws go by a row's number in the data it trains on. Raises ``ValueError`` for rows that are not such
    an array or name no row.
    """
    index = np.asarray(rows)
    if index.ndim != 1 or index.size == 0 or not np.issubdtype(index.dtype, np.integer):
        raise ValueError(
            "rows must be a 1-D integer array naming at least one row (np.flatnonzero turns a mask into one)"
        )
    index = index.astype(np.int64)
    if index.min() < 0 or index.max() >= data.n_rows:
        raise ValueError(f"rows must lie in [0, {data.n_rows}); got {int(index.min())}..{int(index.max())}")
    m = index.size
    half, shift = index >> 1, ((index & 1) << 2).astype(np.uint8)  # a row's byte, and its nibble's shift
    packed = np.zeros((len(data.obfuscated_features), (m + 1) // 2), np.uint8)
    for lo in range(0, packed.shape[0], TAKE_COLUMNS):
        codes = (np.asarray(data.obfuscated[lo : lo + TAKE_COLUMNS])[:, half] >> shift) & 0x0F
        packed[lo : lo + TAKE_COLUMNS] = codes[:, 0::2]
        packed[lo : lo + TAKE_COLUMNS, : m // 2] |= codes[:, 1::2] << 4
    return BinnedRows(
        n_rows=m,
        binning=data.binning,
        feature_names=tuple(data.feature_names),
        named_features=tuple(data.named_features),
        obfuscated_features=tuple(data.obfuscated_features),
        categories=tuple(data.categories),
        named_n_bins=tuple(data.named_n_bins),
        named_edges=data.named_edges,
        named_bins=np.ascontiguousarray(np.asarray(data.named_bins)[:, index]),
        obfuscated=packed,
        categorical=np.ascontiguousarray(np.asarray(data.categorical)[:, index]),
        target=np.asarray(data.target, np.float32)[index],
        code_levels=code_levels(data),
    )
