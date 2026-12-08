"""idun.nn.resident: a batch gathered from the held arrays is the host's batch, bit for bit."""

import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from idun.data import PackedDataset
from idun.nn import inputs, resident
from idun.tpu import runtime


def centred(n_named: int, n_obf: int) -> resident.Encoding:
    """TabM's inputs: the codes as ``(code - 2) / 2``, the rest as they come."""

    def encode(values: np.ndarray, first: int) -> np.ndarray:
        out = values.copy()
        for j in range(values.shape[1]):
            if n_named <= first + j < n_named + n_obf:
                out[:, j] = (values[:, j] - 2.0) / 2.0
        return out

    return encode


def squashed(scale: np.ndarray) -> resident.Encoding:
    """A column-wise encoding like RealMLP's: float64 arithmetic on each input, rounded to float32."""

    def encode(values: np.ndarray, first: int) -> np.ndarray:
        v = values.astype(np.float64) * scale[first : first + values.shape[1]] - 0.3
        out: np.ndarray = (v / np.sqrt(1.0 + v * v / 9.0)).astype(np.float32)
        return out

    return encode


@pytest.fixture
def jnp(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv(runtime.PLATFORM_ENV, "cpu")
    return runtime.open_runtime().jnp


def rows_of(data: PackedDataset) -> np.ndarray:
    return np.array([5, 0, 1, data.n_rows - 1, 2, 2, data.n_rows - 2], np.int64)  # any order, both parities, repeats


def test_a_packed_dataset_s_batch_is_the_host_s_for_tabm_s_and_the_raw_codes(nn_cache: Path) -> None:
    data = PackedDataset.open(nn_cache, binning="r1")
    rows = rows_of(data)
    n_named, n_obf = len(data.named_features), len(data.obfuscated_features)
    held = resident.host_inputs(data, centred(n_named, n_obf))
    assert held.n_inputs == inputs.n_inputs(data)
    assert held.codes is not None
    assert held.codes.shape == (data.n_rows, (n_obf + 1) // 2)
    found = resident.gather(np, held.arrays(), rows.astype(np.int32))
    np.testing.assert_array_equal(found, inputs.dense_inputs(data, rows))
    raw = resident.host_inputs(data, lambda values, first: values, codes=held.codes)
    np.testing.assert_array_equal(resident.gather(np, raw.arrays(), rows.astype(np.int32)),
                                  inputs.dense_inputs(data, rows, raw_codes=True))  # fmt: skip


@pytest.mark.jax
def test_an_encoding_of_each_column_gives_the_host_s_bits_on_jax(nn_cache: Path, jnp: Any) -> None:
    data = PackedDataset.open(nn_cache, binning="r1")
    rows = rows_of(data)
    scale = np.linspace(0.5, 2.0, inputs.n_inputs(data))
    encode = squashed(scale)
    held = resident.host_inputs(data, encode)
    on_device = {name: jnp.asarray(array) for name, array in held.arrays().items()}
    found = np.asarray(resident.gather(jnp, on_device, jnp.asarray(rows.astype(np.int32))))
    expected = encode(inputs.dense_inputs(data, rows, raw_codes=True), 0)
    assert found.dtype == np.float32
    np.testing.assert_array_equal(found, expected)


@pytest.mark.jax
def test_a_matrix_goes_up_encoded_and_takes_no_codes(jnp: Any) -> None:
    x = (np.arange(24).reshape(6, 4) / 7).astype(np.float32)
    matrix = inputs.MatrixData(x, np.zeros(6, np.int64), 2)
    encode = squashed(np.array([1.0, 2.0, 3.0, 4.0]))
    held = resident.host_inputs(matrix, encode)
    assert held.n_inputs == 4
    assert set(held.arrays()) == {"dense"}
    rows = np.array([3, 0, 5, 3], np.int32)
    found = np.asarray(resident.gather(jnp, {"dense": jnp.asarray(held.dense)}, jnp.asarray(rows)))
    np.testing.assert_array_equal(found, encode(x, 0)[rows])
    with pytest.raises(ValueError, match="no codes"):
        resident.host_inputs(matrix, encode, codes=np.zeros((6, 1), np.uint8))


@pytest.mark.parametrize("n_rows", [0, 1, 999, 1000, 4321])
def test_rows_encoded_in_chunks_are_the_one_pass_encoding(monkeypatch: pytest.MonkeyPatch, n_rows: int) -> None:
    monkeypatch.setattr(resident, "ENCODE_ROWS", 1000)
    x = np.random.default_rng(n_rows).normal(size=(n_rows, 5)).astype(np.float32)
    encode = squashed(np.array([1.0, 0.5, 2.0, 3.0, 0.25]))
    held = resident.host_inputs(inputs.MatrixData(x, np.zeros(n_rows, np.int64), 2), encode)
    assert held.dense.dtype == np.float32
    assert held.dense.shape == (n_rows, 5)
    np.testing.assert_array_equal(held.dense, encode(x, 0))


def test_a_packed_dataset_s_named_inputs_are_encoded_in_chunks(nn_cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = PackedDataset.open(nn_cache, binning="r1")
    n_named = len(data.named_features)
    encode = squashed(np.linspace(0.5, 2.0, n_named + len(data.obfuscated_features) + len(data.countries)))
    whole = resident.host_inputs(data, encode)
    monkeypatch.setattr(resident, "ENCODE_ROWS", 7)
    for name, array in resident.host_inputs(data, encode, codes=whole.codes).arrays().items():
        np.testing.assert_array_equal(array, whole.arrays()[name], err_msg=name)
    named = np.nan_to_num(np.asarray(data.named_values, np.float32).T, nan=0.0)
    np.testing.assert_array_equal(whole.dense, encode(named, 0))


def test_a_matrix_s_encoding_takes_temporaries_of_a_chunk_only() -> None:
    """A float64 encoding of 200,000 rows: the traced peak is the result plus a few chunks' float64 copies, far below
    the several whole-matrix copies of one pass."""
    n, width = 200_000, 24
    x = np.random.default_rng(0).normal(size=(n, width)).astype(np.float32)
    matrix = inputs.MatrixData(x, np.zeros(n, np.int64), 2)
    encode = squashed(np.full(width, 1.5))
    tracemalloc.start()
    try:
        held = resident.host_inputs(matrix, encode)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    chunk = resident.ENCODE_ROWS * width * 8  # one chunk's float64 copy
    assert peak <= held.dense.nbytes + 6 * chunk
    assert 6 * chunk < 3 * n * width * 8  # the bound is below three float64 copies of the whole matrix


def test_codes_of_another_shape_are_refused(nn_cache: Path) -> None:
    data = PackedDataset.open(nn_cache, binning="r1")
    with pytest.raises(ValueError, match="codes_row_major"):
        resident.host_inputs(data, lambda values, first: values, codes=np.zeros((data.n_rows, 1), np.uint8))
