"""TpuTabM against the float64 reference (within tolerance; identical bits run to run), on JAX's CPU device (any
machine) and on a TPU (``-m tpu``)."""

import dataclasses
from collections.abc import Iterator

import numpy as np
import pytest

from idun.nn import resident
from idun.nn.inputs import MatrixData
from idun.tabm import TabMParams, hl_gauss, reference
from idun.tabm import tpu as tpu_module
from idun.tabm.tpu import TpuTabM
from idun.tpu import runtime

TINY = TabMParams(members=3, blocks=3, width=40, dropout=0.25, seed=11, learning_rate=1e-2, weight_decay=0.1,
                  n_classes=5, batch_size=4096, epochs=10)  # fmt: skip
N_INPUTS, BATCH = 37, 10


DEFAULT_PRECISION = tpu_module.PRECISION  # the module's own, before a test pins it
TPU_HEADS_AND_BINS = 1e-4  # a TPU's predictions of several heads and of HL-Gauss (docs/architecture/networks.md)


@pytest.fixture(
    params=[pytest.param("cpu", id="jax-cpu", marks=pytest.mark.jax), pytest.param("tpu", marks=pytest.mark.tpu)],
    autouse=True,
)
def platform(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """JAX's CPU device or a TPU; the products at highest, where the float64 reference's tolerances are stated."""
    monkeypatch.setenv(runtime.PLATFORM_ENV, str(request.param))
    monkeypatch.delenv(runtime.DEVICE_ENV, raising=False)
    monkeypatch.setattr(tpu_module, "PRECISION", "highest")
    return str(request.param)


def perturbed(params: TabMParams, n_inputs: int = N_INPUTS, seed: int = 3, **more: object) -> reference.Weights:
    generator = np.random.default_rng(seed)
    weights = reference.init(params, n_inputs, **more)  # type: ignore[arg-type]
    for array in weights.arrays():  # off the initial pattern, so every gradient path is exercised
        array[...] = array + generator.normal(0, 0.2, array.shape).astype(np.float32)
    return weights


def problem(seed: int = 3) -> tuple[reference.Weights, np.ndarray, np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed + 100)
    x = generator.normal(size=(BATCH, N_INPUTS)).astype(np.float32)
    y = generator.integers(0, 5, BATCH)
    return perturbed(TINY, seed=seed), x, y, np.arange(500, 500 + BATCH, dtype=np.int64)


def relative(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-30))


@pytest.fixture
def net() -> Iterator[TpuTabM]:
    model = TpuTabM(TINY, N_INPUTS, max_batch=BATCH)
    yield model
    model.close()


def reference_step(params: TabMParams, w64: reference.Weights, x: np.ndarray, y: np.ndarray, rows: np.ndarray,
                   step: int, objective: str = "cross_entropy", weights: np.ndarray | None = None,
                   seq: np.ndarray | None = None) -> tuple[float, reference.Weights]:  # fmt: skip
    masks = reference.dropout_masks(params, step, rows, np.float64)
    logits, cache = reference.forward(w64, x.astype(np.float64), masks, None if seq is None else seq.astype(np.float64))
    loss, d_logits = reference.loss_and_logit_grad(logits, y, objective, weights)
    return loss, reference.backward(w64, cache, d_logits)


def test_set_weights_round_trips_and_inference_logits_follow_the_reference(net: TpuTabM) -> None:
    weights, x, _, _ = problem()
    net.set_weights(weights)
    assert all(np.array_equal(a, b) for a, b in zip(net.weights().arrays(), weights.arrays(), strict=True))
    want = reference.forward(weights.astype(np.float64), x.astype(np.float64), None)[0]
    assert relative(net.inference_logits(x), want) < 1e-5


def test_gradients_follow_the_reference_with_their_dropout_masks(net: TpuTabM) -> None:
    weights, x, y, rows = problem()
    net.set_weights(weights)
    loss, grads = net.loss_and_gradients(x, y, rows, step=7)
    want_loss, want = reference_step(TINY, weights.astype(np.float64), x, y, rows, 7)
    assert loss == pytest.approx(want_loss, rel=1e-5)
    for got, expected in zip(grads.arrays(), want.arrays(), strict=True):
        assert got.shape == expected.shape
        assert relative(got, expected) < 1e-5


def test_weighted_gradients_follow_the_reference_and_unit_weights_are_unweighted(net: TpuTabM) -> None:
    weights, x, y, rows = problem()
    w = np.random.default_rng(4).choice(np.array([0.0, 0.5, 1.0, 2.0], np.float32), len(rows))
    net.set_weights(weights)
    loss, grads = net.loss_and_gradients(x, y, rows, step=7, weights=w)
    want_loss, want = reference_step(TINY, weights.astype(np.float64), x, y, rows, 7, weights=w)
    assert loss == pytest.approx(want_loss, rel=1e-5)
    for got, expected in zip(grads.arrays(), want.arrays(), strict=True):
        assert relative(got, expected) < 1e-5
    plain = net.loss_and_gradients(x, y, rows, step=7)[1].arrays()
    for one, other in zip(net.loss_and_gradients(x, y, rows, 7, weights=np.ones(BATCH, np.float32))[1].arrays(),
                          plain, strict=True):  # fmt: skip
        np.testing.assert_array_equal(one, other)
    loss, grads = net.loss_and_gradients(x, y, rows, step=7, weights=np.zeros(BATCH, np.float32))
    assert loss == 0.0
    assert not any(a.any() for a in grads.arrays())
    with pytest.raises(ValueError, match="one weight per row"):
        net.train_step(x, y, rows, 7, weights=w[:-1])


def test_training_steps_are_reference_adamw_and_repeat_their_bits() -> None:
    weights, x, y, rows = problem()
    results = []
    final = None
    for _ in range(2):
        model = TpuTabM(TINY, N_INPUTS, max_batch=BATCH)
        model.set_weights(weights)
        losses = [model.train_step(x, y, rows, step) for step in range(3)]
        results.append((losses, [a.tobytes() for a in model.weights().arrays()], model.predict(x).tobytes()))
        final = model.weights()
        model.close()
    assert results[0] == results[1]
    w64, state = weights.astype(np.float64), reference.adam_state(weights.astype(np.float64))
    for step in range(3):
        loss, grads = reference_step(TINY, w64, x, y, rows, step)
        assert results[0][0][step] == pytest.approx(loss, rel=1e-5)
        reference.adamw_step(TINY, w64, grads, state)
    assert final is not None
    for got, expected in zip(final.arrays(), w64.arrays(), strict=True):
        assert relative(got, expected) < 1e-4


def test_the_default_precision_is_one_bf16_pass_and_repeats_its_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    assert DEFAULT_PRECISION == "default"
    monkeypatch.setattr(tpu_module, "PRECISION", DEFAULT_PRECISION)
    weights, x, y, rows = problem()
    results = []
    for _ in range(2):
        model = TpuTabM(TINY, N_INPUTS, max_batch=BATCH)
        model.set_weights(weights)
        losses = [model.train_step(x, y, rows, step) for step in range(3)]
        results.append((losses, [a.tobytes() for a in model.weights().arrays()], model.predict(x).tobytes()))
        model.close()
    assert results[0] == results[1]
    assert np.isfinite(results[0][0]).all()


def test_clipped_gradients_and_a_scheduled_rate_follow_the_reference() -> None:
    params = dataclasses.replace(TINY, gradient_clipping_norm=0.05)
    weights, x, y, rows = problem()
    model = TpuTabM(params, N_INPUTS, max_batch=BATCH)
    model.set_weights(weights)
    w64, state = weights.astype(np.float64), reference.adam_state(weights.astype(np.float64))
    for step, rate in enumerate((None, 3e-3, 1e-3)):
        model.set_learning_rate(rate)
        model.train_step(x, y, rows, step)
        reference.adamw_step(params, w64, reference_step(params, w64, x, y, rows, step)[1], state, rate)
    for got, expected in zip(model.weights().arrays(), w64.arrays(), strict=True):
        assert relative(got, expected) < 1e-4


def test_a_training_state_continues_exactly(net: TpuTabM) -> None:
    weights, x, y, rows = problem()
    net.set_weights(weights)
    net.train_step(x, y, rows, 0)
    saved = net.training_state()
    net.train_step(x, y, rows, 1)
    straight = [a.tobytes() for a in net.weights().arrays()]
    other = TpuTabM(TINY, N_INPUTS, max_batch=BATCH)
    other.set_training_state(*saved)
    other.train_step(x, y, rows, 1)
    assert [a.tobytes() for a in other.weights().arrays()] == straight
    assert saved[1].step == 1


def test_predict_is_the_reference_expected_class(net: TpuTabM) -> None:
    weights, x, _, _ = problem()
    net.set_weights(weights)
    want = reference.predict(reference.forward(weights.astype(np.float64), x.astype(np.float64), None)[0])
    assert relative(net.predict(x), want) < 1e-5


def test_predict_is_a_program_apart_on_the_inference_logits(net: TpuTabM) -> None:
    weights, x, _, _ = problem()
    net.set_weights(weights)
    tail = np.asarray(net._fns["tail"](net._put(net.inference_logits(x)), net._centres), np.float32)[:, 0]
    np.testing.assert_array_equal(net.predict(x), tail)
    assert "predict" not in net._fns  # no program holds the network and the tail together


def test_bad_batches_and_networks_raise(net: TpuTabM) -> None:
    _, x, y, rows = problem()
    with pytest.raises(ValueError, match="rows of 37 inputs"):
        net.predict(x[:, :5])
    with pytest.raises(ValueError, match="rows of 37 inputs"):
        net.predict(np.zeros((BATCH + 1, N_INPUTS), np.float32))
    with pytest.raises(ValueError, match="rows for a batch"):
        net.train_step(x, y, rows[:-1], 0)
    with pytest.raises(ValueError, match="takes sequences"):
        net.predict(x, seq=np.zeros((BATCH, 2, 3), np.float32))
    with pytest.raises(ValueError, match="max_batch"):
        TpuTabM(TINY, N_INPUTS, 0)
    with pytest.raises(ValueError, match="HL-Gauss trains one target"):
        TpuTabM(dataclasses.replace(TINY, objective="hl_gauss", n_classes=1, n_bins=8), N_INPUTS, 4, targets=2)
    with pytest.raises(ValueError, match="encoder"):
        TpuTabM(TINY, N_INPUTS, 4, sequence_shape=(3, 2))
    with pytest.raises(ValueError, match="num_emb_type"):
        TpuTabM(TINY, N_INPUTS, 4, bins_shape=(3, 2))


@pytest.mark.parametrize("targets", [1, 3])
def test_multi_target_heads_follow_the_reference(platform: str, targets: int) -> None:
    weights = perturbed(TINY, targets=targets)
    generator = np.random.default_rng(8)
    x = generator.normal(size=(BATCH, N_INPUTS)).astype(np.float32)
    y = generator.integers(0, 5, (BATCH, targets))
    rows = np.arange(20, 20 + BATCH, dtype=np.int64)
    model = TpuTabM(TINY, N_INPUTS, max_batch=BATCH, targets=targets)
    model.set_weights(weights)
    loss, grads = model.loss_and_gradients(x, y, rows, 2)
    want_loss, want = reference_step(TINY, weights.astype(np.float64), x, y, rows, 2)
    assert loss == pytest.approx(want_loss, rel=1e-5)
    for got, expected in zip(grads.arrays(), want.arrays(), strict=True):
        assert relative(got, expected) < 1e-5
    expected_class = reference.predict(reference.forward(weights.astype(np.float64), x.astype(np.float64), None)[0],
                                       None if targets == 1 else targets)  # fmt: skip
    tolerance = TPU_HEADS_AND_BINS if platform == "tpu" and targets > 1 else 1e-5
    assert relative(model.predict(x), expected_class) < tolerance


def test_regression_follows_the_reference() -> None:
    params = dataclasses.replace(TINY, n_classes=1, objective="mse")
    weights = perturbed(params, seed=11)
    generator = np.random.default_rng(11)
    x = generator.normal(size=(BATCH, N_INPUTS)).astype(np.float32)
    y = generator.normal(size=BATCH).astype(np.float32)
    rows = np.arange(100, 100 + BATCH, dtype=np.int64)
    model = TpuTabM(params, N_INPUTS, max_batch=BATCH)
    model.set_weights(weights)
    loss, grads = model.loss_and_gradients(x, y, rows, 0)
    want_loss, want = reference_step(params, weights.astype(np.float64), x, y, rows, 0, "mse")
    assert loss == pytest.approx(want_loss, rel=1e-5)
    for got, expected in zip(grads.arrays(), want.arrays(), strict=True):
        assert relative(got, expected) < 1e-4
    want_predict = reference.predict(reference.forward(weights.astype(np.float64), x.astype(np.float64), None)[0],
                                     None, "mse")  # fmt: skip
    np.testing.assert_allclose(model.predict(x), want_predict, atol=1e-4)


def test_hl_gauss_follows_the_reference(platform: str) -> None:
    params = dataclasses.replace(TINY, n_classes=1, objective="hl_gauss", n_bins=24, hl_low=-3.0, hl_high=3.0,
                                 hl_sigma=0.2)  # fmt: skip
    weights = perturbed(params, seed=12)
    generator = np.random.default_rng(12)
    x = generator.normal(size=(BATCH, N_INPUTS)).astype(np.float32)
    z = (1.5 * generator.normal(size=BATCH)).astype(np.float32)
    z[0], z[1] = 5.0, -7.0
    rows = np.arange(300, 300 + BATCH, dtype=np.int64)
    soft = hl_gauss.labels(z, params.n_bins, params.hl_low, params.hl_high, params.hl_sigma)
    model = TpuTabM(params, N_INPUTS, max_batch=BATCH)
    model.set_weights(weights)
    loss, grads = model.loss_and_gradients(x, z, rows, 1)
    want_loss, want = reference_step(params, weights.astype(np.float64), x, soft, rows, 1, "hl_gauss")
    assert loss == pytest.approx(want_loss, rel=1e-5)
    for got, expected in zip(grads.arrays(), want.arrays(), strict=True):
        assert relative(got, expected) < 1e-5
    centres = hl_gauss.centres(params.n_bins, params.hl_low, params.hl_high)
    want_predict = reference.predict(reference.forward(weights.astype(np.float64), x.astype(np.float64), None)[0],
                                     None, "hl_gauss", centres)  # fmt: skip
    np.testing.assert_allclose(model.predict(x), want_predict, atol=TPU_HEADS_AND_BINS if platform == "tpu" else 1e-5)
    with pytest.raises(ValueError, match="HL-Gauss network takes no loss"):
        model.loss_step(x, lambda outputs, index: (0.0, outputs), rows, 0)


def test_an_encoder_network_follows_the_reference() -> None:
    params = dataclasses.replace(TINY, encoder="gru", encoder_embed=12, encoder_hidden=10)
    steps, channels = 4, 3
    weights = perturbed(params, sequence_inputs=channels)
    generator = np.random.default_rng(21)
    x = generator.normal(size=(BATCH, N_INPUTS)).astype(np.float32)
    seq = generator.normal(size=(BATCH, steps, channels)).astype(np.float32)
    y = generator.integers(0, 5, BATCH)
    rows = np.arange(40, 40 + BATCH, dtype=np.int64)
    model = TpuTabM(params, N_INPUTS, max_batch=BATCH, sequence_shape=(steps, channels))
    model.set_weights(weights)
    loss, grads = model.loss_and_gradients(x, y, rows, 3, seq=seq)
    want_loss, want = reference_step(params, weights.astype(np.float64), x, y, rows, 3, seq=seq)
    assert loss == pytest.approx(want_loss, rel=1e-5)
    for got, expected in zip(grads.arrays(), want.arrays(), strict=True):
        assert relative(got, expected) < 1e-4
    want_predict = reference.predict(reference.forward(weights.astype(np.float64), x.astype(np.float64), None,
                                                       seq.astype(np.float64))[0])  # fmt: skip
    assert relative(model.predict(x, seq), want_predict) < 1e-5


def test_piecewise_linear_embeddings_follow_the_reference() -> None:
    params = dataclasses.replace(TINY, num_emb_type="pwl", num_emb_n_bins=6, d_embedding=4)
    generator = np.random.default_rng(31)
    x = generator.normal(size=(BATCH, N_INPUTS)).astype(np.float32)
    from idun.tabm import embeddings as emb  # noqa: PLC0415

    bins = emb.fit_bins(generator.normal(size=(200, 5)), params.num_emb_n_bins)
    weights = perturbed(params, bins=bins)
    y = generator.integers(0, 5, BATCH)
    rows = np.arange(60, 60 + BATCH, dtype=np.int64)
    model = TpuTabM(params, N_INPUTS, max_batch=BATCH, bins_shape=(5, bins.components))
    model.set_weights(weights)
    loss, grads = model.loss_and_gradients(x, y, rows, 5)
    want_loss, want = reference_step(params, weights.astype(np.float64), x, y, rows, 5)
    assert loss == pytest.approx(want_loss, rel=1e-5)
    for got, expected in zip(grads.arrays(), want.arrays(), strict=True):
        assert relative(got, expected) < 1e-4


def test_a_loss_step_follows_the_reference_and_refuses_a_bad_gradient(net: TpuTabM) -> None:
    weights, x, y, rows = problem()
    seen: list[tuple[tuple[int, ...], np.dtype, bytes]] = []

    def cross_entropy(outputs: np.ndarray, index: np.ndarray) -> tuple[float, np.ndarray]:
        seen.append((outputs.shape, outputs.dtype, index.tobytes()))
        return reference.loss_and_logit_grad(outputs, y)

    net.set_weights(weights)
    w64, state = weights.astype(np.float64), reference.adam_state(weights.astype(np.float64))
    for step in range(3):
        loss = net.loss_step(x, cross_entropy, rows, step)
        expected, grads = reference_step(TINY, w64, x, y, rows, step)
        assert loss == pytest.approx(expected, rel=1e-5)
        reference.adamw_step(TINY, w64, grads, state)
    for got, want in zip(net.weights().arrays(), w64.arrays(), strict=True):
        assert relative(got, want) < 1e-4
    assert seen == [((BATCH, 3, 5), np.dtype(np.float32), rows.tobytes())] * 3
    before = [a.copy() for a in net.weights().arrays()]
    with pytest.raises(ValueError, match="gradient of shape"):
        net.loss_step(x, lambda outputs, index: (0.0, outputs[:, 0]), rows, 0)
    for got, want in zip(net.weights().arrays(), before, strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("precision", ["high", "default"])
def test_the_other_precisions_run(monkeypatch: pytest.MonkeyPatch, precision: str) -> None:
    monkeypatch.setattr(tpu_module, "PRECISION", precision)
    weights, x, y, rows = problem()
    model = TpuTabM(TINY, N_INPUTS, max_batch=BATCH)
    model.set_weights(weights)
    assert np.isfinite(model.train_step(x, y, rows, 0))


def test_the_default_accuracy_runs_and_another_accuracy_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tpu_module, "ACCURACY", "default")
    weights, x, y, rows = problem()
    model = TpuTabM(TINY, N_INPUTS, max_batch=BATCH)
    model.set_weights(weights)
    assert np.isfinite(model.train_step(x, y, rows, 0))
    monkeypatch.setattr(tpu_module, "ACCURACY", "exact")
    with pytest.raises(ValueError, match="accuracy"):
        TpuTabM(TINY, N_INPUTS, max_batch=BATCH)


def held_problem(n: int = 64, seed: int = 5) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    generator = np.random.default_rng(seed)
    x = generator.normal(size=(n, N_INPUTS)).astype(np.float32)
    y = generator.integers(0, 5, n).astype(np.int64)
    order = generator.permutation(n)
    return x, y, [order[i : i + BATCH] for i in range(0, n, BATCH)]  # six of 10 rows, then a ragged one of 4


def as_they_are(values: np.ndarray, _: int) -> np.ndarray:
    return values


@pytest.mark.parametrize("weighted", [False, True])
def test_steps_on_held_inputs_are_the_host_batches_steps_bit_for_bit(monkeypatch: pytest.MonkeyPatch,
                                                                     weighted: bool) -> None:  # fmt: skip
    monkeypatch.setattr(tpu_module, "STEPS_PER_CALL", 4)  # a run of six steps takes two calls
    x, y, batches = held_problem()
    w = np.random.default_rng(9).uniform(0.0, 2.0, size=(x.shape[0],)).astype(np.float32) if weighted else None
    if w is not None:
        w[batches[2]] = 1.0  # a batch of unit weights is the unweighted step: a run of its own
    rates = [None, 5e-3, None, 2e-3, 1e-2, None, 4e-3]
    start = perturbed(TINY)
    host = TpuTabM(TINY, N_INPUTS, max_batch=BATCH)
    host.set_weights(start)
    want = []
    for step, rows in enumerate(batches):
        host.set_learning_rate(rates[step])
        want.append(host.train_step(x[rows], y[rows], rows, step, weights=None if w is None else w[rows]))
    held = TpuTabM(TINY, N_INPUTS, max_batch=BATCH)
    held.set_weights(start)
    held.bind(resident.host_inputs(MatrixData(x, y, 5), as_they_are))
    got = held.train_rows([(rows, step, y[rows], None if w is None else w[rows], rates[step])
                           for step, rows in enumerate(batches)])  # fmt: skip
    assert got == want
    for a, b in zip(held.weights().arrays(), host.weights().arrays(), strict=True):
        np.testing.assert_array_equal(a, b)
    a_state, b_state = held.training_state()[1], host.training_state()[1]
    assert a_state.step == b_state.step == len(batches)


def test_held_inputs_refuse_what_does_not_fit() -> None:
    x, y, batches = held_problem()
    model = TpuTabM(TINY, N_INPUTS, max_batch=BATCH)
    model.set_weights(perturbed(TINY))
    with pytest.raises(RuntimeError, match="bind the inputs first"):
        model.train_rows([(batches[0], 0, y[batches[0]], None, None)])
    with pytest.raises(ValueError, match="columns"):
        model.bind(resident.host_inputs(MatrixData(x[:, :5], y, 5), as_they_are))
    model.bind(resident.host_inputs(MatrixData(x, y, 5), as_they_are))
    before = [a.copy() for a in model.weights().arrays()]
    with pytest.raises(ValueError, match="held inputs' rows"):  # checked before any step runs
        model.train_rows([(batches[0], 0, y[batches[0]], None, None), (np.array([0, 64]), 1, y[:2], None, None)])
    with pytest.raises(ValueError, match=r"1\.\.10 rows"):
        model.train_rows([(np.arange(11), 0, y[:11], None, None)])
    for got, want in zip(model.weights().arrays(), before, strict=True):
        np.testing.assert_array_equal(got, want)
    params = dataclasses.replace(TINY, encoder="gru", encoder_embed=12, encoder_hidden=10)
    encoder = TpuTabM(params, N_INPUTS, max_batch=BATCH, sequence_shape=(4, 3))
    with pytest.raises(ValueError, match="encoder"):
        encoder.bind(resident.host_inputs(MatrixData(x, y, 5), as_they_are))
