"""TpuRealMLP against the float64 reference (within tolerance; identical bits run to run), on JAX's CPU device (any
machine) and on a TPU (``-m tpu``)."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from idun.nn import resident
from idun.nn.inputs import MatrixData
from idun.realmlp import reference as ref
from idun.realmlp import tpu as tpu_module
from idun.realmlp.params import RealMLPParams
from idun.realmlp.tpu import TpuRealMLP
from idun.tpu import runtime

SMALL = RealMLPParams(blocks=3, hidden=64, frequencies=4, embed=3, dropout=0.2, seed=6, learning_rate=0.01, n_classes=5,
                      epochs=5, init_rows=3986)  # fmt: skip
OWN = dataclasses.replace(SMALL, own_last_block=True)
N_INPUTS, BATCH = 9, 20


@pytest.fixture(
    params=[pytest.param("cpu", id="jax-cpu", marks=pytest.mark.jax), pytest.param("tpu", marks=pytest.mark.tpu)],
    autouse=True,
)
def platform(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv(runtime.PLATFORM_ENV, str(request.param))
    monkeypatch.delenv(runtime.DEVICE_ENV, raising=False)
    return str(request.param)


def problem(n_targets: int | None = None, params: RealMLPParams = SMALL
            ) -> tuple[ref.Weights, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    generator = np.random.default_rng(5)
    x = generator.normal(size=(200, N_INPUTS))
    c = ref.preprocess(params, ref.fit_preprocess(x), x)
    weights = ref.init(params, c, n_targets or 1)
    for array in weights.arrays():
        array[...] = array + generator.normal(0, 0.1, array.shape)
    y = generator.integers(0, 5, BATCH if n_targets is None else (BATCH, n_targets))
    return weights.astype(np.float32), c[:BATCH].astype(np.float32), y, np.arange(900, 900 + BATCH, dtype=np.int64)


def relative(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-30))


def reference_step(params: RealMLPParams, w64: ref.Weights, c: np.ndarray, y: np.ndarray, rows: np.ndarray, step: int,
                   t: float, weights: np.ndarray | None = None) -> tuple[float, ref.Weights]:  # fmt: skip
    logits, cache = ref.forward(w64, c.astype(np.float64), ref.dropout_masks(params, step, t, rows, np.float64),
                                params.act)  # fmt: skip
    loss, d_logits = ref.loss_and_logit_grad(params, logits, y, weights)
    return loss, ref.backward(w64, cache, d_logits, params.act)


def test_inference_and_gradients_follow_the_reference() -> None:
    weights, c, y, rows = problem()
    net = TpuRealMLP(SMALL, N_INPUTS, BATCH)
    net.set_weights(weights)
    assert all(np.array_equal(a, b) for a, b in zip(net.weights().arrays(), weights.arrays(), strict=True))
    w64 = weights.astype(np.float64)
    assert relative(net.inference_logits(c), ref.forward(w64, c.astype(np.float64), None)[0]) < 1e-5
    loss, grads = net.loss_and_gradients(c, y, rows, step=4, t=0.3)
    want_loss, want = reference_step(SMALL, w64, c, y, rows, 4, 0.3)
    assert loss == pytest.approx(want_loss, rel=1e-5)
    for got, expected in zip(grads.arrays(), want.arrays(), strict=True):
        assert got.shape == expected.shape
        assert relative(got, expected) < 1e-5


def test_weighted_gradients_follow_the_reference_and_unit_weights_are_unweighted() -> None:
    weights, c, y, rows = problem()
    w = np.random.default_rng(4).choice(np.array([0.0, 0.5, 1.0, 2.0], np.float32), len(rows))
    net = TpuRealMLP(SMALL, N_INPUTS, BATCH)
    net.set_weights(weights)
    loss, grads = net.loss_and_gradients(c, y, rows, 4, 0.3, weights=w)
    want_loss, want = reference_step(SMALL, weights.astype(np.float64), c, y, rows, 4, 0.3, w)
    assert loss == pytest.approx(want_loss, rel=1e-5)
    for got, expected in zip(grads.arrays(), want.arrays(), strict=True):
        assert relative(got, expected) < 1e-5
    plain = net.loss_and_gradients(c, y, rows, 4, 0.3)[1].arrays()
    for one, other in zip(net.loss_and_gradients(c, y, rows, 4, 0.3, np.ones(BATCH, np.float32))[1].arrays(), plain,
                          strict=True):  # fmt: skip
        np.testing.assert_array_equal(one, other)
    loss, grads = net.loss_and_gradients(c, y, rows, 4, 0.3, weights=np.zeros(BATCH, np.float32))
    assert loss == 0.0
    assert not any(a.any() for a in grads.arrays())
    with pytest.raises(ValueError, match="do not fit"):
        net.train_step(c, y, rows, 4, 0.3, weights=w[:-1])


@pytest.mark.parametrize(("act", "sizes"), [("mish", ()), ("relu", ()), ("selu", (128, 64, 192))])
def test_each_activation_and_unequal_widths_follow_the_reference(act: str, sizes: tuple[int, ...]) -> None:
    params = dataclasses.replace(SMALL, act=act, blocks=3, hidden=256, hidden_sizes=sizes) if sizes else \
        dataclasses.replace(SMALL, act=act)  # fmt: skip
    weights, c, y, rows = problem(params=params)
    net = TpuRealMLP(params, N_INPUTS, BATCH)
    net.set_weights(weights)
    loss, grads = net.loss_and_gradients(c, y, rows, 4, 0.3)
    want_loss, want = reference_step(params, weights.astype(np.float64), c, y, rows, 4, 0.3)
    assert loss == pytest.approx(want_loss, rel=1e-5)
    for got, expected in zip(grads.arrays(), want.arrays(), strict=True):
        assert relative(got, expected) < 1e-5


def test_training_steps_are_reference_adam_and_repeat_their_bits() -> None:
    weights, c, y, rows = problem()
    runs = []
    last = None
    for _ in range(2):
        net = TpuRealMLP(SMALL, N_INPUTS, BATCH)
        net.set_weights(weights)
        losses = [net.train_step(c, y, rows, step, t) for step, t in enumerate((0.1, 0.4, 0.8))]
        runs.append((losses, [a.tobytes() for a in net.weights().arrays()], net.predict(c).tobytes()))
        last = net
    assert runs[0] == runs[1]
    w64 = weights.astype(np.float64)
    state = ref.adam_state(w64)
    for step, t in enumerate((0.1, 0.4, 0.8)):
        ref.adam_step(SMALL, w64, reference_step(SMALL, w64, c, y, rows, step, t)[1], state, t)
    assert last is not None
    for got, expected in zip(last.weights().arrays(), w64.arrays(), strict=True):
        assert relative(got, expected) < 1e-4
    want = ref.predict(ref.forward(w64, c.astype(np.float64), None)[0])
    assert relative(last.predict(np.concatenate([c] * 4)), np.concatenate([want] * 4)) < 1e-5


@pytest.mark.parametrize(("n_targets", "params"), [(3, SMALL), (3, OWN)])
def test_k_targets_follow_the_reference(n_targets: int, params: RealMLPParams) -> None:
    weights, c, y, rows = problem(n_targets, params)
    net = TpuRealMLP(params, N_INPUTS, BATCH, n_targets=n_targets)
    net.set_weights(weights)
    w64 = weights.astype(np.float64)
    loss, grads = net.loss_and_gradients(c, y, rows, 4, 0.3)
    want_loss, want = reference_step(params, w64, c, y, rows, 4, 0.3)
    assert loss == pytest.approx(want_loss, rel=1e-5)
    for got, expected in zip(grads.arrays(), want.arrays(), strict=True):
        assert relative(got, expected) < 1e-5
    pred = net.predict(c)
    assert pred.shape == (BATCH, n_targets)
    assert relative(pred, ref.predict(ref.forward(w64, c.astype(np.float64), None)[0], n_targets)) < 1e-5


def test_regression_follows_the_reference() -> None:
    params = dataclasses.replace(SMALL, n_classes=1, objective="mse")
    generator = np.random.default_rng(8)
    x = generator.normal(size=(200, N_INPUTS))
    c = ref.preprocess(params, ref.fit_preprocess(x), x)
    weights = ref.init(params, c, 1)
    for array in weights.arrays():
        array[...] = array + generator.normal(0, 0.1, array.shape)
    weights = weights.astype(np.float32)
    c, y = c[:BATCH].astype(np.float32), generator.normal(size=BATCH).astype(np.float32)
    rows = np.arange(300, 300 + BATCH, dtype=np.int64)
    net = TpuRealMLP(params, N_INPUTS, BATCH)
    net.set_weights(weights)
    loss, grads = net.loss_and_gradients(c, y, rows, 2, 0.3)
    want_loss, want = reference_step(params, weights.astype(np.float64), c, y, rows, 2, 0.3)
    assert loss == pytest.approx(want_loss, rel=1e-5)
    for got, expected in zip(grads.arrays(), want.arrays(), strict=True):
        assert relative(got, expected) < 1e-4
    want_pred = ref.predict(ref.forward(weights.astype(np.float64), c.astype(np.float64), None)[0], None, "mse")
    np.testing.assert_allclose(net.predict(c), want_pred, atol=1e-4)


def test_categorical_embeddings_follow_the_reference() -> None:
    generator = np.random.default_rng(8)
    params, categories = dataclasses.replace(SMALL, embedding_size=5), (6, 3)
    numeric = ref.preprocess(SMALL, ref.fit_preprocess(generator.normal(size=(200, N_INPUTS))),
                             generator.normal(size=(BATCH, N_INPUTS)))  # fmt: skip
    codes = np.column_stack([generator.integers(0, m, BATCH) for m in categories])
    c = np.concatenate([numeric, codes], axis=1).astype(np.float32)
    weights = ref.init(params, c.astype(np.float64), categories=categories)
    for array in weights.arrays():
        array[...] = array + generator.normal(0, 0.1, array.shape)
    weights = weights.astype(np.float32)
    y, rows = generator.integers(0, 5, BATCH), np.arange(300, 300 + BATCH, dtype=np.int64)
    net = TpuRealMLP(params, N_INPUTS + 2, BATCH, categories=categories)
    net.set_weights(weights)
    assert all(np.array_equal(a, b) for a, b in zip(net.weights().arrays(), weights.arrays(), strict=True))
    loss, grads = net.loss_and_gradients(c, y, rows, 4, 0.3)
    want_loss, want = reference_step(params, weights.astype(np.float64), c, y, rows, 4, 0.3)
    assert loss == pytest.approx(want_loss, rel=1e-5)
    for got, expected in zip(grads.arrays(), want.arrays(), strict=True):
        assert got.shape == expected.shape
        assert relative(got, expected) < 1e-5
    assert relative(net.predict(c), ref.predict(ref.forward(weights.astype(np.float64), c.astype(np.float64),
                                                            None)[0])) < 1e-5  # fmt: skip
    bad = c.copy()
    bad[0, -1] = 3.0  # input 1 has 3 levels
    with pytest.raises(ValueError, match="level codes"):
        net.train_step(bad, y, rows, 4, 0.3)
    with pytest.raises(ValueError, match="categories"):
        net.set_weights(ref.init(SMALL, c.astype(np.float64)[:, :-2]).astype(np.float32))


def test_bad_arguments_raise() -> None:
    weights, c, y, rows = problem()
    net = TpuRealMLP(SMALL, N_INPUTS, BATCH)
    with pytest.raises(RuntimeError, match="set_weights first"):
        net.predict(c)
    net.set_weights(weights)
    with pytest.raises(ValueError, match="rows of 9 inputs"):
        net.predict(c[:, :3])
    with pytest.raises(ValueError, match="at most 20"):
        net.train_step(np.concatenate([c, c]), np.concatenate([y, y]), np.arange(40), 0, 0.1)
    with pytest.raises(ValueError, match=r"classes 0 \.\. 4"):
        net.train_step(c, y + 5, rows, 0, 0.1)
    with pytest.raises(ValueError, match="max_batch"):
        TpuRealMLP(SMALL, N_INPUTS, 0)
    with pytest.raises(ValueError, match="own_last_block"):
        TpuRealMLP(OWN, N_INPUTS, BATCH)
    with pytest.raises(ValueError, match="categories"):
        TpuRealMLP(SMALL, 2, BATCH, categories=(3, 4))
    with pytest.raises(ValueError, match="outputs"):
        TpuRealMLP(SMALL, N_INPUTS, BATCH, n_targets=2).set_weights(weights)
    with pytest.raises(ValueError, match="last hidden block"):
        TpuRealMLP(OWN, N_INPUTS, BATCH, n_targets=3).set_weights(problem(3, SMALL)[0])
    net.close()


@pytest.mark.parametrize("precision", ["high", "default"])
def test_the_other_precisions_run(monkeypatch: pytest.MonkeyPatch, precision: str) -> None:
    monkeypatch.setattr(tpu_module, "PRECISION", precision)
    weights, c, y, rows = problem()
    net = TpuRealMLP(SMALL, N_INPUTS, BATCH)
    net.set_weights(weights)
    assert np.isfinite(net.train_step(c, y, rows, 0, 0.2))


def test_the_default_accuracy_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tpu_module, "ACCURACY", "default")
    weights, c, y, rows = problem()
    net = TpuRealMLP(SMALL, N_INPUTS, BATCH)
    net.set_weights(weights)
    assert np.isfinite(net.train_step(c, y, rows, 0, 0.2))


def test_a_seed_bag_on_the_chips_is_the_seeds_one_by_one(nn_cache: Path) -> None:
    from idun.data import PackedDataset  # noqa: PLC0415
    from idun.realmlp import train as rt  # noqa: PLC0415
    from idun_numerai.inputs import classes as numerai_classes  # noqa: PLC0415

    data = PackedDataset.open(nn_cache, binning="r1")
    params = dataclasses.replace(SMALL, epochs=1, batch_size=32, init_rows=64)
    labels = numerai_classes(data.target)
    bag = rt.train_realmlp_seeds(params, data, rows=slice(0, 150), backend="tpu", seeds=(1, 2, 3), classes=labels)
    side = rt.train_realmlp_seeds(params, data, rows=slice(0, 150), backend="tpu", seeds=(1, 2, 3), workers=2,
                                  classes=labels)  # fmt: skip
    for seed, one, two in zip((1, 2, 3), bag, side, strict=True):
        alone = rt.train_realmlp(dataclasses.replace(params, seed=seed), data, rows=slice(0, 150), backend="tpu",
                                 classes=labels)  # fmt: skip
        for a, b, c in zip(one.weights.arrays(), two.weights.arrays(), alone.weights.arrays(), strict=True):
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, c)


def held_problem(n: int = 70) -> tuple[ref.Weights, np.ndarray, np.ndarray, list[np.ndarray]]:
    generator = np.random.default_rng(12)
    x = generator.normal(size=(n, N_INPUTS))
    c = ref.preprocess(SMALL, ref.fit_preprocess(x), x)
    weights = ref.init(SMALL, c, 1)
    for array in weights.arrays():
        array[...] = array + generator.normal(0, 0.1, array.shape)
    order = generator.permutation(n)
    batches = [order[i : i + BATCH] for i in range(0, n, BATCH)]  # three of 20 rows, then a ragged one of 10
    return weights.astype(np.float32), c.astype(np.float32), generator.integers(0, 5, n).astype(np.int64), batches


def as_they_are(values: np.ndarray, _: int) -> np.ndarray:
    return values


@pytest.mark.parametrize("weighted", [False, True])
def test_steps_on_held_inputs_are_the_host_batches_steps_bit_for_bit(monkeypatch: pytest.MonkeyPatch,
                                                                     weighted: bool) -> None:  # fmt: skip
    monkeypatch.setattr(tpu_module, "STEPS_PER_CALL", 2)  # a run of three steps takes two calls
    weights, c, y, batches = held_problem()
    w = np.random.default_rng(9).uniform(0.0, 2.0, size=(len(c),)).astype(np.float32) if weighted else None
    if w is not None:
        w[batches[1]] = 1.0  # a batch of unit weights is the unweighted step: a run of its own
    steps = [(rows, 10 + i, (10 + i) / 40, y[rows], None if w is None else w[rows]) for i, rows in enumerate(batches)]
    host = TpuRealMLP(SMALL, N_INPUTS, BATCH)
    host.set_weights(weights)
    want = [host.train_step(c[rows], label, rows, step, t, weights=row_w) for rows, step, t, label, row_w in steps]
    held = TpuRealMLP(SMALL, N_INPUTS, BATCH)
    held.set_weights(weights)
    held.bind(resident.host_inputs(MatrixData(c, y, 5), as_they_are))
    assert held.train_rows(steps) == want
    for a, b in zip(held.weights().arrays(), host.weights().arrays(), strict=True):
        np.testing.assert_array_equal(a, b)


def test_held_inputs_refuse_what_does_not_fit() -> None:
    weights, c, y, batches = held_problem()
    net = TpuRealMLP(SMALL, N_INPUTS, BATCH)
    net.set_weights(weights)
    with pytest.raises(RuntimeError, match="bind the inputs first"):
        net.train_rows([(batches[0], 0, 0.0, y[batches[0]], None)])
    with pytest.raises(ValueError, match="columns"):
        net.bind(resident.host_inputs(MatrixData(c[:, :4], y, 5), as_they_are))
    net.bind(resident.host_inputs(MatrixData(c, y, 5), as_they_are))
    before = [a.copy() for a in net.weights().arrays()]
    with pytest.raises(ValueError, match="held inputs' rows"):  # checked before any step runs
        net.train_rows([(batches[0], 0, 0.0, y[batches[0]], None), (np.array([0, 70]), 1, 0.1, y[:2], None)])
    for got, want in zip(net.weights().arrays(), before, strict=True):
        np.testing.assert_array_equal(got, want)
    categorical = TpuRealMLP(dataclasses.replace(SMALL, embedding_size=5), N_INPUTS + 1, BATCH, categories=(3,))
    bad = np.concatenate([c, np.full((len(c), 1), 3.0, np.float32)], axis=1)  # a code past the 3 levels
    with pytest.raises(ValueError, match="level codes"):
        categorical.bind(resident.host_inputs(MatrixData(bad, y, 5), as_they_are))


def test_a_seed_bag_takes_one_chip_a_network_unless_told(monkeypatch: pytest.MonkeyPatch, nn_cache: Path) -> None:
    from idun.data import PackedDataset  # noqa: PLC0415
    from idun.realmlp import train as rt  # noqa: PLC0415

    asked: list[int | None] = []

    def recorded(work: list[int], fit: object, workers: int | None = None) -> list[None]:
        asked.append(workers)
        return [None for _ in work]

    monkeypatch.setattr(rt, "over_chips", recorded)
    data = PackedDataset.open(nn_cache, binning="r1")
    for workers in (None, 3):
        rt.train_realmlp_seeds(SMALL, data, rows=slice(0, 150), backend="tpu", seeds=(1, 2), workers=workers)
    assert asked == [None, 3]
