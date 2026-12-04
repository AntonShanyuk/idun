"""idun_realmlp on a TPU: `idun.realmlp.reference`'s network in ``jax.numpy``, its gradients by ``jax.grad``.

The weights, Adam's moments and every step run on the chip in float32: the embedding (periodic features, the
categorical table), the front scale, the hidden blocks with their parametric activations and dropout, the output
layer (block-diagonal for an own last block), the label-smoothed cross-entropy or the squared error, and pytabkit's
Adam with its per-array learning-rate and weight-decay factors at the schedules' training fraction
(`reference.adam_step`). JAX differentiates the loss. The dropout masks are the reference's draws
(`reference.dropout_masks`), keyed on the host. Matrix products run at `PRECISION`, and ``cos``, ``tanh``, ``exp``,
``log`` and the rest at `ACCURACY` (`idun.tpu.runtime.transcendentals`). Inference runs on blocks of
`PREDICT_ROWS` rows, so a row's prediction is the same bits however the caller chunks the rows.

A fit's preprocessed inputs can be held on the chip (`TpuRealMLP.bind`, `idun.nn.resident`): each step then sends
its row indices, labels and draws only, the chip gathers the batch (the host's bits), and `TpuRealMLP.train_rows`
runs up to `STEPS_PER_CALL` steps in one program call without waiting for their losses.

The contract is the networks' (docs/architecture/networks.md §3): identical bits run to run on one machine with one
JAX and libtpu, and the float64 reference's results within the tolerances the tests state.
"""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from idun import rng
from idun.nn.resident import HostInputs, gather, runs
from idun.realmlp import reference as ref
from idun.realmlp.device import check_own
from idun.realmlp.params import RealMLPParams
from idun.tpu.runtime import Runtime, lowbias32, open_runtime, transcendentals

PRECISION = "highest"  # the matrix products' precision on the TPU: "highest", "high" or "default" (bf16 passes)
ACCURACY = "highest"  # the transcendental functions' accuracy on the TPU: "highest" (XLA's most accurate) or "default"
PREDICT_ROWS = 4096  # inference runs on blocks of this many rows (the last padded): a row's bits never depend on how
# the caller chunks its rows, since XLA compiles each shape apart
STEPS_PER_CALL = 1024  # training steps on held inputs per program call (`TpuRealMLP.train_rows`)

# A step on held inputs: its absolute rows, its global step, its training fraction, its labels, its rows' weights or
# None.
Batch = tuple[NDArray[np.integer], int, float, NDArray[Any], NDArray[np.floating] | None]


def _network(jax: Any, jnp: Any, params: RealMLPParams, blocks: int, levels: tuple[int, ...], own: int,  # noqa: PLR0915
             precision: Any, ops: Any) -> dict[str, Any]:  # fmt: skip
    """Return the network's compiled functions: arrays in `reference.Weights.arrays` order, a list.

    One closure per piece of the reference (the embedding and blocks, the masks, the loss, Adam), so each reads as its
    reference function does.
    """
    widths = params.widths
    starts = np.concatenate([[0], np.cumsum(levels)[:-1]]).astype(np.int32) if levels else np.zeros(0, np.int32)
    factors = ref.factors(params, blocks, table=bool(levels))
    two_pi = np.float32(2.0 * math.pi)

    def activation(v: Any) -> Any:
        if params.act == "mish":
            return v * ops.tanh(ops.softplus(v))
        if params.act == "relu":
            return jnp.maximum(v, 0.0)
        negative = np.float32(ref.SELU_ALPHA) * ops.expm1(jnp.minimum(v, 0.0))
        return np.float32(ref.SELU_SCALE) * jnp.where(v > 0, v, negative)

    def forward(arrays: list[Any], c: Any, masks: list[Any] | None) -> Any:
        w1, b1, w2, b2, scale = arrays[:5]
        weight, bias, act = arrays[5 : 5 + blocks], arrays[5 + blocks : 5 + 2 * blocks], arrays[5 + 2 * blocks :]
        out, out_bias = act[blocks], act[blocks + 1]
        g = len(levels)
        numeric = c[:, : c.shape[1] - g]
        arg = two_pi * numeric[:, :, None] * w1 + b1
        e = jnp.einsum("bfq,fqe->bfe", ops.cos(arg), w2, precision=precision) + b2
        parts = [e.reshape(c.shape[0], -1), numeric]
        if g:
            codes = c[:, c.shape[1] - g :].astype(jnp.int32) + starts
            parts.append(act[blocks + 2][codes].reshape(c.shape[0], -1))
        h = jnp.concatenate(parts, axis=1) * scale
        for i in range(blocks):
            w = weight[i]
            pre = jnp.dot(h, w, precision=precision) / np.float32(math.sqrt(w.shape[0])) + bias[i]
            mixed = pre + (activation(pre) - pre) * act[i]
            if masks is not None:
                mask = masks[i]
                if mask.shape[1] != mixed.shape[1]:  # an own last block repeats its mask for every target
                    mask = jnp.tile(mask, (1, mixed.shape[1] // mask.shape[1]))
                mixed = mixed * mask
            h = mixed
        units = out.shape[0]
        if own == 1:
            return jnp.dot(h, out, precision=precision) / np.float32(math.sqrt(units)) + out_bias
        classes = out.shape[1] // own
        logits = jnp.einsum("bku,ukc->bkc", h.reshape(h.shape[0], own, units), out.reshape(units, own, classes),
                            precision=precision)  # fmt: skip
        return (logits / np.float32(math.sqrt(units))).reshape(h.shape[0], own * classes) + out_bias

    def masks(keys: Any, rows: Any, threshold: Any, keep: Any) -> list[Any]:
        found = []
        for block, width in enumerate(widths):
            elements = jnp.arange(width, dtype=jnp.uint32)
            bits = lowbias32(jnp, lowbias32(jnp, keys[block] ^ rows)[:, None] ^ elements[None, :]) >> 8
            found.append(jnp.where(bits >= threshold, keep, np.float32(0.0)))
        return found

    def loss(logits: Any, y: Any, weights: Any) -> Any:
        b = logits.shape[0]
        if params.objective == "mse":
            per_row = ((logits - y.reshape(b, -1)) ** 2).mean(axis=1)
        else:
            k = y.shape[1]
            classes = logits.shape[1] // k
            smooth = np.float32(params.label_smoothing)
            target = smooth / classes + (1.0 - smooth) * jax.nn.one_hot(y, classes, dtype=jnp.float32)
            z = logits.reshape(b, k, classes)
            shifted = z - jax.lax.stop_gradient(z.max(axis=2, keepdims=True))
            log_p = shifted - ops.log(ops.exp(shifted).sum(axis=2, keepdims=True))
            per_row = -(log_p * target).sum(axis=2).mean(axis=1)
        if weights is None:
            return per_row.mean()
        total = weights.sum()
        return jnp.where(total > 0, (weights * per_row).sum() / jnp.where(total > 0, total, 1.0), 0.0)

    def adam(arrays: list[Any], m: list[Any], v: list[Any], grads: list[Any], lr: Any, wd: Any, c1: Any,
             c2: Any) -> Any:  # fmt: skip
        b1, b2 = np.float32(params.beta1), np.float32(params.beta2)
        found: tuple[list[Any], list[Any], list[Any]] = ([], [], [])
        for p, g, mi, vi, (f_lr, f_wd) in zip(arrays, grads, m, v, factors, strict=True):
            decayed = p * (1.0 - wd * lr * np.float32(f_wd * f_wd * f_lr * f_lr)) if f_wd != 0.0 else p
            first = b1 * mi + (1.0 - b1) * g
            second = b2 * vi + (1.0 - b2) * g * g
            step = (lr * np.float32(f_lr) / c1) * first / (ops.sqrt(second) / ops.sqrt(c2) + np.float32(params.eps))
            for store, value in zip(found, (decayed - step, first, second), strict=True):
                store.append(value)
        return found

    def train(arrays: Any, m: Any, v: Any, c: Any, y: Any, rows: Any, keys: Any, threshold: Any, keep: Any, lr: Any,
              wd: Any, c1: Any, c2: Any, weights: Any) -> Any:  # fmt: skip
        def objective(a: Any) -> Any:
            return loss(forward(a, c, masks(keys, rows, threshold, keep)), y, weights)

        value, grads = jax.value_and_grad(objective)(arrays)
        return (*adam(arrays, m, v, grads, lr, wd, c1, c2), value)

    def steps(arrays: Any, m: Any, v: Any, held: Any, rows: Any, y: Any, keys: Any, threshold: Any, keep: Any,
              lr: Any, wd: Any, c1: Any, c2: Any, weights: Any, count: Any) -> Any:  # fmt: skip
        """Run the first ``count`` of the steps given, in order, each on its rows gathered from ``held``.

        ``count`` is traced, so every run of up to `STEPS_PER_CALL` steps of one weighting is the same program.
        """

        def body(i: Any, state: Any) -> Any:
            arrays, m, v, losses = state
            r = rows[i]
            c = jax.lax.optimization_barrier(gather(jnp, held, r))  # the network compiles as on host batches
            w = None if weights is None else weights[i]
            arrays, m, v, value = train(arrays, m, v, c, y[i], r.astype(jnp.uint32), keys[i], threshold[i], keep[i],
                                        lr[i], wd[i], c1[i], c2[i], w)  # fmt: skip
            return arrays, m, v, losses.at[i].set(value)

        return jax.lax.fori_loop(0, count, body, (arrays, m, v, jnp.zeros(rows.shape[0], jnp.float32)))

    def gradients(arrays: Any, c: Any, y: Any, rows: Any, keys: Any, threshold: Any, keep: Any, weights: Any) -> Any:
        return jax.value_and_grad(lambda a: loss(forward(a, c, masks(keys, rows, threshold, keep)), y, weights))(arrays)

    def predict(arrays: Any, c: Any) -> Any:
        logits = forward(arrays, c, None)
        if params.objective == "mse":
            return logits
        k = logits.shape[1] // params.n_classes
        z = logits.reshape(logits.shape[0], k, params.n_classes)
        p = ops.exp(z - z.max(axis=2, keepdims=True))
        p = p / p.sum(axis=2, keepdims=True)
        return (p * jnp.arange(params.n_classes, dtype=jnp.float32)).sum(axis=2)

    return {"train": jax.jit(train), "steps": jax.jit(steps), "gradients": jax.jit(gradients),
            "predict": jax.jit(predict), "inference": jax.jit(lambda arrays, c: forward(arrays, c, None))}  # fmt: skip


class TpuRealMLP:
    """RealMLP on a TPU chip (`idun.realmlp.train.Backend`): float32, within tolerance of the reference.

    ``n_targets`` as for `MetalRealMLP` (None: one target); ``categories`` the level counts of the categorical inputs,
    the last of the ``n_inputs``; ``device`` the chip. ``max_batch`` bounds a training batch's rows.
    """

    def __init__(self, params: RealMLPParams, n_inputs: int, max_batch: int, n_targets: int | None = None,
                 categories: tuple[int, ...] | list[int] = (), *, device: int | None = None) -> None:  # fmt: skip
        check_own(params, n_targets)
        if max_batch < 1:
            raise ValueError(f"max_batch must be a positive int, got {max_batch!r}")
        if any(m < 1 for m in categories) or len(categories) >= n_inputs:
            raise ValueError(f"categories must be positive level counts of the last of the inputs, at least one "
                             f"numeric input before them; got {list(categories)}")  # fmt: skip
        self.params, self.n_targets, self.n_inputs, self.max_batch = params, n_targets, n_inputs, max_batch
        self.categories = tuple(categories)
        self._runtime: Runtime = open_runtime()
        self._chip = self._runtime.device(device)
        jax = self._runtime.jax
        precision = {"highest": jax.lax.Precision.HIGHEST, "high": jax.lax.Precision.HIGH,
                     "default": jax.lax.Precision.DEFAULT}[PRECISION]  # fmt: skip
        own = (n_targets or 1) if params.own_last_block else 1
        ops = transcendentals(jax, ACCURACY)
        self._fns = _network(jax, self._runtime.jnp, params, len(params.widths), self.categories, own, precision, ops)
        self._arrays: list[Any] | None = None
        self._template: ref.Weights | None = None
        self._held: dict[str, Any] | None = None  # the inputs `bind` holds on the chip
        self._held_rows = 0

    def _put(self, value: Any) -> Any:
        return self._runtime.jax.device_put(value, self._chip)

    def set_weights(self, weights: ref.Weights) -> None:
        """Copy ``weights`` in (float32) and reset Adam."""
        if weights.out.shape[-1] != self.params.n_classes * (self.n_targets or 1):
            raise ValueError(f"the output layer has {weights.out.shape[-1]} outputs; this backend has "
                             f"{self.n_targets or 1} targets of {self.params.n_classes} classes")  # fmt: skip
        own = (self.n_targets or 1) if self.params.own_last_block else 1
        if ref.own_targets(weights) != own:
            raise ValueError(f"the last hidden block has {weights.act[-1].size} units; this backend's has "
                             f"{own} x {self.params.widths[-1]}")  # fmt: skip
        if weights.levels != self.categories:
            raise ValueError(f"the weights embed categories {list(weights.levels)}; this backend's are "
                             f"{list(self.categories)}")  # fmt: skip
        self._template = weights
        self._arrays = self._put([np.asarray(a, np.float32) for a in weights.arrays()])
        zeros = [self._runtime.jnp.zeros_like(a) for a in self._arrays]
        self._m, self._v, self._step = zeros, list(zeros), 0

    def _ready(self) -> list[Any]:
        if self._arrays is None:
            raise RuntimeError("set_weights first: RealMLP's initialisation needs the init rows")
        return self._arrays

    def weights(self) -> ref.Weights:
        """Return the current weights (float32)."""
        return self._as_weights(self._ready())

    def _as_weights(self, arrays: list[Any]) -> ref.Weights:
        """Return arrays in `reference.Weights.arrays` order as `reference.Weights` (float32), the layout set's."""
        template = self._template
        if template is None:
            raise RuntimeError("set_weights first: RealMLP's initialisation needs the init rows")
        a = [np.asarray(x, np.float32) for x in arrays]
        n = len(template.weight)
        table = a[5 + 3 * n + 2] if template.table is not None else None
        return ref.Weights(a[0], a[1], a[2], a[3], a[4], a[5 : 5 + n], a[5 + n : 5 + 2 * n], a[5 + 2 * n : 5 + 3 * n],
                           a[5 + 3 * n], a[5 + 3 * n + 1], table, template.categories)  # fmt: skip

    def _inputs(self, c: NDArray[np.floating]) -> Any:
        return self._put(self._checked(c))

    def _checked(self, c: NDArray[np.floating]) -> NDArray[np.float32]:
        """Return preprocessed rows as float32, or raise ``ValueError`` unless they fit the network."""
        c = np.asarray(c, np.float32)
        if c.ndim != 2 or c.shape[1] != self.n_inputs or c.shape[0] < 1:
            raise ValueError(f"need rows of {self.n_inputs} inputs, got {c.shape}")
        if self.categories:
            codes = c[:, self.n_inputs - len(self.categories) :]
            whole = codes.astype(np.int64)
            if not np.array_equal(whole, codes) or ((whole < 0) | (whole >= np.array(self.categories))).any():
                raise ValueError(f"the last {len(self.categories)} inputs must be the categorical inputs' level "
                                 "codes, 0 .. levels - 1")  # fmt: skip
        return c

    def _draws(self, step: int, t: float) -> tuple[list[int], np.uint32, np.float32, float, float]:
        """Return step ``step``'s dropout keys, threshold and keep factor, and its rate and decay multipliers.

        At training fraction ``t`` (the schedules').
        """
        keys = [rng.derive_key(self.params.seed, ref.DROPOUT_SALT, step, b) for b in range(len(self.params.widths))]
        lr_mult, drop_mult, wd_mult = ref.multipliers(self.params, t)
        p = self.params.dropout * drop_mult
        return keys, np.uint32(round(p * (1 << rng.UNIFORM_BITS))), np.float32(1.0 / (1.0 - p)), lr_mult, wd_mult

    def _step_inputs(self, step: int, t: float) -> tuple[Any, ...]:
        keys, threshold, keep, lr_mult, wd_mult = self._draws(step, t)
        return self._put(np.asarray(keys, np.uint32)), threshold, keep, lr_mult, wd_mult

    def _adam_scalars(self, lr_mult: float, wd_mult: float) -> tuple[np.float32, np.float32, np.float32, np.float32]:
        """Count a step; return its learning rate, weight decay and Adam's bias corrections."""
        self._step += 1
        lr = np.float32(self.params.learning_rate * lr_mult)
        wd = np.float32(self.params.weight_decay * wd_mult)
        return lr, wd, np.float32(1 - self.params.beta1**self._step), np.float32(1 - self.params.beta2**self._step)

    def _labels(self, y: NDArray[Any], n: int) -> Any:
        if self.params.objective == "mse":
            return np.asarray(y, np.float32).reshape(n, -1)
        labels = np.asarray(y, np.int64).reshape(n, -1)
        if labels.size and not (labels.min() >= 0 and labels.max() < self.params.n_classes):
            raise ValueError(f"labels must be integer classes 0 .. {self.params.n_classes - 1}")
        return labels.astype(np.int32)

    def _row_weights(self, weights: NDArray[np.floating] | None, n: int) -> Any:
        """Return the rows' weights on the chip, or None: unit weights are the unweighted step, bit for bit."""
        if weights is None:
            return None
        found = np.asarray(weights, np.float32)
        if found.shape != (n,):
            raise ValueError(f"weights {found.shape} do not fit {n} rows")
        return None if bool((found == 1.0).all()) else self._put(found)

    def train_step(
        self, c: NDArray[np.floating], y: NDArray[Any], rows: NDArray[np.integer], step: int, t: float,
        weights: NDArray[np.floating] | None = None,
    ) -> float:  # fmt: skip
        """Run training step ``step`` at training fraction ``t`` on one preprocessed batch; return its mean loss."""
        arrays = self._ready()
        cs = self._inputs(c)
        n = cs.shape[0]
        if n > self.max_batch or len(rows) != n:
            raise ValueError(f"a batch of {n} rows with {len(rows)} row indices; at most {self.max_batch}")
        keys, threshold, keep, lr_mult, wd_mult = self._step_inputs(step, t)
        lr, wd, c1, c2 = self._adam_scalars(lr_mult, wd_mult)
        self._arrays, self._m, self._v, value = self._fns["train"](
            arrays, self._m, self._v, cs, self._put(self._labels(y, n)),
            self._put(np.asarray(rows, np.int64).astype(np.uint32)), keys, threshold, keep, lr, wd, c1, c2,
            self._row_weights(weights, n),
        )  # fmt: skip
        return float(value)

    def bind(self, held: HostInputs) -> None:
        """Hold a fit's preprocessed inputs on the chip.

        ``held`` is `idun.nn.resident.host_inputs` of the data under the model's preprocessing (`idun.realmlp.train`).
        From then on `train_rows` gathers each batch on the chip from its row indices. Categorical inputs come in a
        matrix (a packed dataset has none); their codes are checked here, every row's.
        """
        if held.n_inputs != self.n_inputs:
            raise ValueError(f"the held inputs have {held.n_inputs} columns; this network takes {self.n_inputs}")
        if self.categories:
            if held.codes is not None:
                raise ValueError("categorical inputs come in a matrix: a packed dataset has none")
            self._checked(held.dense)
        self._held = {name: self._put(array) for name, array in held.arrays().items()}
        self._held_rows = int(held.dense.shape[0])

    def train_rows(self, batches: Sequence[Batch]) -> list[float]:
        """Run each ``(rows, step, t, y, weights)`` of ``batches`` in order on the held inputs; return the losses.

        ``rows`` the batch's absolute rows, ``step`` its global step, ``t`` its training fraction, ``y`` its labels as
        `train_step` takes them, ``weights`` its rows' weights or None. Each step is `train_step` on the batch the
        host gathers, with the chip gathering it. Runs of batches of one size and weighting go up as calls of up to
        `STEPS_PER_CALL` steps, one after another without waiting; the losses are read when all have run.
        """
        if self._held is None:
            raise RuntimeError("bind the inputs first")
        self._ready()
        checked = runs(batches, self.max_batch, self._held_rows, 4)  # every batch checked before any step runs
        pending = [self._call(run[i : i + STEPS_PER_CALL]) for run in checked
                   for i in range(0, len(run), STEPS_PER_CALL)]  # fmt: skip
        return [float(value) for losses, count in pending for value in np.asarray(losses)[:count]]

    def _call(self, chunk: list[tuple[Any, ...]]) -> tuple[Any, int]:
        """Send one run of steps of one batch size and weighting; return its losses (on the chip) and its count."""
        size = len(chunk[0][0])
        rows = np.zeros((STEPS_PER_CALL, size), np.int32)
        keys = np.zeros((STEPS_PER_CALL, len(self.params.widths)), np.uint32)
        threshold = np.zeros(STEPS_PER_CALL, np.uint32)
        keep, lr, wd, c1, c2 = (np.zeros(STEPS_PER_CALL, np.float32) for _ in range(5))
        weights = np.zeros((STEPS_PER_CALL, size), np.float32) if chunk[0][4] is not None else None
        labels: NDArray[Any] | None = None
        for i, (batch, step, t, y, w) in enumerate(chunk):
            rows[i] = batch
            keys[i], threshold[i], keep[i], lr_mult, wd_mult = self._draws(step, t)
            lr[i], wd[i], c1[i], c2[i] = self._adam_scalars(lr_mult, wd_mult)
            label = self._labels(y, size)
            if labels is None:
                labels = np.zeros((STEPS_PER_CALL, *label.shape), label.dtype)
            labels[i] = label
            if weights is not None and w is not None:
                weights[i] = w
        self._arrays, self._m, self._v, losses = self._fns["steps"](
            self._ready(), self._m, self._v, self._held, self._put(rows), self._put(labels), self._put(keys),
            self._put(threshold), self._put(keep), self._put(lr), self._put(wd), self._put(c1), self._put(c2),
            None if weights is None else self._put(weights), np.int32(len(chunk)),
        )  # fmt: skip
        return losses, len(chunk)

    def loss_and_gradients(self, c: NDArray[np.floating], y: NDArray[Any], rows: NDArray[np.integer], step: int,
                           t: float, weights: NDArray[np.floating] | None = None
                           ) -> tuple[float, ref.Weights]:  # fmt: skip
        """Return step ``step``'s loss and gradients on one batch without changing the weights (for checks)."""
        cs = self._inputs(c)
        keys, threshold, keep, _, _ = self._step_inputs(step, t)
        value, grads = self._fns["gradients"](
            self._ready(), cs, self._put(self._labels(y, cs.shape[0])),
            self._put(np.asarray(rows, np.int64).astype(np.uint32)), keys, threshold, keep,
            self._row_weights(weights, cs.shape[0]),
        )  # fmt: skip
        return float(value), self._as_weights(grads)

    def _blocks(self, name: str, c: NDArray[np.floating]) -> NDArray[np.float32]:
        """Run ``name`` on blocks of `PREDICT_ROWS` rows, the last padded with zeros (a valid code for every input)."""
        arrays = self._ready()
        rows = self._checked(c)
        found = []
        for start in range(0, len(rows), PREDICT_ROWS):
            block = np.zeros((PREDICT_ROWS, rows.shape[1]), np.float32)
            part = rows[start : start + PREDICT_ROWS]
            block[: len(part)] = part
            found.append(np.asarray(self._fns[name](arrays, self._put(block)), np.float32)[: len(part)])
        return np.concatenate(found)

    def predict(self, c: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return the expected class of each preprocessed row: ``(n,)``, or ``(n, K)`` for K targets."""
        found = self._blocks("predict", c)
        return found[:, 0] if self.n_targets is None else found

    def inference_logits(self, c: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return the inference logits ``(n, K · C)`` of preprocessed rows (no dropout), float32."""
        return self._blocks("inference", c)

    def close(self) -> None:
        """Let go of the arrays on the chip."""
        self._arrays = None
        self._held = None
