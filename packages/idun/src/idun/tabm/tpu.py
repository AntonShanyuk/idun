"""idun_tabm on a TPU: `idun.tabm.reference`'s network in ``jax.numpy``, its gradients by ``jax.grad``, the same AdamW.

The weights, AdamW's moments and every step run on the chip in float32; the forward pass is the reference's line by
line (the BatchEnsemble blocks, the head, the temporal encoder's GRU, the piecewise-linear embeddings), the loss is
`reference.loss_and_logit_grad`'s, and JAX differentiates it. The dropout masks are the reference's draws
(`reference.dropout_masks`: ``lowbias32`` of the absolute row and the element, keyed on the host), so a step's masks do
not depend on the batch's order. Matrix products run at `PRECISION`: ``"default"``, one bfloat16 pass of the TPU's
matrix units, the fastest (``"high"`` takes three passes, ``"highest"`` six, float32 products; the float64 reference's
tolerances are the tests' at ``"highest"``). ``exp``, ``log``, ``tanh``, the sigmoid, ``erfc`` and ``sqrt`` run at
`ACCURACY` (``"highest"``: XLA's most accurate implementations, `idun.tpu.runtime.transcendentals`). A prediction's
tail (each member's softmax, the members' mean, the expected class or bin centre) is a program of its own, called on
the network's logits where they lie on the chip: compiled into one program with the network, on a TPU v5e the same
tail's predictions parted from the float64 reference by up to 6e-5, apart from it by at most 2e-7.

A fit's inputs can be held on the chip (`TpuTabM.bind`, `idun.nn.resident`): each step then sends its row indices,
labels and draws only, the chip gathers the batch (the host's bits), and `TpuTabM.train_rows` runs up to
`STEPS_PER_CALL` steps in one program call without waiting for their losses.

The contract is the networks' (docs/architecture/networks.md §3): the same fit on the same machine, with the same JAX
and libtpu, gives identical bits; against the float64 reference the results stay within the tolerances the tests
state. ``params.micro_batch`` (a Metal memory option) does not apply: a step runs its
whole batch.
"""

from collections.abc import Sequence
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

from idun import rng
from idun.nn.resident import HostInputs, gather, row_weights, runs
from idun.tabm import embeddings as emb
from idun.tabm import encoder as enc
from idun.tabm import hl_gauss, reference
from idun.tabm.params import TabMParams
from idun.tabm.reference import Loss
from idun.tpu.runtime import Runtime, lowbias32, open_runtime, transcendentals

PRECISION = "default"  # the matrix products' precision on the TPU: "default" (one bf16 pass), "high" or "highest"
ACCURACY = "highest"  # the transcendental functions' accuracy on the TPU: "highest" (XLA's most accurate) or "default"
STEPS_PER_CALL = 256  # training steps on held inputs per program call (`TpuTabM.train_rows`)

# A step on held inputs: its absolute rows, its global step, its labels, its rows' weights or None, its learning rate.
Batch = tuple[NDArray[np.integer], int, NDArray[Any], NDArray[np.floating] | None, float | None]


def _tree(weights: reference.Weights) -> dict[str, Any]:
    """Return the trainable arrays of ``weights`` as a JAX tree (float32), each group in `reference.Weights` order."""
    tree: dict[str, Any] = {
        "weight": [np.asarray(a, np.float32) for a in weights.weight],
        "r": [np.asarray(a, np.float32) for a in weights.r],
        "s": [np.asarray(a, np.float32) for a in weights.s],
        "bias": [np.asarray(a, np.float32) for a in weights.bias],
        "head": np.asarray(weights.head, np.float32),
        "head_bias": np.asarray(weights.head_bias, np.float32),
    }
    if weights.encoder is not None:
        tree["encoder"] = [np.asarray(a, np.float32) for a in weights.encoder.arrays()]
    if weights.embedding is not None:
        tree["embedding"] = [np.asarray(a, np.float32) for a in weights.embedding.arrays()]
    return tree


def _weights(tree: dict[str, Any], bins: emb.Bins | None) -> reference.Weights:
    """Return a tree's arrays as `reference.Weights` (float32 NumPy)."""

    def each(key: str) -> list[NDArray[np.floating]]:
        return [np.asarray(a, np.float32) for a in tree[key]]

    encoder = enc.EncoderWeights(*each("encoder")) if "encoder" in tree else None
    embedding = emb.EmbeddingWeights(*each("embedding")) if "embedding" in tree else None
    return reference.Weights(each("weight"), each("r"), each("s"), each("bias"), np.asarray(tree["head"], np.float32),
                             np.asarray(tree["head_bias"], np.float32), encoder, embedding, bins)  # fmt: skip


def _ordered(tree: dict[str, Any]) -> list[Any]:
    """Return the tree's arrays in `reference.Weights.arrays` order."""
    tail = [*tree.get("encoder", []), *tree.get("embedding", [])]
    return [*tree["weight"], *tree["r"], *tree["s"], *tree["bias"], tree["head"], tree["head_bias"], *tail]


def _network(jax: Any, jnp: Any, params: TabMParams, precision: Any, ops: Any) -> dict[str, Any]:  # noqa: PLR0915
    """Return the network's compiled functions for ``params`` (the shapes come with the arrays, the switches here).

    One closure per piece of the reference (the blocks, the encoder, the embeddings, the masks, the loss, AdamW), so
    each reads as its reference function does.
    """
    k, w = params.members, params.width
    threshold = round(params.dropout * (1 << rng.UNIFORM_BITS))
    keep = np.float32(1.0 / (1.0 - params.dropout))

    def dot(a: Any, b: Any, spec: str) -> Any:
        return jnp.einsum(spec, a, b, precision=precision)

    def gelu(x: Any) -> Any:
        return x * (0.5 * ops.erfc(-x / np.float32(np.sqrt(2.0))))

    def encoder(arrays: list[Any], seq: Any) -> Any:
        embed, embed_bias, w_ih, w_hh, b_ih, b_hh = arrays
        hidden = w_hh.shape[1]
        gi = dot(gelu(dot(seq, embed, "bsc,ec->bse") + embed_bias), w_ih, "bse,ge->bsg") + b_ih

        def step(h: Any, gates: Any) -> tuple[Any, None]:
            gh = dot(h, w_hh, "bh,gh->bg") + b_hh
            r = ops.logistic(gates[:, :hidden] + gh[:, :hidden])
            z = ops.logistic(gates[:, hidden : 2 * hidden] + gh[:, hidden : 2 * hidden])
            n = ops.tanh(gates[:, 2 * hidden :] + r * gh[:, 2 * hidden :])
            return (1.0 - z) * n + z * h, None

        last, _ = jax.lax.scan(step, jnp.zeros((seq.shape[0], hidden), seq.dtype), jnp.swapaxes(gi, 0, 1))
        return last

    def embedded(arrays: list[Any], bins: tuple[Any, Any, Any], x: Any) -> Any:
        linear, linear_bias, ple = arrays
        scale, shift, single = bins
        q = x[:, :, None] * scale + shift
        if q.shape[-1] > 1:
            first = jnp.minimum(q[..., :1], 1.0)
            middle = jnp.clip(q[..., 1:-1], 0.0, 1.0)
            last = jnp.where(single[None, :, None], q[..., -1:], jnp.maximum(q[..., -1:], 0.0))
            q = jnp.concatenate([first, middle, last], axis=-1)
        e = x[:, :, None] * linear + linear_bias + dot(q, ple, "bfp,fpd->bfd")
        return e.reshape(x.shape[0], -1)

    def masks(keys: Any, rows: Any) -> list[Any]:
        elements = jnp.arange(k * w, dtype=jnp.uint32)
        found = []
        for block in range(params.blocks):
            bits = lowbias32(jnp, lowbias32(jnp, keys[block] ^ rows)[:, None] ^ elements[None, :]) >> 8
            found.append(jnp.where(bits >= threshold, keep, np.float32(0.0)).reshape(rows.shape[0], k, w))
        return found

    def forward(tree: dict[str, Any], bins: Any, x: Any, mask: list[Any] | None, seq: Any) -> Any:
        if "encoder" in tree:
            x = jnp.concatenate([encoder(tree["encoder"], seq), x], axis=1)
        if "embedding" in tree:
            n = bins[0].shape[0]
            x = jnp.concatenate([embedded(tree["embedding"], bins, x[:, :n]), x[:, n:]], axis=1)
        h = jnp.broadcast_to(x[:, None, :], (x.shape[0], k, x.shape[1]))
        for i, weight in enumerate(tree["weight"]):
            z = dot(h * tree["r"][i], weight, "bjd,wd->bjw") * tree["s"][i] + tree["bias"][i]
            h = jnp.maximum(z, 0.0) if mask is None else jnp.maximum(z, 0.0) * mask[i]
        return dot(h, tree["head"], "bjw,jwc->bjc") + tree["head_bias"]

    def log_softmax(z: Any) -> Any:
        shifted = z - jax.lax.stop_gradient(z.max(axis=-1, keepdims=True))
        return shifted - ops.log(ops.exp(shifted).sum(axis=-1, keepdims=True))

    def loss(logits: Any, y: Any, weights: Any) -> Any:
        """`reference.loss_and_logit_grad`'s loss (its gradient is JAX's)."""
        b, members, outputs = logits.shape
        if params.objective == "hl_gauss":
            per_row = -(y[:, None, :] * log_softmax(logits)).sum(axis=-1).mean(axis=1)
        elif params.objective == "mse":
            per_row = ((logits - y.reshape(b, -1)[:, None, :]) ** 2).reshape(b, -1).mean(axis=1)
        else:
            targets = y.shape[1]
            log_p = log_softmax(logits.reshape(b, members, targets, outputs // targets))
            picked = jnp.take_along_axis(log_p, y[:, None, :, None], axis=-1)[..., 0]
            per_row = -picked.reshape(b, -1).mean(axis=1)
        if weights is None:
            return per_row.mean()
        total = weights.sum()
        return jnp.where(total > 0, (weights * per_row).sum() / jnp.where(total > 0, total, 1.0), 0.0)

    def adamw(tree: dict[str, Any], m: Any, v: Any, grads: dict[str, Any], lr: Any, c1: Any, c2: Any) -> Any:
        if params.gradient_clipping_norm > 0.0:
            norm = ops.sqrt(sum(jnp.sum(g * g) for g in _ordered(grads)))
            scale = jnp.minimum(1.0, np.float32(params.gradient_clipping_norm) / (norm + np.float32(1e-6)))
            grads = jax.tree.map(lambda g: g * scale, grads)
        b1, b2 = np.float32(params.beta1), np.float32(params.beta2)
        decay = 1.0 - lr * np.float32(params.weight_decay)
        m = jax.tree.map(lambda m, g: b1 * m + (1.0 - b1) * g, m, grads)
        v = jax.tree.map(lambda v, g: b2 * v + (1.0 - b2) * g * g, v, grads)
        tree = jax.tree.map(lambda p, m, v: p * decay - (lr / c1) * m / (ops.sqrt(v) / ops.sqrt(c2) + params.eps),
                            tree, m, v)  # fmt: skip
        return tree, m, v

    def train(tree: Any, m: Any, v: Any, bins: Any, x: Any, y: Any, rows: Any, keys: Any, lr: Any, c1: Any, c2: Any,
              weights: Any, seq: Any) -> Any:  # fmt: skip
        value, grads = jax.value_and_grad(lambda t: loss(forward(t, bins, x, masks(keys, rows), seq), y, weights))(tree)
        return (*adamw(tree, m, v, grads, lr, c1, c2), value)

    def steps(tree: Any, m: Any, v: Any, bins: Any, held: Any, rows: Any, y: Any, keys: Any, lr: Any, c1: Any,
              c2: Any, weights: Any, count: Any) -> Any:  # fmt: skip
        """Run the first ``count`` of the steps given, in order, each on its rows gathered from ``held``.

        ``count`` is traced, so every run of up to `STEPS_PER_CALL` steps of one batch size is the same program.
        """

        def body(i: Any, state: Any) -> Any:
            tree, m, v, losses = state
            r = rows[i]
            x = jax.lax.optimization_barrier(gather(jnp, held, r))  # the network compiles as on host batches
            w = None if weights is None else weights[i]
            tree, m, v, value = train(tree, m, v, bins, x, y[i], r.astype(jnp.uint32), keys[i], lr[i], c1[i], c2[i],
                                      w, None)  # fmt: skip
            return tree, m, v, losses.at[i].set(value)

        return jax.lax.fori_loop(0, count, body, (tree, m, v, jnp.zeros(rows.shape[0], jnp.float32)))

    def gradients(tree: Any, bins: Any, x: Any, y: Any, rows: Any, keys: Any, weights: Any, seq: Any) -> Any:
        return jax.value_and_grad(lambda t: loss(forward(t, bins, x, masks(keys, rows), seq), y, weights))(tree)

    def outputs(tree: Any, bins: Any, x: Any, rows: Any, keys: Any, seq: Any) -> Any:
        return forward(tree, bins, x, masks(keys, rows), seq)

    def pulled(tree: Any, bins: Any, x: Any, rows: Any, keys: Any, seq: Any, d_outputs: Any) -> Any:
        _, back = jax.vjp(lambda t: forward(t, bins, x, masks(keys, rows), seq), tree)
        return back(d_outputs)[0]

    def tail(logits: Any, centres: Any) -> Any:
        """Return the prediction of the inference logits, in a program apart from the network's (the module's doc)."""
        b, members, outputs_ = logits.shape
        if params.objective == "mse":
            return logits.mean(axis=1)
        targets = 1 if params.objective == "hl_gauss" else outputs_ // params.n_classes
        p = ops.exp(log_softmax(logits.reshape(b, members, targets, outputs_ // targets)))
        values = centres if params.objective == "hl_gauss" else jnp.arange(outputs_ // targets, dtype=jnp.float32)
        return (p.mean(axis=1) * values).sum(axis=-1)

    return {
        "train": jax.jit(train),
        "steps": jax.jit(steps),
        "gradients": jax.jit(gradients),
        "outputs": jax.jit(outputs),
        "pulled": jax.jit(pulled),
        "adamw": jax.jit(adamw),
        "inference": jax.jit(partial(forward, mask=None)),
        "tail": jax.jit(tail),
        "masks": jax.jit(masks),
    }


class TpuTabM:
    """TabM on a TPU chip (`idun.tabm.train.InferenceBackend`): float32, within tolerance of the reference.

    ``targets`` (K) target heads; ``sequence_shape`` ``(S, C)`` the rows' sequences of a network with an encoder;
    ``bins_shape`` ``(F, P)`` the embedded inputs of a network with piecewise-linear embeddings; ``device`` the chip.
    ``max_batch`` bounds a batch's rows.
    """

    def __init__(
        self,
        params: TabMParams,
        n_inputs: int,
        max_batch: int,
        targets: int = 1,
        sequence_shape: tuple[int, int] | None = None,
        bins_shape: tuple[int, int] | None = None,
        *,
        device: int | None = None,
    ) -> None:
        if params.objective == "hl_gauss" and targets != 1:
            raise ValueError(f"HL-Gauss trains one target; got {targets}")
        if (params.encoder == "none") != (sequence_shape is None):
            raise ValueError(f"encoder {params.encoder!r} with sequences of shape {sequence_shape}")
        if (params.num_emb_type == "none") != (bins_shape is None):
            raise ValueError(f"num_emb_type {params.num_emb_type!r} with bins of shape {bins_shape}")
        if max_batch < 1:
            raise ValueError(f"max_batch must be a positive int, got {max_batch!r}")
        self.params, self.targets, self.n_inputs, self.max_batch = params, targets, n_inputs, max_batch
        self._runtime: Runtime = open_runtime()
        self._chip = self._runtime.device(device)
        jax = self._runtime.jax
        precision = {"highest": jax.lax.Precision.HIGHEST, "high": jax.lax.Precision.HIGH,
                     "default": jax.lax.Precision.DEFAULT}[PRECISION]  # fmt: skip
        self._fns = _network(jax, self._runtime.jnp, params, precision, transcendentals(jax, ACCURACY))
        self._held: dict[str, Any] | None = None  # the inputs `bind` holds on the chip
        self._held_rows = 0
        inputs = 0 if sequence_shape is None else sequence_shape[1]
        bins = None if bins_shape is None else emb.bins_of([np.arange(bins_shape[1] + 1.0)] * bins_shape[0])
        self.set_weights(reference.init(params, n_inputs, targets, inputs, bins))
        self._rate: float | None = None
        centres = hl_gauss.centres(params.n_bins, params.hl_low, params.hl_high) if params.objective == "hl_gauss" \
            else np.zeros(1)  # fmt: skip
        self._centres = self._put(np.asarray(centres, np.float32))

    def _put(self, value: Any) -> Any:
        return self._runtime.jax.device_put(value, self._chip)

    def _bins_on_chip(self) -> Any:
        if self._bins is None:
            return None
        return tuple(self._put(a) for a in (self._bins.scale, self._bins.shift, self._bins.single))

    def set_weights(self, weights: reference.Weights) -> None:
        """Copy ``weights`` in (float32) and reset AdamW."""
        self._bins = weights.bins
        self._bins_d = self._bins_on_chip()
        self._tree = self._put(_tree(weights))
        zeros = self._runtime.jax.tree.map(self._runtime.jnp.zeros_like, self._tree)
        self._m, self._v, self._step = zeros, zeros, 0

    def weights(self) -> reference.Weights:
        """Return the current weights (float32)."""
        return _weights(self._tree, self._bins)

    def set_learning_rate(self, rate: float | None) -> None:
        """Set the next steps' learning rate (a schedule's); None is ``params.learning_rate``."""
        self._rate = rate

    def training_state(self) -> tuple[reference.Weights, reference.AdamState]:
        """Return copies of the weights and AdamW's state (float32)."""
        m = [np.asarray(a, np.float32) for a in _ordered(self._m)]
        v = [np.asarray(a, np.float32) for a in _ordered(self._v)]
        return self.weights(), reference.AdamState(m, v, self._step)

    def set_training_state(self, weights: reference.Weights, state: reference.AdamState) -> None:
        """Copy in what `training_state` returned, so that training continues exactly."""
        self.set_weights(weights)
        shaped = _tree(weights)
        leaves, structure = self._runtime.jax.tree.flatten(shaped)
        order = [id(a) for a in _ordered(shaped)]
        place = {key: i for i, key in enumerate(order)}
        m = [np.asarray(state.m[place[id(a)]], np.float32) for a in leaves]
        v = [np.asarray(state.v[place[id(a)]], np.float32) for a in leaves]
        self._m = self._put(self._runtime.jax.tree.unflatten(structure, m))
        self._v = self._put(self._runtime.jax.tree.unflatten(structure, v))
        self._step = state.step

    def _key_values(self, step: int) -> list[int]:
        return [rng.derive_key(self.params.seed, reference.DROPOUT_SALT, step, b) for b in range(self.params.blocks)]

    def _keys(self, step: int) -> Any:
        return self._put(np.asarray(self._key_values(step), np.uint32))

    def _batch(self, x: NDArray[np.floating], rows: NDArray[np.integer], seq: Any) -> tuple[Any, Any, Any]:
        x = np.asarray(x, np.float32)
        if x.ndim != 2 or x.shape[1] != self.n_inputs or not 0 < x.shape[0] <= self.max_batch:
            raise ValueError(f"need a batch of 1..{self.max_batch} rows of {self.n_inputs} inputs, got {x.shape}")
        if len(rows) != x.shape[0]:
            raise ValueError(f"{len(rows)} rows for a batch of {x.shape[0]}")
        if ("encoder" in self._tree) != (seq is not None):
            raise ValueError("a network with an encoder takes sequences, and one without takes none")
        sequences = None if seq is None else self._put(np.asarray(seq, np.float32))
        return self._put(x), self._put(np.asarray(rows, np.int64).astype(np.uint32)), sequences

    def _labels(self, y: NDArray[Any], n: int) -> Any:
        if self.params.objective == "mse":
            return np.asarray(y, np.float32).reshape(n, self.targets)
        if self.params.objective == "hl_gauss":
            return hl_gauss.labels(y, self.params.n_bins, self.params.hl_low, self.params.hl_high,
                                   self.params.hl_sigma).astype(np.float32)  # fmt: skip
        return reference.label_matrix(y, n, self.targets, self.params.n_classes).astype(np.int32)

    def _corrections(self) -> tuple[Any, Any, Any]:
        self._step += 1
        lr = self.params.learning_rate if self._rate is None else self._rate
        c1, c2 = 1 - self.params.beta1**self._step, 1 - self.params.beta2**self._step
        return np.float32(lr), np.float32(c1), np.float32(c2)

    def train_step(self, x: NDArray[np.floating], y: NDArray[Any], rows: NDArray[np.integer], step: int,
                   seq: NDArray[np.floating] | None = None,
                   weights: NDArray[np.floating] | None = None) -> float:  # fmt: skip
        """Run training step ``step`` on one batch; return its (weighted) mean loss."""
        xs, rs, seqs = self._batch(x, rows, seq)
        labels, w = self._put(self._labels(y, xs.shape[0])), self._row_weights(weights, xs.shape[0])
        self._tree, self._m, self._v, value = self._fns["train"](
            self._tree, self._m, self._v, self._bins_d, xs, labels, rs, self._keys(step), *self._corrections(), w, seqs
        )
        return float(value)

    def _row_weights(self, weights: NDArray[np.floating] | None, n: int) -> Any:
        """Return the rows' weights on the chip, or None: unit weights are the unweighted step, bit for bit."""
        found = row_weights(weights, n)
        return None if found is None else self._put(found)

    def bind(self, held: HostInputs) -> None:
        """Hold a fit's inputs on the chip: ``held`` is `idun.nn.resident.host_inputs` of the data, TabM's encoding.

        From then on `train_rows` gathers each batch on the chip from its row indices. A network with an encoder
        takes its sequences with each batch (`train_step`), so it holds no inputs.
        """
        if held.n_inputs != self.n_inputs:
            raise ValueError(f"the held inputs have {held.n_inputs} columns; this network takes {self.n_inputs}")
        if "encoder" in self._tree:
            raise ValueError("a network with an encoder takes its sequences with each batch, not held inputs")
        self._held = {name: self._put(array) for name, array in held.arrays().items()}
        self._held_rows = int(held.dense.shape[0])

    def train_rows(self, batches: Sequence[Batch]) -> list[float]:
        """Run each ``(rows, step, y, weights, rate)`` of ``batches`` in order on the held inputs; return the losses.

        ``rows`` the batch's absolute rows, ``step`` its global step (its dropout masks'), ``y`` its labels as
        `train_step` takes them, ``weights`` its rows' weights or None, ``rate`` its learning rate (None:
        ``params.learning_rate``). Each step is `train_step` on the batch the host gathers, with the chip gathering
        it. Runs of batches of one size and weighting go up as calls of up to `STEPS_PER_CALL` steps, one after
        another without waiting; the losses are read when all have run.
        """
        if self._held is None:
            raise RuntimeError("bind the inputs first")
        checked = runs(batches, self.max_batch, self._held_rows, 3)  # every batch checked before any step runs
        pending = [self._call(run[i : i + STEPS_PER_CALL]) for run in checked
                   for i in range(0, len(run), STEPS_PER_CALL)]  # fmt: skip
        return [float(value) for losses, count in pending for value in np.asarray(losses)[:count]]

    def _call(self, chunk: list[tuple[Any, ...]]) -> tuple[Any, int]:
        """Send one run of steps of one batch size and weighting; return its losses (on the chip) and its count."""
        size = len(chunk[0][0])
        rows = np.zeros((STEPS_PER_CALL, size), np.int32)
        keys = np.zeros((STEPS_PER_CALL, self.params.blocks), np.uint32)
        lr, c1, c2 = (np.zeros(STEPS_PER_CALL, np.float32) for _ in range(3))
        weighted = chunk[0][3] is not None
        weights = np.zeros((STEPS_PER_CALL, size), np.float32) if weighted else None
        labels: NDArray[Any] | None = None
        for i, (batch, step, y, w, rate) in enumerate(chunk):
            rows[i] = batch
            keys[i] = self._key_values(step)
            self._rate = rate
            lr[i], c1[i], c2[i] = self._corrections()
            label = self._labels(y, size)
            if labels is None:
                labels = np.zeros((STEPS_PER_CALL, *label.shape), label.dtype)
            labels[i] = label
            if weights is not None and w is not None:
                weights[i] = w
        self._tree, self._m, self._v, losses = self._fns["steps"](
            self._tree, self._m, self._v, self._bins_d, self._held, self._put(rows), self._put(labels),
            self._put(keys), self._put(lr), self._put(c1), self._put(c2),
            None if weights is None else self._put(weights), np.int32(len(chunk)),
        )  # fmt: skip
        return losses, len(chunk)

    def loss_and_gradients(self, x: NDArray[np.floating], y: NDArray[Any], rows: NDArray[np.integer], step: int,
                           seq: NDArray[np.floating] | None = None,
                           weights: NDArray[np.floating] | None = None) -> tuple[float, reference.Weights]:  # fmt: skip
        """Return step ``step``'s loss and gradients on one batch without changing the weights (for checks)."""
        xs, rs, seqs = self._batch(x, rows, seq)
        labels, w = self._put(self._labels(y, xs.shape[0])), self._row_weights(weights, xs.shape[0])
        value, grads = self._fns["gradients"](self._tree, self._bins_d, xs, labels, rs, self._keys(step), w, seqs)
        return float(value), _weights(grads, self._bins)

    def loss_step(self, x: NDArray[np.floating], loss: Loss, rows: NDArray[np.integer], step: int,
                  seq: NDArray[np.floating] | None = None) -> float:  # fmt: skip
        """Run training step ``step`` under the caller's ``loss`` (outputs in float32); return the loss it gave."""
        if self.params.objective == "hl_gauss":
            raise ValueError("an HL-Gauss network takes no loss")
        xs, rs, seqs = self._batch(x, rows, seq)
        keys = self._keys(step)
        outputs = np.asarray(self._fns["outputs"](self._tree, self._bins_d, xs, rs, keys, seqs), np.float32)
        value, d_outputs = reference.host_loss(loss, outputs, np.asarray(rows, np.int64))
        grads = self._fns["pulled"](self._tree, self._bins_d, xs, rs, keys, seqs, self._put(d_outputs))
        self._tree, self._m, self._v = self._fns["adamw"](self._tree, self._m, self._v, grads, *self._corrections())
        return value

    def inference_logits(
        self, x: NDArray[np.floating], seq: NDArray[np.floating] | None = None
    ) -> NDArray[np.floating]:
        """Return the inference logits ``(B, k, K · c)`` (no dropout), float32."""
        n = len(x)
        xs, _, seqs = self._batch(*self._padded(x, seq))
        return np.asarray(self._fns["inference"](self._tree, self._bins_d, xs, seq=seqs), np.float32)[:n]

    def predict(self, x: NDArray[np.floating], seq: NDArray[np.floating] | None = None) -> NDArray[np.floating]:
        """Return the expected class of each row: ``(B,)`` for one target, ``(B, K)`` for K > 1."""
        n = len(x)
        xs, _, seqs = self._batch(*self._padded(x, seq))
        logits = self._fns["inference"](self._tree, self._bins_d, xs, seq=seqs)
        found = np.asarray(self._fns["tail"](logits, self._centres), np.float32)[:n]
        return found[:, 0] if self.targets == 1 else found

    def _padded(self, x: NDArray[np.floating], seq: NDArray[np.floating] | None) -> tuple[Any, Any, Any]:
        """Pad an inference batch with zero rows to ``max_batch``.

        XLA compiles each shape apart, so one shape keeps a row's bits whatever the caller's chunks are.
        """
        x = np.asarray(x, np.float32)
        if x.ndim != 2 or x.shape[1] != self.n_inputs or not 0 < x.shape[0] <= self.max_batch:
            raise ValueError(f"need a batch of 1..{self.max_batch} rows of {self.n_inputs} inputs, got {x.shape}")
        rows = np.zeros((self.max_batch, x.shape[1]), np.float32)
        rows[: len(x)] = x
        if seq is None:
            return rows, np.zeros(self.max_batch, np.int64), None
        steps = np.asarray(seq, np.float32)
        full = np.zeros((self.max_batch, *steps.shape[1:]), np.float32)
        full[: len(steps)] = steps
        return rows, np.zeros(self.max_batch, np.int64), full

    def close(self) -> None:
        """Let go of the arrays on the chip."""
        self._tree = self._m = self._v = None
        self._held = None
