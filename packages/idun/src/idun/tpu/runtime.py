"""JAX on the TPU: the devices a TPU backend runs on, and the draws of `idun.rng` as JAX computes them.

`backend="tpu"` asks for this runtime by name; nothing selects it. It needs JAX with its TPU runtime
(``pip install "idun[tpu]"``) and a TPU, else `open_runtime` raises `BackendUnavailableError`. With the environment
variable ``IDUN_TPU_PLATFORM=cpu`` the TPU backends run on JAX's CPU device instead: the tests use it to run the TPU
code on any machine, and their results are held to the same contracts there.

A backend made without a chip takes the one `on_chip` set for its thread, else ``IDUN_TPU_DEVICE``'s, else chip 0.
`over_chips` runs a seed bag's fits side by side, one a chip. `transcendentals` gives the networks their ``exp``,
``log``, ``tanh`` and the rest at the accuracy they ask XLA for.
"""

import os
import queue
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from importlib import metadata
from types import ModuleType, SimpleNamespace
from typing import Any, TypeVar

from idun.errors import BackendUnavailableError

PLATFORM_ENV = "IDUN_TPU_PLATFORM"
DEVICE_ENV = "IDUN_TPU_DEVICE"
PLATFORMS = ("tpu", "cpu")
INSTALL = 'pip install "idun[tpu]"'
ACCURACIES = ("highest", "default")  # `transcendentals`: XLA's most accurate implementations, or its own choice
TRANSCENDENTALS = ("exp", "log", "log1p", "expm1", "tanh", "logistic", "erfc", "sqrt", "cos")
_LOCAL = threading.local()  # .chip: the chip `on_chip` set for this thread


@dataclass(frozen=True)
class Runtime:
    """JAX, its numpy, the platform the TPU backends run on and its devices."""

    jax: ModuleType
    jnp: ModuleType
    platform: str
    devices: tuple[Any, ...]

    def device(self, index: int | None = None) -> Any:
        """Return the device ``index`` (when None: `on_chip`'s for this thread, else ``$IDUN_TPU_DEVICE``'s, else 0)."""
        if index is None:
            index = getattr(_LOCAL, "chip", None)
        if index is None:
            index = int(os.environ.get(DEVICE_ENV, "0"))
        if not 0 <= index < len(self.devices):
            raise BackendUnavailableError(f"no {self.platform} device {index}: JAX lists {len(self.devices)}")
        return self.devices[index]


def platform() -> str:
    """Return the platform the TPU backends run on: ``"tpu"``, or ``"cpu"`` with ``$IDUN_TPU_PLATFORM=cpu``."""
    found = os.environ.get(PLATFORM_ENV, "tpu")
    if found not in PLATFORMS:
        raise ValueError(f"${PLATFORM_ENV} must be one of {PLATFORMS}, got {found!r}")
    return found


def open_runtime() -> Runtime:
    """Import JAX and find the platform's devices; `BackendUnavailableError` when either is missing."""
    where = platform()
    if sys.version_info < (3, 12):
        found = f"{sys.version_info[0]}.{sys.version_info[1]}"
        raise BackendUnavailableError(
            f"backend='tpu' needs Python 3.12 or newer (JAX 0.12 does); this is Python {found}"
        )
    try:
        import jax  # noqa: PLC0415  (an optional dependency, imported when a TPU backend is asked for)
        import jax.numpy as jnp  # noqa: PLC0415
    except ImportError as error:
        raise BackendUnavailableError(f"backend='tpu' needs JAX: {INSTALL}") from error
    try:
        devices = tuple(jax.devices(where))
    except RuntimeError as error:
        raise BackendUnavailableError(f"JAX finds no {where} device ({error}); a TPU needs {INSTALL}") from error
    if not devices:
        raise BackendUnavailableError(f"JAX lists no {where} device")
    return Runtime(jax=jax, jnp=jnp, platform=where, devices=devices)


def probe() -> dict[str, Any]:
    """Describe the runtime: the platform, its devices, JAX's and libtpu's versions."""
    found = open_runtime()
    versions: dict[str, str | None] = {}
    for name in ("jax", "jaxlib", "libtpu"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "platform": found.platform,
        "devices": [str(device.device_kind) for device in found.devices],
        "count": len(found.devices),
        "versions": versions,
    }


def lowbias32(jnp: ModuleType, x: Any) -> Any:
    """`idun.rng.lowbias32` on a ``uint32`` array: XLA's unsigned multiply wraps around as the hash needs."""
    x = x ^ (x >> 16)
    x = x * jnp.uint32(0x7FEB352D)
    x = x ^ (x >> 15)
    x = x * jnp.uint32(0x846CA68B)
    return x ^ (x >> 16)


def row_bits(jnp: ModuleType, key: int, rows: Any) -> Any:
    """`idun.rng.row_bits` of ``uint32`` absolute rows: ``lowbias32(key ^ row) >> 8``."""
    return lowbias32(jnp, jnp.uint32(key) ^ rows) >> 8


def transcendentals(jax: ModuleType, accuracy: str) -> SimpleNamespace:
    """Return ``jax.lax``'s functions `TRANSCENDENTALS` names at ``accuracy``, and ``softplus`` made of them.

    XLA may implement each of these functions in more than one way, of different accuracy. ``"highest"`` asks for its
    most accurate implementation (``jax.lax.AccuracyMode.HIGHEST``), ``"default"`` lets XLA choose; where XLA has one
    implementation the two are the same bits (on JAX's CPU device, every one of them but ``erfc``). At ``"highest"``
    the sigmoid, ``logistic(v)``, is ``exp(min(v, 0)) * exp(-log1p(exp(-|v|)))`` of the most accurate ``exp`` and
    ``log1p``, its derivative ``logistic(v) * logistic(-v)``: on a TPU v5e within 3.1 float32 ulps of the sigmoid,
    where XLA's logistic at either accuracy is 91 ulps off near -18.
    ``softplus(v)`` is ``jax.numpy.logaddexp(0, v)``'s formula, ``max(v, 0) + log1p(exp(-|v|))``, and its
    derivative, ``logistic(v)``, over these functions.
    """
    if accuracy not in ACCURACIES:
        raise ValueError(f"accuracy must be one of {ACCURACIES}, got {accuracy!r}")
    lax = jax.lax
    mode = lax.AccuracyMode.HIGHEST if accuracy == "highest" else None
    ops = {name: partial(getattr(lax, name), accuracy=mode) for name in TRANSCENDENTALS}
    if accuracy == "highest":
        ops["logistic"] = _logistic(jax, ops)

    def value(v: Any) -> Any:
        return lax.max(v, lax.full_like(v, 0)) + ops["log1p"](ops["exp"](lax.neg(lax.abs(v))))

    def derivative(primals: tuple[Any], tangents: tuple[Any]) -> tuple[Any, Any]:
        (v,), (t,) = primals, tangents
        return softplus(v), t * ops["logistic"](v)

    softplus = jax.custom_jvp(value)
    softplus.defjvp(derivative)
    return SimpleNamespace(**ops, softplus=softplus)


def _logistic(jax: ModuleType, ops: dict[str, Any]) -> Any:
    """Return the sigmoid of ``ops``' ``exp`` and ``log1p`` (`transcendentals` at ``"highest"``), with no division."""
    lax = jax.lax

    def value(v: Any) -> Any:
        tail = ops["exp"](lax.neg(ops["log1p"](ops["exp"](lax.neg(lax.abs(v))))))
        return ops["exp"](lax.min(v, lax.full_like(v, 0))) * tail

    def derivative(primals: tuple[Any], tangents: tuple[Any]) -> tuple[Any, Any]:
        (v,), (t,) = primals, tangents
        return logistic(v), t * logistic(v) * logistic(lax.neg(v))

    logistic = jax.custom_jvp(value)
    logistic.defjvp(derivative)
    return logistic


@contextmanager
def on_chip(index: int) -> Iterator[None]:
    """Make the TPU backends this thread makes inside the block take chip ``index`` when they are given none."""
    previous = getattr(_LOCAL, "chip", None)
    _LOCAL.chip = index
    try:
        yield
    finally:
        _LOCAL.chip = previous


T = TypeVar("T")
R = TypeVar("R")


def over_chips(work: Sequence[T], fit: Callable[[T], R], workers: int | None = None) -> list[R]:
    """Run ``fit`` on each item of ``work``, ``workers`` side by side on the chips in turn; the results in order.

    ``workers`` None takes one a chip (every chip of the platform). Each fit runs in a thread of its own, inside
    `on_chip` of the chip it holds; a chip is handed to the next fit when one ends.
    """
    chips = len(open_runtime().devices)
    workers = chips if workers is None else workers
    if workers < 1:
        raise ValueError(f"workers must be a positive int, got {workers!r}")
    if workers == 1:
        with on_chip(0):
            return [fit(item) for item in work]
    free: queue.SimpleQueue[int] = queue.SimpleQueue()
    for worker in range(workers):
        free.put(worker % chips)

    def run(item: T) -> R:
        chip = free.get()
        try:
            with on_chip(chip):
                return fit(item)
        finally:
            free.put(chip)

    with ThreadPoolExecutor(max_workers=min(workers, len(work))) as pool:
        return list(pool.map(run, work))
