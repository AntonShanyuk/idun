"""The TPU runtime: the platform, the devices, the refusals, and idun.rng's draws in JAX."""

import builtins
import math
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from idun import rng
from idun.errors import BackendUnavailableError
from idun.tpu import runtime


@pytest.fixture
def on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(runtime.PLATFORM_ENV, "cpu")
    monkeypatch.delenv(runtime.DEVICE_ENV, raising=False)


def test_the_platform_is_the_tpu_unless_the_tests_ask_for_jax_s_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(runtime.PLATFORM_ENV, raising=False)
    assert runtime.platform() == "tpu"
    monkeypatch.setenv(runtime.PLATFORM_ENV, "cpu")
    assert runtime.platform() == "cpu"
    monkeypatch.setenv(runtime.PLATFORM_ENV, "gpu")
    with pytest.raises(ValueError, match="IDUN_TPU_PLATFORM"):
        runtime.platform()


@pytest.mark.jax
@pytest.mark.usefixtures("on_cpu")
def test_the_runtime_on_jax_s_cpu_lists_its_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    found = runtime.open_runtime()
    assert found.platform == "cpu"
    assert found.device() is found.devices[0]
    assert found.device(0) is found.devices[0]
    with pytest.raises(BackendUnavailableError, match="no cpu device 5"):
        found.device(5)
    monkeypatch.setenv(runtime.DEVICE_ENV, "7")
    with pytest.raises(BackendUnavailableError, match="no cpu device 7"):
        found.device()
    described = runtime.probe()
    assert described["platform"] == "cpu"
    assert described["count"] == len(found.devices)
    assert described["versions"]["jax"]


@pytest.mark.jax
def test_no_tpu_is_a_backend_unavailable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import jax  # noqa: PLC0415

    monkeypatch.setenv(runtime.PLATFORM_ENV, "tpu")

    def none(platform: str) -> list[Any]:
        raise RuntimeError(f"Unknown backend {platform}")

    monkeypatch.setattr(jax, "devices", none)
    with pytest.raises(BackendUnavailableError, match="no tpu device"):
        runtime.open_runtime()
    monkeypatch.setattr(jax, "devices", lambda platform: [])
    with pytest.raises(BackendUnavailableError, match="lists no tpu device"):
        runtime.open_runtime()


def test_on_python_3_11_the_runtime_says_which_python_it_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "version_info", (3, 11, 9, "final", 0))
    with pytest.raises(BackendUnavailableError, match=r"Python 3\.12 or newer .* this is Python 3\.11"):
        runtime.open_runtime()


def test_without_jax_the_runtime_says_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    real = builtins.__import__

    def without_jax(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "jax" or name.startswith("jax."):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_jax)
    monkeypatch.setattr(sys, "version_info", (3, 12, 0, "final", 0))  # a Python JAX supports, whatever runs the test
    with pytest.raises(BackendUnavailableError, match=r"idun\[tpu\]"):
        runtime.open_runtime()


@pytest.mark.jax
@pytest.mark.usefixtures("on_cpu")
def test_lowbias32_and_row_bits_are_idun_rng_s() -> None:
    found = runtime.open_runtime()
    jnp = found.jnp
    values = np.random.default_rng(1).integers(0, 2**32, 4096, dtype=np.uint64)
    hashed = np.asarray(runtime.lowbias32(jnp, jnp.asarray(values.astype(np.uint32))))
    assert hashed.tolist() == [rng.lowbias32(int(v)) for v in values]
    key = rng.iteration_key(11, 4)
    bits = np.asarray(runtime.row_bits(jnp, key, jnp.arange(5000, dtype=jnp.uint32)))
    np.testing.assert_array_equal(bits, rng.uniform_bits(key, 5000))


@pytest.mark.jax
@pytest.mark.usefixtures("on_cpu")
def test_a_thread_s_chip_and_fits_over_the_chips(monkeypatch: pytest.MonkeyPatch) -> None:
    found = runtime.open_runtime()
    with runtime.on_chip(0):
        assert found.device() is found.devices[0]
        with pytest.raises(BackendUnavailableError, match="no cpu device 3"), runtime.on_chip(3):
            found.device()
        assert found.device() is found.devices[0]  # the block restored the outer chip
    seen: list[tuple[int, Any]] = []

    def fit(item: int) -> int:
        seen.append((item, found.device()))
        return item * item

    assert runtime.over_chips(range(5), fit) == [0, 1, 4, 9, 16]
    assert runtime.over_chips(range(5), fit, workers=3) == [0, 1, 4, 9, 16]
    assert {device for _, device in seen} == {found.devices[0]}  # JAX's CPU lists one device: every fit takes it
    with pytest.raises(ValueError, match="positive int"):
        runtime.over_chips(range(2), fit, workers=0)
    monkeypatch.setenv(runtime.DEVICE_ENV, "0")
    assert found.device() is found.devices[0]


FLOAT64: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "exp": np.exp,
    "log": np.log,
    "log1p": np.log1p,
    "expm1": np.expm1,
    "tanh": np.tanh,
    "sqrt": np.sqrt,
    "cos": np.cos,
    "logistic": lambda v: 0.5 * (1.0 + np.tanh(0.5 * v)),
    "erfc": lambda v: np.array([math.erfc(e) for e in v]),
    "softplus": lambda v: np.logaddexp(0.0, v),
}


@pytest.mark.parametrize(
    "platform", [pytest.param("cpu", id="jax-cpu", marks=pytest.mark.jax), pytest.param("tpu", marks=pytest.mark.tpu)]
)
def test_the_most_accurate_transcendentals_follow_float64(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    monkeypatch.setenv(runtime.PLATFORM_ENV, platform)
    found = runtime.open_runtime()
    jax = found.jax
    x = np.linspace(-12.0, 12.0, 4097, dtype=np.float32)
    ops = runtime.transcendentals(jax, "highest")
    for name in (*runtime.TRANSCENDENTALS, "softplus"):
        given = np.abs(x) + np.float32(0.01) if name in ("log", "log1p", "sqrt") else x
        want = FLOAT64[name](given.astype(np.float64))
        got = np.asarray(jax.jit(getattr(ops, name))(jax.device_put(given, found.devices[0])), np.float64)
        assert np.abs(got - want).max() <= 1e-6 * max(np.abs(want).max(), 1.0), name
    on_chip = jax.device_put(x, found.devices[0])
    slope = np.asarray(jax.jit(jax.vmap(jax.grad(ops.softplus)))(on_chip), np.float64)
    np.testing.assert_allclose(slope, FLOAT64["logistic"](x.astype(np.float64)), rtol=1e-6, atol=1e-7)
    slope = np.asarray(jax.jit(jax.vmap(jax.grad(ops.logistic)))(on_chip), np.float64)
    sigmoid = FLOAT64["logistic"]
    np.testing.assert_allclose(slope, sigmoid(x.astype(np.float64)) * sigmoid(-x.astype(np.float64)), rtol=1e-6,
                               atol=1e-7)  # fmt: skip


@pytest.mark.jax
def test_the_most_accurate_sigmoid_is_made_of_exp_and_log1p_and_holds_its_limits(on_cpu: None) -> None:
    found = runtime.open_runtime()
    jax, jnp = found.jax, found.jnp
    ops = runtime.transcendentals(jax, "highest")
    x = np.linspace(-12.0, 12.0, 4097, dtype=np.float32)
    tail = ops.exp(-ops.log1p(ops.exp(-jnp.abs(x))))
    np.testing.assert_array_equal(np.asarray(ops.logistic(x)), np.asarray(ops.exp(jnp.minimum(x, 0.0)) * tail))
    edges = np.array([-np.inf, -200.0, -0.0, 0.0, 200.0, np.inf], np.float32)
    np.testing.assert_array_equal(np.asarray(jax.jit(ops.logistic)(edges)), [0.0, 0.0, 0.5, 0.5, 1.0, 1.0])
    assert np.isnan(np.asarray(ops.logistic(np.float32(np.nan))))
    slope = np.asarray(jax.jit(jax.vmap(jax.grad(ops.logistic)))(np.array([-200.0, 0.0, 200.0], np.float32)))
    np.testing.assert_array_equal(slope, [0.0, 0.25, 0.0])


@pytest.mark.jax
def test_on_jax_s_cpu_only_erfc_and_the_sigmoid_differ_and_softplus_is_logaddexp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(runtime.PLATFORM_ENV, "cpu")
    found = runtime.open_runtime()
    jax, jnp = found.jax, found.jnp
    x = jnp.asarray(np.linspace(-12.0, 12.0, 4097, dtype=np.float32))
    positive = jnp.abs(x) + np.float32(0.01)
    highest, default = runtime.transcendentals(jax, "highest"), runtime.transcendentals(jax, "default")
    for name in runtime.TRANSCENDENTALS:
        given = positive if name in ("log", "log1p", "sqrt") else x
        same = np.array_equal(np.asarray(getattr(highest, name)(given)), np.asarray(getattr(default, name)(given)))
        assert same == (name not in ("erfc", "logistic")), name

    def logaddexp(v: Any) -> Any:
        return jnp.logaddexp(0.0, v)

    def slope(f: Any) -> np.ndarray:
        return np.asarray(jax.jit(jax.vmap(jax.grad(f)))(x))

    for ops in (highest, default):
        np.testing.assert_array_equal(np.asarray(jax.jit(ops.softplus)(x)), np.asarray(jax.jit(logaddexp)(x)))
    np.testing.assert_array_equal(slope(default.softplus), slope(logaddexp))
    np.testing.assert_array_equal(slope(highest.softplus), np.asarray(jax.jit(highest.logistic)(x)))
    with pytest.raises(ValueError, match="accuracy"):
        runtime.transcendentals(jax, "exact")
