# idun

[![PyPI](https://img.shields.io/pypi/v/idun)](https://pypi.org/project/idun/)
[![Python](https://img.shields.io/pypi/pyversions/idun)](https://pypi.org/project/idun/)
[![CI](https://github.com/AntonShanyuk/idun/actions/workflows/ci.yml/badge.svg)](https://github.com/AntonShanyuk/idun/actions/workflows/ci.yml)
[![Licence](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)

Gradient boosting, TabM and RealMLP on the GPU: Metal on Apple silicon, CUDA on NVIDIA; TabM and RealMLP also on
Google's TPU. Every fit is deterministic, and idun_gbm builds the same model, bit for bit, on the CPU, on Metal and on
CUDA.

[Getting started](docs/getting-started.md) · [Benchmarks](docs/benchmarks.md) ·
[Performance guide](docs/performance.md) · [Python API](docs/api/python-api.md) · [Changelog](CHANGELOG.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/AntonShanyuk/idun/main/docs/images/tpu-epochs-dark.svg">
  <img alt="One epoch on 5.95 million rows, lower is better. idun_tabm: TPU v5e chip 58.6 s in one bfloat16 pass (7.0 times faster than a Tesla T4) and 94.5 s with float32 products (4.4 times faster); Tesla T4 412 s; Apple M4 553 s. idun_realmlp: TPU v5e chip 56.7 s (1.35 times faster); Tesla T4 76.5 s." src="https://raw.githubusercontent.com/AntonShanyuk/idun/main/docs/images/tpu-epochs-light.svg" width="780">
</picture>

- **idun_gbm**: histogram gradient boosting with LightGBM's model and parameter names (depth-wise or leaf-wise trees,
  quantized gradients, categorical splits, custom objectives, multi-class, TreeSHAP).
- **idun_tabm**: TabM (Gorishniy et al., ICLR 2025), a parameter-efficient ensemble of MLPs, for classification,
  regression and HL-Gauss regression.
- **idun_realmlp**: RealMLP-TD (Holzmüller et al., NeurIPS 2024), as pytabkit builds it.
- **JARF**: idun_gbm behind the directions a trained idun_tabm is most sensitive to (Rauniyar 2025).

The estimators follow scikit-learn's conventions without depending on it. idun follows semantic versioning: within a
major version a public name, its parameters and their defaults stay, and a model file loads in every later release.

## Install

```bash
pip install idun                      # Apple silicon with macOS 15 or later: the Metal wheel; elsewhere the pure wheel
pip install idun nvidia-cuda-nvrtc    # Linux with an NVIDIA GPU, for backend="cuda"
pip install "idun[tpu]"               # Linux with a Google TPU, for the networks' backend="tpu" (JAX)
pip install idun-numerai              # Numerai's data, labels, scores and model uploads on top of idun
```

| platform | backends | best for |
|---|---|---|
| Apple silicon (M1 or newer), macOS 15 or later | `"metal"`; the CPU | all three learners on a Mac: 600 trees 3.9× faster than LightGBM on the M4's CPUs, TabM 2.5× Torch's MPS backend |
| Linux with an NVIDIA GPU of compute capability 7.5 or newer (a T4 and later) and NVRTC | `"cuda"`; the CPU | idun_gbm above all: 600 trees in 33.9 s on one T4, 22.7× LightGBM on the session's CPUs |
| Linux with a Google TPU and JAX's TPU runtime | `"tpu"` for idun_tabm and idun_realmlp; the CPU | the networks on large tables, seed bags of eight networks at once on a v5e-8, and Kaggle's free TPU hours: a TabM epoch 7.0× faster than on a T4 |
| Linux, Intel Macs | the CPU (`"cpu"` for idun_gbm, `"reference"` for the networks) | machines without a GPU or TPU; these backends are the references the devices are tested against, not fast paths |

> [!NOTE]
> A TPU multiplies float32 matrices in bfloat16 passes: one pass rounds each product's inputs to bfloat16, six give
> float32 products; everything else stays float32. idun_tabm takes one pass by default on the TPU, its fastest: in
> whole fits on the benchmark's data its predictions correlated 0.930 with a float32-product fit's, where a second
> float32 fit with another seed correlated 0.902. `idun.tabm.tpu.PRECISION = "highest"` gives float32 products (an epoch 94.5 s
> instead of 58.6 s). idun_realmlp uses float32 products on the TPU. A TPU fit repeats its bits run to run on one
> machine with one JAX and libtpu, and stays within the tests' tolerances of the float64 reference
> ([networks](docs/architecture/networks.md)); it is not bit for bit the CPU's or a GPU's.

Python 3.11 to 3.14 (the TPU backend 3.12 or newer). A backend that cannot run raises `idun.errors.BackendUnavailableError`; idun never picks a backend
for you. [Getting started](docs/getting-started.md) has the details, CUDA's and the TPU's included.

## A first fit

```python
from idun.gbm import GBMRegressor
from idun.jarf import JARFRegressor
from idun.realmlp import RealMLPRegressor
from idun.tabm import TabMClassifier

gbm = GBMRegressor(num_trees=300, learning_rate=0.05, backend="metal").fit(X_train, y_train)
tabm = TabMClassifier(categorical=["sector"], backend="cuda").fit(X_train, labels)  # X_train: a DataFrame
mlp = RealMLPRegressor(n_seeds=4).fit(X_train, y_train)  # a bag of four seeds, predicting their mean
jarf = JARFRegressor(num_trees=300, k=16).fit(X_train, y_train)

pred, proba = gbm.predict(X_test), tabm.predict_proba(X_test)
gbm.save("gbm.idun")  # idun.load("gbm.idun") reads any idun estimator back
```

`X` is a 2-D NumPy array, a pandas DataFrame or an Arrow table; missing values are allowed. Under the estimators,
`idun.gbm.train`, `idun.tabm.train_tabm` and `idun.realmlp.train_realmlp` take custom objectives and losses,
validation sets, callbacks, checkpoints and memory-mapped tables larger than memory.

## Speed

On 5.95 million rows ([Benchmarks](docs/benchmarks.md)): 600 trees of depth 6 on 1,040 features; an epoch of each
paper's network on 1,086 inputs (TabM: 4,096-row batches, which large tables want, against its default of 256;
RealMLP: 256-row batches, its default).

| | Apple M4, Metal | Tesla T4, CUDA | TPU v5e |
|---|---|---|---|
| idun_gbm, 600 trees | 48.0 s | **33.9 s** | no TPU backend (the host's CPUs: 525 s) |
| idun_tabm, an epoch | 553 s | 412 s | **58.6 s** on one chip, 7.0× faster than the T4 (94.5 s with float32 products: 4.4×) |
| idun_realmlp, an epoch | — | 76.5 s | **56.7 s** on one chip, 1.35× faster than the T4 |
| a seed bag of eight TabM networks, an epoch | — | — | **94.5 s** on a v5e-8, one network per chip, float32 products |

**Where the TPU pays off, and what it is compared with:** the Tesla T4 is the only GPU idun's networks have been
timed on, and it is an entry-level card from 2018 (about 8 TFLOPS in float32). Against it, a TabM epoch on one v5e
chip is 7.0× faster in the TPU's default, one bfloat16 pass (below), 4.4× with float32 products, and 3.7× faster
than the `tabm` package with Torch's fp16 autocast and `torch.compile` on the T4 (216 s); RealMLP's small 256-row
steps gain 1.35×. Current GPUs have several times the T4's throughput, and idun's CUDA kernels use float32 rather than
tensor cores, so do not read this as the TPU against GPUs in general: faster GPUs are not measured yet. Seed bags
gain most: a v5e-8 trains eight networks at once, one per chip, a TabM network as fast as alone (RealMLP's 4 to 6 %
slower), and Kaggle gives TPU v5e-8 hours free. One fit uses one chip. TabM with 256-row batches on the TPU is not
measured. idun_gbm has no TPU backend: its trees are fastest on a GPU.

Against the libraries idun reimplements, on the same machines:

| | idun | reference |
|---|---|---|
| idun_gbm, one Tesla T4 | 33.9 s | LightGBM: 769 s on 4 CPU cores, 343 s with its OpenCL build on the T4 |
| idun_gbm, Apple M4 | 48.0 s | LightGBM: 187 s on the M4's 10 CPU cores |
| idun_tabm, an epoch, Tesla T4 | 412 s | the `tabm` package on Torch, float32: 528 s |
| idun_tabm, an epoch, Apple M4 | 553 s | the `tabm` package on Torch's MPS backend: 1,386 s |
| idun_realmlp, an epoch, Tesla T4 | 76.5 s | pytabkit on Torch: 205 s |

On five public OpenML tasks the networks are within 2 % of their reference implementations' accuracy, and idun_gbm's
error is about 3 % above the CPU libraries' median at the same settings (its gradients are always quantized). The [Performance guide](docs/performance.md) has what to do with Metal,
CUDA and the TPU to get there; [Determinism and testing](docs/testing.md) has what is guaranteed, how it is tested, and what is
not tested yet.

## Documentation

- [Getting started](docs/getting-started.md)
- The learners, with every parameter: [idun_gbm](docs/learners/gbm.md), [idun_tabm](docs/learners/tabm.md),
  [idun_realmlp](docs/learners/realmlp.md), [JARF](docs/learners/jarf.md)
- [Data](docs/data.md): tables in memory and packed datasets larger than memory
- [Performance guide](docs/performance.md) and [Benchmarks](docs/benchmarks.md)
- [Determinism and testing](docs/testing.md)
- [Python API](docs/api/python-api.md) and the [architecture notes](docs/architecture/overview.md)
- [Changelog](CHANGELOG.md)

## Numerai

`idun-numerai` builds on idun's public interface: it downloads Numerai's data (`numerapi`), packs it into idun's
memory-mapped format, provides walk-forward refits for the dates you choose and the labels, and scores predictions per
era with Numerai's scoring functions in NumPy (checked against `numerai-tools`). `idun_numerai.upload` turns trained
models into the pickled predict function Numerai's model uploads run, with NumPy alone.
[`examples/numerai.py`](examples/numerai.py) walks through it.

## Contributing

Contributions are welcome, measurements on hardware we have not tested most of all: see
[CONTRIBUTING.md](CONTRIBUTING.md) for the tests, the device suites and the benchmarking rules.

## The name

> In Norse mythology Idun (Old Norse *Iðunn*, usually glossed as "ever young" or "the rejuvenating one") keeps the
> apples the gods eat to stay young; she is the wife of Bragi, the god of poetry. Snorri Sturluson's *Prose Edda*
> (13th century) and the older skaldic poem *Haustlöng* tell how the giant Thjazi, in the shape of an eagle, forced
> Loki to lure her out of Asgard and carried her off. Without her apples the gods grew old and grey, until Loki, in
> Freyja's falcon shape, flew her back as a nut in his claws; the eagle chased them, and the gods set its feathers alight
> at Asgard's walls. Her apples are often pictured as golden: gold for Metal, apples for Apple silicon.

## Licence

Apache-2.0 ([LICENSE](LICENSE)). [NOTICE](NOTICE) lists the work idun builds on, including MLX's Steel GEMM, whose
structure the networks' GEMM kernel adapts.
