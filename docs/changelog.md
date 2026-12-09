# Changelog

## 2.2.1 (2026-12-09)

- **idun_realmlp: the initialisation embeds its rows a block at a time** (`idun.realmlp.reference.embed_rows`, at
  most `INIT_ELEMENTS` cosine arguments a block): the same weights, bit for bit. Its host memory now grows with the
  init rows' embedded inputs, `init_rows · (embed + 1) · F` float64 values, instead of two
  `init_rows · F · frequencies` arrays. With 1,150 inputs and the default embedding, its traced peak on 40,000 init
  rows fell from 12.0 GiB to 1.7 GiB (2.2.0: 3.0 GiB at 10,000 rows, growing in proportion), and 200,000 init rows
  take 8.4 GiB, so a seed bag with a large `init_rows`, which on a TPU initialises one network a chip at once, no
  longer runs out of host memory.
- **idun-numerai**: requires idun 2.2.1.

## 2.2.0 (2026-12-08)

- **idun_gbm: codes of up to 16 levels.** `Dataset(..., codes=[...], code_levels=7)` and the estimators'
  `code_levels` (5 by default, 2 to 16) take code columns of 0 .. `code_levels` − 1, so septiles, deciles or any small
  integer column up to 16 levels use the 4-bit codes' histograms instead of the numeric path. The GPU kernels of codes
  are compiled for 5, 8 and 16 cells; a code takes the narrowest that holds its levels, and a fit does not depend on
  the width. Five-level codes keep their kernels and their bits; a `Dataset`'s binning id and `spec()` change only
  when `code_levels` is not 5. `BinnedData` may carry `code_levels` (5 without it). A 5-class fit on 950,000 rows of
  1,150 seven-level columns took 51 ms a tree as codes against 93 ms as numeric columns on a Tesla T4, 129 against
  140 ms on an Apple M1 (where codes wider than five cells skip the bitmask path).
- **idun_tabm and idun_realmlp on a TPU**: a fit's inputs are encoded on the host in chunks of 65,536 rows
  (`idun.nn.resident.ENCODE_ROWS`) into one float32 array, the same bits; a large matrix no longer takes several
  whole float64 copies of itself per fit, which made a seed bag of one network a chip run out of host memory.
- **Python 3.11**: both packages install on Python 3.11 to 3.14 (NumPy 2.4 or newer; idun-numerai SciPy 1.17 or
  newer). `backend="tpu"` needs Python 3.12 (JAX 0.12 does): on 3.11 the `tpu` extra brings nothing and the backend
  raises `BackendUnavailableError` naming the Python it needs.
- **CUDA 11**: NVRTC 11 (`libnvrtc.so.11.2`, as the `nvidia-cuda-nvrtc-cu11` wheel and the CUDA 11 toolkit install
  it) is found like 12 and 13. Every CUDA test passes on a T4 with NVRTC 11.8 (`pip install
  nvidia-cuda-nvrtc-cu11==11.8.89`; under a CUDA 13 driver), but it compiles the kernels about ten times slower than
  NVRTC 13 (10 to 15 s each time a backend is made).
- **idun-numerai**: requires idun 2.2.0; Python 3.11 too.

## 2.1.0 (2026-12-04)

- **idun_tabm and idun_realmlp on a TPU**: `backend="tpu"` runs the networks on a Google TPU through JAX
  (`pip install "idun[tpu]"`): the float64 reference's network in float32, its gradients by JAX's differentiation, the
  same AdamW and dropout draws, identical bits run to run with one JAX and libtpu. Against the reference they stay
  within the tests' tolerances (on a TPU, the predictions of a network with several target heads and HL-Gauss's within
  1e-4). A fit's inputs are held on the chip and its steps go up in runs of one program call; a seed bag trains one
  network a chip. idun_tabm's matrix products run in one bfloat16 pass by default (`idun.tabm.tpu.PRECISION`):
  on one TPU v5e chip a 6-million-row epoch at 4,096-row batches took 58.6 s, 94.5 s with float32 products, against
  412 s on a T4; idun_realmlp's run in float32 (56.7 s; 76.5 s on a T4).
- **idun_gbm** and **JARF** have no TPU backend; on a TPU host idun_gbm's CPU backend runs on the host's cores. The
  CPU, Metal and CUDA backends are unchanged, bit for bit.
- **Documentation**: the README shows each learner's speed on an Apple M4, a Tesla T4 and a TPU v5e chip, with a
  chart and which platform suits what; the benchmarks page has the TPU's rows, the performance guide a TPU section.
- **idun-numerai**: requires idun 2.1.0; nothing else changed.

## 2.0.1 (2026-11-18)

- **idun_gbm**: a seed bag fitted side by side (`train_seeds` with `workers` > 1) no longer aborts the process when
  its fits use `extra_trees` or a validation set. Each fit ran numba's parallel loops on the host from its own thread
  (the thresholds' draws, the validation scores), and numba's workqueue threading layer, the only one numba has on a
  Mac without OpenMP or TBB, ends the process when two threads run parallel loops at once. idun's parallel loops now
  take turns. The models are the same, bit for bit.
- **Build**: idun's sdist builds with macOS SDKs older than 26; 2.0.0's did not compile its Metal 4 check there.
  The 2.0.0 wheels were not affected.
- **idun-numerai**: requires idun 2.0.1; nothing else changed.

## 2.0.0 (2026-11-18)

- **idun_gbm**: histogram gradient boosting with LightGBM's model and parameter names, on the CPU, Metal and CUDA,
  every backend building the same trees bit for bit. Depth-wise and leaf-wise trees, quantized gradients, LightGBM's
  categorical splits and regularisers (`lambda_l1`, `lambda_l2`, `min_gain_to_split`, `min_sum_hessian_in_leaf`,
  `max_delta_step`), `extra_trees` and `feature_fraction_bynode`, second-order splits for Newton objectives
  (`second_order`), custom objectives (`Objective`, `NewtonObjective`), binary classification (`GBMClassifier`,
  `LogLoss`) and multi-class boosting (`train_multiclass`, `Softmax`), sample weights, validation sets with early
  stopping and callbacks, continued fits (`init_model`), seed bags (`train_seeds`, one fit per GPU on CUDA), lockstep
  fits that share each pass over the data (`train_many`), and TreeSHAP contributions and leaf indices
  (`Booster.predict_contributions`, `Booster.predict_leaves`).
- **idun_tabm**: TabM (Gorishniy et al., ICLR 2025) on Metal, CUDA and a float64 reference: classification,
  regression and HL-Gauss regression, piecewise-linear embeddings of the numeric inputs, gradient clipping,
  learning-rate schedules, sample weights, validation with patience, checkpoints that resume bit for bit, a loss and a
  batch plan of the caller's, a temporal encoder (`encoder="gru"`, `Sequences`), bfloat16 storage and micro-batches.
- **idun_realmlp**: RealMLP-TD (Holzmüller et al., NeurIPS 2024) as pytabkit builds it, on Metal, CUDA and a float64
  reference: its schedules and learning-rate factors, the activation (`act`), `hidden_sizes`, categorical embeddings,
  pytabkit's preprocessing subsample (`init_rows=0`), sample weights, validation and seed bags.
- **JARF** (`idun.jarf`): idun_gbm behind the directions a trained idun_tabm is most sensitive to, as one estimator
  (`JARFRegressor`) and as its pieces (`idun.tabm.fit_directions`, `idun.jarf.extend`, `idun.jarf.keep`).
- **Data**: `idun.Dataset` for tables in memory (numeric, 4-bit code and categorical columns; LightGBM's `max_bin` and
  `subsample_for_bin`), and packed datasets for tables larger than memory (`idun.data.PackedWriter`,
  `idun.data.PackedDataset`), memory-mapped and wrapped by Metal without a copy.
- **Estimators**: `GBMRegressor`, `GBMClassifier`, `TabMClassifier`, `TabMRegressor`, `RealMLPClassifier`,
  `RealMLPRegressor` and `JARFRegressor` follow scikit-learn's conventions without depending on it; `idun.load` reads
  any saved estimator back.
- **idun-numerai**: Numerai's data downloaded and packed (`idun_numerai.data.build_cache`, with the target, the refit
  dates and the purge as arguments), walk-forward refits, labels, Numerai's per-era scoring functions in NumPy
  (`idun_numerai.score`), and model uploads that run with NumPy alone (`idun_numerai.upload`).
- **Platforms**: Python 3.12 to 3.14. Metal on Apple silicon with macOS 15 or later; CUDA on Linux with an NVIDIA GPU
  of compute capability 7.5 or newer and NVRTC; the CPU everywhere.
