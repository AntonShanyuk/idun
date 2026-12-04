# Changelog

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
