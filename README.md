# PhysCache

Code for the paper

> **PhysCache: Training-Free Physics-Aware KV Cache Compression for Spatiotemporal Forecasting**
> [Keonvin Park](https://arxiv.org/search/cs?searchtype=author&query=Park,+K),
> [Yeonseok Lee](https://arxiv.org/search/cs?searchtype=author&query=Lee,+Y)
> arXiv:[2612.48432](https://arxiv.org/abs/2612.48432) [cs.LG] — Machine Learning (cs.LG)
> <https://arxiv.org/abs/2612.48432>

PhysCache compresses the key–value cache of an autoregressive spatiotemporal Transformer without
changing its weights: every cached token gets a utility that mixes a *physical* importance score
(temporal change, spatial gradient, governing-equation residual) with its attention relevance, the
most recent blocks are protected, and only the best `B` tokens are kept. See [Citation](#citation)
for a BibTeX entry.

This repository contains

1. **a sandbox reproduction** — the method, the baselines and controls of Section 3.4, the
   counterfactual oracle protocol of Section 3.7 and four training-free *symbolic filter* extensions
   on a self-contained 2D advection–reaction–diffusion simulator. Measured results:
   [`RESULTS.md`](RESULTS.md);
2. **a GPU execution path** — device selection with CPU fallback, TF32, automatic mixed precision
   (`bf16` / `fp16` / `fp32`), a preallocated KV cache and DataLoader pipelines, written for an
   NVIDIA L4 (24 GB) but not specific to it;
3. **a real-world weather pipeline** — ERA5 from WeatherBench 2 on latitude–longitude grids with
   area-weighted metrics, the effective advection–diffusion residual of Eq. 13 on the sphere, and an
   end-to-end experiment script;
4. **a GPU memory / latency profiler** with scale sweeps.

**What has been run.** Everything in `RESULTS.md` was measured on a CPU with the simulator. Parts 2–4
were developed on a machine without a GPU and without access to the WeatherBench 2 bucket: they are
covered by unit tests, by CPU and `meta`-device execution and by smoke tests on a synthetic
latitude–longitude series, but **no number from real ERA5 data or from a GPU is reported in this
repository yet**. The commands below produce them.

Why ERA5 matters here: in the simulator the wind is hidden from the forecaster so that history is
needed at all, which means wind information exists only in the roughly 30 % of patches where something
moves — a setting that structurally favours a physics-aware cache. In ERA5 the wind is part of the
observed state and the whole globe is dynamically active, so that advantage is absent.

## Quick start

```bash
pip install -r requirements.txt
pytest                                            # 121 tests (3 need a CUDA device and are skipped without one)

# simulator experiments (CPU is enough; with the shipped checkpoints about 10 + 5 minutes)
python scripts/run_sandbox_hypotheses.py          # H1-H5
python scripts/run_symbolic_extensions.py         # symbolic-filter ablation, clean vs. noisy

# ERA5 pipeline and profiler: functional checks without any download (under a minute on a CPU)
python scripts/run_era5_experiments.py --smoke-test
python scripts/benchmark_gpu.py --smoke-test
```

## ERA5 on an NVIDIA L4

### 1. Prepare the data

```bash
# 32 x 64 (5.625 deg), daily means of the 6-hourly fields, 1979-2023: T2m, U10, V10   (~0.4 GiB)
python scripts/prepare_era5.py --resolution 32x64 --frequency daily

# 121 x 240 (1.5 deg, with poles)                                                       (~5.7 GiB)
python scripts/prepare_era5.py --resolution 121x240 --frequency daily

# optional: keep the 6-hourly resolution, add pressure-level channels
python scripts/prepare_era5.py --resolution 32x64 --frequency 6h \
    --variables 2m_temperature 10m_u_component_of_wind 10m_v_component_of_wind temperature@850 geopotential@500
```

`prepare_era5.py` reads the public WeatherBench 2 Zarr stores anonymously (`python
scripts/prepare_era5.py --list` prints them), averages to daily means, stores latitudes south to
north and writes `data/era5/era5_<H>x<W>_<frequency>/{fields.npy, times.npy, meta.json}`. The stores
hold one time step per chunk, so a build reads tens of thousands of small objects; an interrupted
build can simply be restarted. Alternatives:

* `--source "/path/*.nc"` or `--source /path/store.zarr` converts local NetCDF / Zarr files that are
  already on the target grid (CDS short names `t2m`, `u10`, `v10`, `valid_time`, `lat` / `lon` are
  recognised; either latitude order is accepted; nothing is regridded);
* `run_era5_experiments.py --data-path <cache dir | .npz | .npy | NetCDF | Zarr>` uses such a source
  directly, and `--download` builds a missing cache on the fly.

### 2. Train, freeze, calibrate, evaluate

```bash
# 32 x 64, context L = 90 days, rollout K = 30 days, lead times 1 / 5 / 10 / 15 / 30 days
python scripts/run_era5_experiments.py --resolution 32x64 --frequency daily \
    --device cuda --amp bf16 --num-workers 4

# 121 x 240: the south-pole row is dropped (120 x 240), patch 8 -> N = 450 tokens per day
python scripts/run_era5_experiments.py --resolution 121x240 --patch 8 \
    --batch-size 2 --grad-frames 4 --train-K 4 --eval-batch-size 4 --max-eval-windows 48 \
    --calib-windows 8 --calib-search coordinate --device cuda --amp bf16 --num-workers 4
```

One run does the following and writes `results/era5_<H>x<W>_<frequency>.json` and `..._tables.md`:

| Step | What happens |
|---|---|
| splits | train 1979–2017, validation 2018–2019, test 2020–2023 (`--train-years`, `--val-years`, `--test-years`); a forecast window never crosses a split |
| statistics | area-weighted channel mean / std, min / max, calendar climatology and the 5th / 95th diagnostic percentiles, from the training period only |
| backbones | data-driven and physics-informed objectives (`--backbones data physics`), then frozen; checkpoints in `artifacts/era5_<tag>/` |
| calibration | `(λ, w_m, ρ)` on validation forecasts (`--calib-search grid` or the cheaper `coordinate`), the attention-only baseline gets its own tuned `ρ` |
| evaluation | Full Cache, Sliding Window, Random Eviction, H2O, StreamingLLM, Attention-Only (matched `ρ` and tuned `ρ`), Physics-Only, Shuffled Physics, PhysCache and the four Symbolic Filter extensions on test forecasts for `r ∈ {0.10, 0.25, 0.50, 0.75, 1.00}` |
| references | persistence and climatology forecasts on the same windows; anomaly correlation |
| efficiency | exact KV bytes and `η_mem` for every policy; a memory / latency table at the main ratio |

Useful options (all lengths are in frames — days for `daily`, 6-hour steps for `6h`):

| Option | Meaning |
|---|---|
| `--L 90 --K 30 --horizons 1 5 10 15 30` | context length, rollout horizon, lead times reported from that one rollout; budgets are `B = ⌊r (L + K − 1) N⌋` |
| `--stage evaluate --K 5 --out-tag _K5` | re-evaluate the frozen backbones with another horizon (and therefore budget definition); `--max-T` reserves time embeddings for longer ones at training time |
| `--ratios 0.10 0.25 0.50 0.75 1.00 --main-ratio 0.25` | retention ratios; ratios with `B < wN` are skipped with a note |
| `--stage train` / `--stage evaluate` | only data + statistics + frozen checkpoints / only evaluation of existing checkpoints |
| `--eval-stride 7 --max-eval-windows N --eval-batch-size 16` | forecast initialisations and evaluation batches |
| `--d-model 128 --layers 4 --heads 4 --patch 4` | backbone size |
| `--tf-steps 3000 --ro-steps 1000 --batch-size 8 --lr 1e-3` | training schedule |
| `--train-K 8 --grad-frames 8 --train-context L` | rollout length of the training objective; number of context frames that carry gradients |
| `--kappa 1e6`, `--no-residual`, `--pde-loss match\|absolute` | effective diffusivity of Eq. 13, temporal + spatial diagnostics only, form of the physics-informed loss |
| `--tune-filters`, `--noise-sigma 0.03` | select the symbolic-filter knobs on validation; add a noisy-input regime |
| `--variables ... temperature@850` | extra channels (the first three must be T, U, V) |
| `--device auto\|cuda\|cpu`, `--amp bf16\|fp16\|fp32`, `--num-workers 4`, `--no-tf32` | execution |

The default schedule and model size are starting points that have not been tuned on real data.
Memory during training is governed by `--batch-size`, `--grad-frames`, `--train-K` and the number of
tokens per frame; the logged `peak ... MiB` in the training lines shows the actual peak.

### 3. Profile memory and latency

```bash
python scripts/benchmark_gpu.py --device cuda --resolutions 32x64 121x240 \
    --context-lengths 90 --horizons 30 --batch-sizes 1 8 --precisions bf16 fp32 --ratios 0.25 0.50
```

For every configuration of the sweep and every policy the profiler reports (JSON and Markdown in
`results/benchmark_gpu*.{json,md}`):

* **persistent KV storage** — exact bytes of the retained key / value tensors, `η_mem` (Eq. 68), the
  preallocated buffer size, cache metadata and model weights;
* **peak accelerator memory** — `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` for
  context + rollout, and for the rollout alone after `torch.cuda.empty_cache()` +
  `torch.cuda.reset_peak_memory_stats()` once the context has been set up. These peaks include
  weights, inputs, activations, attention matrices and metadata, which is why they shrink less than
  the KV storage;
* **latency** — `torch.cuda.Event(enable_timing=True)` stamps resolved after
  `torch.cuda.synchronize()`, after warm-up runs (`time.perf_counter()` on a CPU): context prefill,
  mean / median autoregressive step, end-to-end time, `S_latency = τ_full / τ_method` (Eq. 69),
  fields / s and tokens / s (Eq. 70);
* **cache-management overhead per step** — physical diagnostics, attention aggregation, Top-K
  selection, gather / compaction, filters.

"Full KV Cache" runs on the fused scaled-dot-product attention kernel; "Full KV Cache (explicit
attention)" builds the attention matrix that every attention-ranking policy needs, so the cost of
materialising attention can be told apart from the cost of the policies. Latency and memory do not
depend on the weight values, so the sweep uses a randomly initialised backbone and synthetic fields;
`--checkpoint artifacts/era5_32x64_daily/backbone_data_seed0.pt` profiles a trained one. The
experiment script prints the same table for its trained backbone at the main ratio.

## Simulator experiments

```bash
python scripts/run_sandbox_hypotheses.py          # H1-H5; trains + freezes 2 backbones unless their checkpoints are cached
python scripts/run_symbolic_extensions.py         # symbolic-filter ablation, clean vs. noisy
python scripts/latency_repeats.py --seeds 0 1 2 --reps 5      # spread of the latency ratios
python scripts/compare_results.py results/hypotheses.json results/rerun_seed0/hypotheses.json   # compare two runs
```

The two experiment scripts cache the simulated data and the frozen checkpoints in `artifacts/` and
write raw numbers and markdown tables to `results/`. Useful options: `--retrain` (ignore cached data
and checkpoints), `--seed N --tag _seedN` (independent replication), `--backbones data` (skip the
physics-informed backbone), `--oracle-per-cell 0` (oracle rollouts for all eligible tokens instead of a
stratified sample), `--out DIR`, and the execution options `--device`, `--amp`, `--num-workers`,
`--no-tf32`. The default `--device auto` uses CUDA when it is available.

On the 2-vCPU machine used for `RESULTS.md`, the hypothesis script took 29.5 minutes from scratch (two
backbones at 9–10 minutes each and about 10 minutes of evaluation) and the ablation script 5 minutes.
With the shipped checkpoints both scripts skip training. The shipped checkpoints were trained on the
CPU; on a CPU the refactored code reproduces every number of `RESULTS.md` except wall-clock times
exactly (see [Reproducibility](#reproducibility)). A GPU run uses the same checkpoints but different
kernels and, by default, `bf16`, so its numbers agree only to rounding.

## Layout

```
src/pde_sim.py           2D advection-reaction-diffusion solver, periodic finite-difference operators, PDE residual
src/model.py             block-causal spatiotemporal Transformer, KV caches (functional and preallocated), attention
                         relevance, mixed precision, backbone training (full or truncated-gradient context)
src/diagnostics.py       physical diagnostics (Eqs. 10-12), percentile calibration (Eq. 14), physics score (Eq. 15);
                         LatLonGrid (spherical finite differences, area weights), AtmosphericPhysics (Eq. 13),
                         AtmosphericDiagnostics
src/cache_policies.py    rollout engine, budget rule (Eqs. 21-24), PhysCache (Eqs. 16-20), baselines and controls
src/symbolic_filters.py  the four symbolic-filter extensions and their spherical counterparts
src/evaluation.py        metrics (Eqs. 65-70) on periodic boxes and on lat-lon grids (area weighted), KV bytes,
                         latency / memory profiling, counterfactual oracle importance (Eqs. 55-64)
src/runtime.py           device selection, TF32, AMP modes, CUDA-event timer, rollout profiler, memory tracker
src/data.py              Dataset / DataLoader helpers (pinned memory, persistent workers, non-blocking transfers)
src/era5_data.py         WeatherBench 2 / NetCDF / Zarr / NumPy readers, local cache, splits, training-period
                         statistics and climatology, window datasets, synthetic lat-lon series
scripts/run_sandbox_hypotheses.py   hypotheses H1-H5 (Sections 3.7 and 4)
scripts/run_symbolic_extensions.py  ablation of the symbolic filters at r = 0.25 / 0.15 / 0.10, clean and noisy rollouts
scripts/latency_repeats.py          repeats the latency measurement to show its run-to-run spread
scripts/compare_results.py          compares two result files, ignoring wall-clock fields and runtime records
scripts/prepare_era5.py             downloads / converts ERA5 into a local cache
scripts/run_era5_experiments.py     ERA5 experiment: train, freeze, calibrate on validation, evaluate on test
scripts/benchmark_gpu.py            GPU memory and latency profiler with scale sweeps
tests/test_physcache.py  55 tests of the method on the simulator
tests/test_gpu_era5.py   66 tests of the lat-lon operators, area-weighted metrics, device / AMP handling, profiler
                         hooks, the ERA5 data pipeline, the spherical filters and both smoke tests (3 of them CUDA-only)
artifacts/               frozen simulator checkpoints of seeds 0, 1, 2 (ERA5 checkpoints are written here but not tracked)
results/                 JSON results and generated tables behind RESULTS.md, run logs in logs/, a from-scratch
                         re-execution in rerun_seed0/, repeated latency measurements in latency_repeats.*
```

## Paper-to-code map

| Paper | Code |
|---|---|
| Eq. 2, patch embedding + spatial / temporal positions | `BlockCausalForecaster.embed` |
| Eqs. 3-8, block-causal attention over `A_t = C_{t-1} ∪ I_t` | `Block.qkv`, `Block.attend`, `BlockCausalForecaster.step` (cached) and `.forward_sequence` (teacher-forced, block-causal mask) |
| Eq. 9, physical decoder (residual form) | `BlockCausalForecaster.decode` |
| Shared retained indices, layer-specific K/V | `KVCache`, `StaticKVCache` (`[batch, layers, heads, tokens, head_dim]`), `.gather` |
| Eqs. 10-12, local diagnostics on the grid before patch averaging | `PhysicalDiagnostics.raw`, `AtmosphericDiagnostics.raw` |
| Eq. 13 / 45, governing-equation residual | `pde_sim.pde_residual`; `AtmosphericPhysics.residual` on the sphere |
| Eq. 14, 5th / 95th training percentiles and clipping | `PhysicalDiagnostics.calibrate`, `.normalize`; `AtmosphericDiagnostics.calibrate` |
| Eq. 15, physics score, renormalisation of unavailable diagnostics | `PhysicalDiagnostics.combine` |
| Eqs. 16-19, aggregated attention relevance, max-normalisation, EMA | `BlockCausalForecaster.step` (relevance), `RolloutEngine.feed` |
| Eq. 20, joint utility | `PhysCache.utility` |
| Eqs. 21-24, protected window, budget, TopK with recency tie-break | `select_protected_topk`, `budget_from_ratio` |
| Eqs. 25-28, backbone objectives | `rollout_losses`, `teacher_forced_losses`, `train_backbone`; `AtmosphericPhysics.train_terms` |
| Eq. 29, frozen parameters | `freeze`; checked in every script and in the tests |
| Eq. 40, attention approximation bound | `tests/test_physcache.py::test_attention_approximation_bound_eq_40` |
| Section 3.2, ERA5 / WeatherBench 2 protocol | `era5_data.build_cache`, `LatLonSeries.splits`, `channel_statistics`, `ForecastWindows` |
| Section 3.4 baselines: Full, Sliding Window, Random, H2O, StreamingLLM | classes of the same name in `cache_policies.py` |
| Eqs. 47-50, attention-only, physics-only, shuffled physics | `PhysCache(lam=0)`, `PhysCache(lam=1)`, `PhysCache(shuffle=True)` + `shuffled_phys` |
| Eqs. 55-64, oracle importance, ranking agreement, disagreement groups, group removal | `evaluation.decision_state`, `counterfactual_losses`, `rank_agreement`, `group_labels`; `run_oracle` in the script |
| Eqs. 65-67, ΔRMSE, E_grad, E_pde | `evaluation.rollout_metrics`, `latlon_rollout_metrics`, `relative_degradation` |
| Eq. 68, persistent KV memory; peak accelerator memory | `KVCache.nbytes`, `memory_reduction`, `runtime.MemoryTracker`, `evaluation.profile_policy` |
| Eqs. 69-70, latency, speed-up, throughput; Section 3.9 protocol | `runtime.RolloutProfiler`, `evaluation.profile_policy`, `relative_efficiency`, `measure_latencies` |

## GPU execution

* **Devices.** `--device auto` picks CUDA when available; an explicit `--device cuda` on a machine
  without a usable GPU warns and falls back to the CPU, so the unit tests and every script run
  anywhere. Model parameters, KV buffers, token metadata, diagnostics, filters and metrics live on the
  device of the backbone; only per-forecast results (a few numbers) return to the host. A test runs
  every policy and filter on PyTorch's `meta` device, where a host round trip, a tensor created on the
  wrong device or a read-back of a value raises.
* **TF32** (`torch.backends.cuda.matmul.allow_tf32`, `torch.backends.cudnn.allow_tf32`) is enabled on
  CUDA unless `--no-tf32` is given.
* **Mixed precision.** `--amp bf16` (default), `fp16` (with `torch.amp.GradScaler`) or `fp32`.
  `torch.amp.autocast` is applied inside the backbone for training and inference: linear layers,
  convolutions, attention matmuls and the cached keys / values use the reduced precision (the
  persistent KV bytes halve), the residual stream, layer norms, softmax, all finite differences and
  all metrics stay in float32. CPU runs are always float32. Float64 is used only by the offline
  counterfactual oracle analysis, on a copy of the backbone with mixed precision switched off.
* **KV cache.** Inference uses a preallocated `StaticKVCache` that is written and compacted in place
  and read through views: `(L + K − 1)·N` slots for the full cache, `B + N` for a budgeted one.
  Training and the oracle analysis use the functional, differentiable `KVCache`.
* **Data.** Training and evaluation splits are `Dataset`s behind `DataLoader`s with `--num-workers`,
  `pin_memory=True` and `persistent_workers=True` where they apply, and `non_blocking=True` transfers.
  The ERA5 cache is memory-mapped; worker processes open their own handle.

## The ERA5 setting in detail

1. **State and grid.** `X_t = [T_2m, U_10m, V_10m]` (plus optional channels), stored south to north.
   The 32 × 64 grid has cell-centre latitudes; the 121 × 240 grid contains both poles. A patch
   tokeniser needs a row count divisible by the patch size, so the 121-row grid is used without its
   south-pole row (`--lat-crop`; the row is a single point of the sphere). The patch encoder pads
   periodically in longitude and by replication in latitude.
2. **Operators.** `LatLonGrid` implements second-order differences that are periodic in longitude,
   central in latitude with one-sided stencils at both ends, with the `1 / (a cos φ)` metric; the
   Laplacian is in flux form with zero flux through a pole and a polar-cap formula on pole rows.
   Spherical harmonics are reproduced with second-order convergence (tests).
3. **Eq. 13.** `R_s = (T_s − T_{s−1})/Δt + v_s·∇T_s − κ∇²T_s − Q_s` with the wind taken from the state,
   `Q_s = 0` unless a forcing is supplied, `κ = 10⁶ m² s⁻¹` by default (`--kappa`) and `--no-residual`
   to drop the term. Because the forcing of 2-m temperature (radiation, surface fluxes) is not
   observed, the residual of the true atmosphere is not small: it is an activity diagnostic, not a
   conservation error. The tables therefore show the residual of the truth next to `E_pde`, and
   additionally the mismatch between the residual of the forecast and that of the truth, in which the
   unknown forcing cancels to first order. The physics-informed loss uses that mismatch by default
   (`--pde-loss match`); `absolute` is Eq. 28 literally.
4. **Metrics.** Every spatial mean is weighted by the cell area (∝ cos φ): RMSE and MAE per variable
   and lead time in physical units, pooled normalised RMSE, `ΔRMSE` (overall and per lead time),
   `E_grad`, `E_pde`, zonal spectral-energy errors, drift of the global mean and of the spatial
   variance, anomaly correlation against a training-period climatology.
5. **Uncertainty.** Forecasts initialised a few days apart share most of their context and targets,
   so paired comparisons use a moving-block bootstrap over consecutive forecasts
   (`paired_bootstrap(block=…)`, block = ⌈K / stride⌉).
6. **Long contexts in training.** Backpropagating through 90 days of tokens does not fit on a 24 GB
   card at useful batch sizes, so the history enters through keys and values computed without
   gradients and only the last `--grad-frames` observed frames plus the rollout carry gradients
   (as in Transformer-XL). The forward computation is unchanged — a test checks that the forecasts are
   identical — and inference is not affected. `--grad-frames 0` backpropagates through everything.
   The time index of the first frame is drawn at random so that every time embedding is trained.
7. **Calibration cost.** The grid search evaluates 45 + 3 settings (`λ` × `ρ` × weight sets, plus the
   attention-only `ρ`) on `--calib-windows` validation forecasts at two ratios; `--calib-search
   coordinate` (weights first, then `λ`, then `ρ`) needs 9 + 3.

## The sandbox benchmark

Two species `u` and `c` (the task's `v_chem`) on a periodic 32 × 32 grid:

```
du/dt + v·∇u = D_u ∇²u − u c² + F (1 − u)
dc/dt + v·∇c = D_c ∇²c + u c² − (F + k) c          (Gray–Scott kinetics, D_u = 0.16, D_c = 0.08, F = 0.0367, k = 0.065)
```

Localized spots sit on a linearly stable quiescent background `(u, c) = (1, 0)`; they are advected,
deform and, in about half of the trajectories, split. At any time about 30 % of the 4 × 4 patches
contain part of a spot (`c` > 0.05) and the depletion of `u` around the spots (`|u − 1|` > 0.02)
reaches about two thirds of them; the remaining patches are practically at rest.
The transport field is a spatially uniform wind with a periodic component,
`v(t) = v_mean + a sin(2π t / T_wind + φ)` with `T_wind` = 8 frames; its five parameters are drawn per
trajectory and are **not** an input of the forecaster.

Protocol: `L = 10` observed frames, `K = 15` autoregressive steps, patch 4 × 4 → `N = 64` tokens per
step, `N_full = 24 · 64 = 1536` historical tokens, budgets `B = floor(r · N_full)` with `w = 2` protected
blocks; 64 / 16 / 16 independent train / validation / test trajectories.

## Adaptations and departures from the paper (simulator)

Section 3.5 of the paper asks for all adaptations to be documented. These are the choices that are not
dictated by the paper, in rough order of importance for interpreting the results.

1. **Hidden transport (partial observability).** In a fully observed Markovian system the current
   frame determines the next one, so a model needs no long-range memory and every cache policy would
   match the full cache. The wind is therefore hidden from the forecaster (it only sees `C = 2`
   channels) and must be inferred from how the spots move. The *cache manager* does know the governing
   equation including the wind — it enters the PDE residual (Eq. 12), the Péclet number of the regime
   gate and the characteristic tracing of the transport filter — in the same way Eq. 13 uses the wind.
   For forecast steps the cache manager extends the observed wind with its known period
   (`forecast_wind`); it never reads future wind. The temporal and spatial diagnostics use no wind.
   A consequence that matters for interpretation: information about the hidden wind exists only where
   there are gradients, i.e. in dynamically active patches. This is the favourable case for the
   paper's hypothesis, and the reason for the ERA5 experiment.
2. **Backbone trainability aids** (the model is still exactly the dot-product attention of Eqs. 3–8):
   the patch encoder sees a 2-cell periodic halo around its patch (`ModelConfig.halo`; 0 gives a plain
   linear patch embedding); positional embeddings are learnable but initialised with Fourier features;
   and the query / key matrices are initialised so that each head starts as a local stencil at a given
   time lag (`init_stencil_attention`, initialisation only). Without the last item a 127k-parameter
   model did not get past persistence within the CPU budget.
3. **Training schedule.** 900 teacher-forced warm-up steps on observed prefixes (always starting at the
   first frame, with Gaussian input noise of 0.02 std) followed by 300 steps of the rollout objective
   of Eqs. 25–28 with the rollout length ramped to `K = 15`. `L_data` additionally contains a
   teacher-forced one-step term on the context frames (`ctx_weight`; 0 recovers Eq. 26 exactly).
   Symmetry augmentation (periodic shifts, flips, transpose) is applied to fields and wind.
4. **Residual at frame resolution.** `R_s` uses the backward difference over one frame interval
   (20 solver steps), as in Eqs. 13 / 45. On ground truth it equals the time-truncation error, which is
   non-zero where the dynamics are active — the "local dynamical activity" reading of Section 2.5 — so
   `β_r` is kept small (0.05) and `E_pde` of the ground truth is reported next to every `E_pde`.
5. **Diagnostics.** Channels are scaled by their training-set standard deviation; `g_pde` sums the
   absolute residuals of both equations.
6. **Baselines.** H2O = accumulated raw attention relevance + the recent window `M_t`; StreamingLLM =
   first temporal block as sink + most recent tokens (if the budget left after `M_t` is below one block,
   only part of the sink fits). Budgets are uniform per layer. Random eviction redraws its ranking at
   every step. Scissorhands, SnapKV and PyramidKV are not implemented.
7. **Shuffled-physics control.** Every token receives a persistent random key at entry; among the
   eligible historical tokens the physical scores are re-assigned by key rank. The multiset of scores is
   preserved exactly and the permutation stays consistent over time.
8. **Calibration.** `(λ, w_m, ρ)` are chosen on validation data from a 3 × 7 × 3 grid, minimising the
   validation RMSE averaged over `r ∈ {0.15, 0.25, 0.50}`; one configuration is used for all budgets.
   The attention-only baseline is reported both with PhysCache's `ρ` (the "matched" variant of Eq. 47)
   and with its own best `ρ`.
9. **Oracle analysis.** Reference cache = full cache at the last observed step `t = L`; candidates are
   the tokens outside the protected window (blocks 1–8). Removal is a key mask applied in every layer
   and head (tested to be identical to physical eviction), rollouts run in float64. Single tokens are a
   stratified sample (temporal block × physics level × attention level); 2 × 2 patch groups and whole
   temporal blocks are exhaustive. Two set-level tests with matched removal sizes were added because
   single-token effects turned out to be tiny and of random sign: evicting the lowest- or
   highest-ranked 25 / 50 / 75 % of the candidates under each score, and evicting age- and size-matched
   sets of high-physics / low-attention versus low-physics / low-attention tokens.
10. **Metrics.** RMSE is pooled over trajectories, steps, channels and grid points in normalised units.
    Gray–Scott kinetics conserve no mass, so "mass drift" is the error of the domain mean (the reaction
    mass budget) and "variance drift" the relative error of the spatial variance. Latency in
    `RESULTS.md` is CPU wall-clock for a single sequence on one thread, with all policies timed
    round-robin and medians reported. On the shared machine used there speed-up ratios still move by
    about ±0.1 between runs, so `scripts/latency_repeats.py` repeats the measurement and `RESULTS.md`
    reports ranges. Peak accelerator memory is not part of `RESULTS.md` (no GPU was available); the
    transient candidate count `B + N` is reported there instead, and `scripts/benchmark_gpu.py`
    measures the peaks on a GPU.
11. **Noisy regime.** `σ = 0.03` is in units of each channel's standard deviation and is added to every
    field entering the model (observations and fed-back predictions). Reported forecasts are the model
    outputs before the next noise injection. Noise injected into a step's input still reaches that
    step's output through the residual decoder, so the projection filter also acts as a denoiser of the
    rollout state; a "full cache + projection" reference row separates that effect from cache selection.

## The four symbolic filters (`src/symbolic_filters.py`)

| Module (periodic box) | On the sphere | Where it acts | Rule |
|---|---|---|---|
| `DynamicRegimeSymbolicGate` | `AtmosphericRegimeGate` | weights `w_m`, `λ` | local regime indicators shift weight between the temporal and the spatial / residual diagnostics — box: `Pe_i = ‖v‖ L_patch / D_mean`, `Da_i = ‖F‖ / ‖D∇²X‖`; sphere: `Pe_i = ‖v‖ L_patch / κ` and the ratio of the local temperature change to the advective change; `λ(t−s) = λ_min + (λ_max − λ_min)(1 − e^{−(t−s)/τ})` |
| `SpectralDiagnosticFilter` | `SphericalSpectralDiagnosticFilter` | before Eqs. 10–12 | Butterworth low-pass with a cutoff retaining 99 % of the training variance; on the sphere it is applied on the double-Fourier-sphere extension with a zonal cutoff that scales with cos φ, so the physical cutoff scale is the same at every latitude |
| `UpstreamTransportSymbolicFilter` | `SphericalTransportFilter` | utility before TopK | characteristic tracing of every token along the wind, diffusive radius `c√(D (t−s) Δt) + L_patch`, reachability-weighted multiplicative gate; on the sphere with the state's own wind and great-circle distances |
| `PhysicalProjectionFilter` | `SphericalProjectionFilter` | every prediction before feedback | spectral tail projection (99.9 % of the variance) and clipping to the state bounds of the training period |

All of them are training-free, calibrated on the training split, and composable:
`PhysCache(diag_with_spectral_filter, λ, w, ρ, regime_gate=..., transport=..., projection=...)`.
The projection changes the rollout itself, not only the cache; the tables therefore include a "full
cache + projection" row.

## Reproducibility

* Seeds are fixed (`--seed 0`); data generation, training and all cache policies were deterministic on
  the machine used here. A second execution of the two default simulator commands in a clean copy
  without checkpoints or cached data (`results/rerun_seed0/`) produced bit-identical data and
  backbones and reproduced every number except wall-clock times exactly.
* The GPU refactor did not change the CPU numerics: with the shipped checkpoints both simulator
  scripts reproduce every non-timing value of `results/hypotheses.json` (4,597 values) and
  `results/symbolic.json` (2,529 values) exactly, and retraining the seed-0 backbones with the new
  training loop gives bit-identical checkpoints. `scripts/compare_results.py` shows such comparisons.
* On other hardware, thread counts, precisions or library versions floating-point differences are to
  be expected; they can grow during training, so a backbone retrained elsewhere may be a slightly
  different model. The shipped checkpoints avoid that for the simulator.
* The frozen-parameter constraint (Eq. 29) is asserted in the tests and re-checked by fingerprint at the
  end of every experiment script.
* The engine's rollout function receives only the observed context; a test verifies that changing the
  future ground truth leaves every forecast bit-identical. For ERA5, statistics, climatology and
  percentiles are computed from the training period only (tested by corrupting the later periods).

## Citation

```bibtex
@article{park2026physcache,
  title         = {PhysCache: Training-Free Physics-Aware KV Cache Compression for Spatiotemporal Forecasting},
  author        = {Park, Keonvin and Lee, Yeonseok},
  journal       = {arXiv preprint arXiv:2612.48432},
  year          = {2026},
  eprint        = {2612.48432},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.48432}
}
```

A machine-readable version is in [`CITATION.cff`](CITATION.cff). The code is released under the terms
of the [`LICENSE`](LICENSE) file.
