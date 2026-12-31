# PhysCache — sandbox reproduction and symbolic-filter extensions

A minimal, self-contained implementation of **PhysCache: Training-Free Physics-Aware KV Cache
Compression for Spatiotemporal Forecasting** (Park & Lee, preprint, 2026), together with

* the baselines and controls of Section 3.4 under matched persistent KV budgets,
* the counterfactual oracle-importance protocol of Section 3.7,
* four training-free **symbolic filter** extensions (weight-level and beyond-weight),
* an end-to-end experiment on a fast 2D advection–reaction–diffusion simulator, so nothing has to be
  downloaded.

Measured results and their interpretation are in [`RESULTS.md`](RESULTS.md). Short version: in this
sandbox physics-aware retention was the best policy family at tight budgets in three independent seeds,
but its margin over an attention-only cache with a tuned decay was significant at every tight budget in
only one of them, PhysCache was slower than the full cache at this scale, and the benchmark is a
favourable case by construction.

## Quick start

```bash
pip install -r requirements.txt
pytest tests/test_physcache.py                    # 55 tests
python scripts/run_sandbox_hypotheses.py          # H1-H5; trains + freezes 2 backbones unless their checkpoints are cached
python scripts/run_symbolic_extensions.py         # symbolic-filter ablation, clean vs. noisy
```

Optional utilities:

```bash
python scripts/latency_repeats.py --seeds 0 1 2 --reps 5      # spread of the latency ratios (nothing else is timing-dependent)
python scripts/compare_results.py results/hypotheses.json results/rerun_seed0/hypotheses.json   # compare two runs
```

The two experiment scripts cache the simulated data and the frozen checkpoints in `artifacts/` and
write raw numbers and markdown tables to `results/`. Useful options: `--retrain` (ignore cached data
and checkpoints), `--seed N --tag _seedN` (independent replication), `--backbones data` (skip the
physics-informed backbone), `--oracle-per-cell 0` (oracle rollouts for all eligible tokens instead of a
stratified sample; about twice the oracle time), `--out DIR` (write results elsewhere).

On the 2-vCPU CPU sandbox used for `RESULTS.md`, the hypothesis script took 29.5 minutes from scratch
(two backbones at 9–10 minutes each and about 10 minutes of evaluation), the ablation script 5 minutes
and the unit tests about 12 seconds. With the shipped checkpoints both scripts skip training, so they
need about 10 and 5 minutes; `--retrain` forces the from-scratch path.

## Layout

```
src/pde_sim.py           2D advection-reaction-diffusion solver, periodic finite-difference operators, PDE residual
src/model.py             block-causal spatiotemporal Transformer, KV cache, attention relevance, backbone training
src/diagnostics.py       physical diagnostics (Eqs. 10-12), percentile calibration (Eq. 14), physics score (Eq. 15)
src/cache_policies.py    rollout engine, budget rule (Eqs. 21-24), PhysCache (Eqs. 16-20), baselines and controls
src/symbolic_filters.py  the four symbolic-filter extensions
src/evaluation.py        metrics (Eqs. 65-70), KV bytes, latency, counterfactual oracle importance (Eqs. 55-64)
scripts/run_sandbox_hypotheses.py   hypotheses H1-H5 (Sections 3.7 and 4)
scripts/run_symbolic_extensions.py  ablation of the symbolic filters at r = 0.25 / 0.15 / 0.10, clean and noisy rollouts
scripts/latency_repeats.py          optional: repeats the latency measurement to show its run-to-run spread
scripts/compare_results.py          optional: compares two result files, ignoring wall-clock fields
tests/test_physcache.py  unit tests
artifacts/               frozen checkpoints of seeds 0, 1, 2 (simulated data is regenerated deterministically)
results/                 JSON results and generated tables behind RESULTS.md (seeds 0, 1, 2), run logs in logs/,
                         a second, from-scratch execution of the two default commands in rerun_seed0/,
                         repeated latency measurements in latency_repeats.*
```

## Paper-to-code map

| Paper | Code |
|---|---|
| Eq. 2, patch embedding + spatial / temporal positions | `BlockCausalForecaster.embed` |
| Eqs. 3-8, block-causal attention over `A_t = C_{t-1} ∪ I_t` | `Block.qkv`, `Block.attend`, `BlockCausalForecaster.step` (cached) and `.forward_sequence` (teacher-forced, block-causal mask) |
| Eq. 9, physical decoder (residual form) | `BlockCausalForecaster.decode` |
| Shared retained indices, layer-specific K/V | `KVCache` (`[batch, layers, heads, tokens, head_dim]`), `KVCache.gather` |
| Eqs. 10-12, local diagnostics on the grid before patch averaging | `PhysicalDiagnostics.raw` |
| Eq. 13 / 45, governing-equation residual | `pde_sim.pde_residual` |
| Eq. 14, 5th / 95th training percentiles and clipping | `PhysicalDiagnostics.calibrate`, `.normalize` |
| Eq. 15, physics score, renormalisation of unavailable diagnostics | `PhysicalDiagnostics.combine` |
| Eqs. 16-19, aggregated attention relevance, max-normalisation, EMA | `BlockCausalForecaster.step` (relevance), `RolloutEngine.feed` |
| Eq. 20, joint utility | `PhysCache.utility` |
| Eqs. 21-24, protected window, budget, TopK with recency tie-break | `select_protected_topk`, `budget_from_ratio` |
| Eqs. 25-28, backbone objectives | `rollout_losses`, `teacher_forced_losses`, `train_backbone` |
| Eq. 29, frozen parameters | `freeze`; checked in both scripts and in the tests |
| Eq. 40, attention approximation bound | `tests/test_physcache.py::test_attention_approximation_bound_eq_40` |
| Section 3.4 baselines: Full, Sliding Window, Random, H2O, StreamingLLM | classes of the same name in `cache_policies.py` |
| Eqs. 47-50, attention-only, physics-only, shuffled physics | `PhysCache(lam=0)`, `PhysCache(lam=1)`, `PhysCache(shuffle=True)` + `shuffled_phys` |
| Eqs. 55-64, oracle importance, ranking agreement, disagreement groups, group removal | `evaluation.decision_state`, `counterfactual_losses`, `rank_agreement`, `group_labels`; `run_oracle` in the script |
| Eqs. 65-70, ΔRMSE, E_grad, E_pde, η_mem, latency, throughput | `evaluation.rollout_metrics`, `relative_degradation`, `memory_reduction`, `measure_latencies` |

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

## Adaptations and departures from the paper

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
   paper's hypothesis.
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
    mass budget) and "variance drift" the relative error of the spatial variance. Latency is CPU
    wall-clock for a single sequence on one thread, with all policies timed round-robin and medians
    reported. On the shared machine used here speed-up ratios still move by about ±0.1 between runs, so
    `scripts/latency_repeats.py` repeats the measurement and `RESULTS.md` reports ranges. Peak
    accelerator memory is not measured (no GPU); the transient candidate count `B + N` is reported
    instead.
11. **Noisy regime.** `σ = 0.03` is in units of each channel's standard deviation and is added to every
    field entering the model (observations and fed-back predictions). Reported forecasts are the model
    outputs before the next noise injection. Noise injected into a step's input still reaches that
    step's output through the residual decoder, so the projection filter also acts as a denoiser of the
    rollout state; a "full cache + projection" reference row separates that effect from cache selection.

## The four symbolic filters (`src/symbolic_filters.py`)

| Module | Where it acts | Rule |
|---|---|---|
| `DynamicRegimeSymbolicGate` | weights `w_m`, `λ` | local `Pe_i = ‖v‖ L_patch / D_mean` and `Da_i = ‖F‖ / ‖D∇²X‖` shift weight between the temporal and the spatial / residual diagnostics; `λ(t−s) = λ_min + (λ_max − λ_min)(1 − e^{−(t−s)/τ})` |
| `SpectralDiagnosticFilter` | before Eqs. 10–12 | Butterworth low-pass `F⁻¹(M · F(X))`, cutoff retaining 99 % of the training spectral energy |
| `UpstreamTransportSymbolicFilter` | utility before TopK | characteristic tracing `x̂_p(t) = (x_p + ∫v dt) mod L`, diffusive radius `c√(D_mean (t−s) Δt) + L_patch`, reachability-weighted multiplicative gate |
| `PhysicalProjectionFilter` | every prediction before feedback | spectral tail projection (99.9 % energy) and clipping to training-set state bounds |

All four are training-free, calibrated on the training split, and composable:
`PhysCache(diag_with_spectral_filter, λ, w, ρ, regime_gate=..., transport=..., projection=...)`.

## Reproducibility

* Seeds are fixed (`--seed 0`); data generation, training and all cache policies were deterministic on
  the machine used here. A second execution of the two default commands in a clean copy without
  checkpoints or cached data (`results/rerun_seed0/`) produced bit-identical data and backbones and
  reproduced every number except wall-clock times exactly; `scripts/compare_results.py` shows the
  comparison. On other hardware, thread counts or library versions floating-point differences are to
  be expected; they can grow during training, so a backbone retrained elsewhere may be a slightly
  different model. The shipped checkpoints avoid that.
* The frozen-parameter constraint (Eq. 29) is asserted in the tests and re-checked by fingerprint at the
  end of both scripts.
* The engine's rollout function receives only the observed context; a test verifies that changing the
  future ground truth leaves every forecast bit-identical.
