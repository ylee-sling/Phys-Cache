# RESULTS — PhysCache sandbox experiments

Everything below was measured in this repository on a 2-vCPU CPU sandbox (PyTorch 2.16.0+cu132, no GPU)
with

```bash
pytest tests/test_physcache.py                                                      # 55 passed
python scripts/run_sandbox_hypotheses.py                                            # seed 0, both backbones
python scripts/run_symbolic_extensions.py                                           # seed 0
python scripts/run_sandbox_hypotheses.py --seed 1 --tag _seed1 --backbones data     # independent replication
python scripts/run_symbolic_extensions.py --seed 1 --tag _seed1
python scripts/run_sandbox_hypotheses.py --seed 2 --tag _seed2 --backbones data     # second replication
python scripts/latency_repeats.py --seeds 0 1 2 --reps 5                            # spread of the latency ratios
```

A seed fixes the simulated trajectories of all three splits and the backbone initialisation, so the
three seeds are three independent experiments. Sections 3–7 and 9 show the complete tables of seed 0,
copied verbatim from `results/hypotheses_tables.md` and `results/symbolic_tables.md`; Section 8 compares
the three seeds, and the complete tables of seeds 1 and 2 are in `results/*_seed1.md` and
`results/*_seed2.md`. Nothing is hand-edited or mocked. Errors are in channel-normalised units
(training-set standard deviation of each field). Brackets are 95 % bootstrap intervals over the 16 test
trajectories (2,000 paired resamples); "significant" means the interval excludes zero. No correction for
multiple comparisons is applied, so isolated significant results among many tests should be read with
that in mind.

Both seed-0 commands were executed a second time in a clean copy of the repository that contained no
checkpoints and no cached data (`results/rerun_seed0/`): the simulation, the training of both backbones
and every evaluation were repeated. The simulated data and both trained backbones came out
bit-identical, and so did every number that is not a wall-clock time: 4,597 values in `hypotheses.json`
and 2,529 in `symbolic.json` (`python scripts/compare_results.py results/hypotheses.json
results/rerun_seed0/hypotheses.json`). Latency is the only quantity that varies between runs; Section 4
quantifies by how much.

## 1. Bottom line

The sandbox is a best case for the paper's premise: information about the hidden wind exists only in
dynamically active patches, and the quiescent background is practically uninformative (Section 10). The
verdicts show what happens when the premise holds, not whether it holds for real atmospheric data.

| Paper hypothesis | Verdict | Evidence (seed 0 / seed 1 / seed 2) |
|---|---|---|
| H4, Eq. 78: PhysCache beats the *matched* attention-only cache (λ = 0, same ρ) at equal budget | **Held** (lower RMSE in all nine seed × budget cells with r ≤ 0.25, significant in eight) | RMSE difference at r = 0.15: −0.131 / −0.032 / −0.114, all significant; at r = 0.25: −0.044 and −0.009 (both significant) and −0.008 [−0.019, +0.001] |
| The same against attention-only with its own tuned decay ρ (a stronger baseline than the paper's control) | **Direction consistent; significant at every tight budget in one seed only** | PhysCache has the lower RMSE in 8 of 9 seed × budget cells with r ≤ 0.25. Significant at all three budgets in seed 0 (−0.011, −0.049, −0.063), only at r = 0.10 in seed 1 (−0.020), nowhere in seed 2 |
| H4 target: < 5 % RMSE loss at 50–75 % KV reduction | **Met** | ΔRMSE at r = 0.25 (75 % fewer KV bytes): −1.0 / +1.1 / −0.4 %, where a sliding window loses 24.0 / 4.7 / 31.8 % and H2O 13.6 / 5.2 / 5.5 %. At r = 0.15 (85 %): +5.2 / +3.1 / +6.8 %. At r = 0.10 no policy is usable (+51.9 / +15.6 / +34.6 %) |
| H3, Eq. 76: PhysCache beats the shuffled-physics control | **Held in all seeds** | RMSE difference at r = 0.25, mean of 5 permutations: −0.0403 [−0.0597, −0.0222] / −0.0106 [−0.0197, −0.0006] / −0.0562 [−0.0750, −0.0374] |
| H1, Eqs. 73–74 (and Eq. 77): the joint score ranks tokens closer to the counterfactual oracle than attention (than a shuffled score) | **Mixed.** No score predicts the signed importance of single tokens. The joint score is better than attention at top-k retrieval and at predicting effect magnitude in every seed, at rank correlation only for coarser units and only in some seeds, and at set level in two seeds | Spearman with I_oracle, single tokens (h = 15): joint 0.024 / −0.001 / 0.023, attention 0.055 / 0.026 / 0.017. The difference joint − attention is significant in 0 of 6 seed × horizon cells for single tokens, 2 of 6 for 2 × 2 patch groups (seed 0) and 3 of 6 for temporal blocks (seeds 1 and 2); it is never significantly negative. P@10 %: joint 0.437 / 0.294 / 0.318, attention 0.191 / 0.141 / 0.224 (significant in all six cells). Spearman with \|I_oracle\|: joint 0.712 / 0.505 / 0.672, attention 0.239 / 0.194 / 0.225. MSE change when the lowest-ranked 75 % of tokens are evicted, joint − attention (×10⁻³): −41.0 [−71.6, −17.9] / −2.3 [−8.1, 3.0] / −14.5 [−29.0, −2.6] |
| H2, Eq. 75: high-physics / low-attention tokens matter more than low / low tokens | **Not established; one seed supports it at the short horizon only** | Size- and age-matched set removal, HL − LL (×10⁻³), h = 15: 0.46 [−1.40, 2.58] / −0.65 [−4.07, 2.64] / 0.16 [−1.70, 2.14]; h = 5: −0.10 [−0.74, 0.55] / 0.23 [−0.58, 1.04] / 0.48 [0.01, 1.01]. Single tokens of the same age (×10⁻⁶), h = 5: 2.2 [−3.9, 10.1] / −5.7 [−13.5, 1.7] / 17.0 [3.9, 32.7]; at h = 15 every interval includes zero. What differs in every seed is the *magnitude* of single-token effects (26–31× larger for G_HL than for G_LL) |
| H4, Eq. 79: lower E_grad and E_pde than attention-only, also on metrics not used for scoring | **No advantage beyond what RMSE shows** | Against tuned attention at r = 0.25, E_grad and mass drift are significantly better only in seed 0, E_pde only in seed 1, the spectral error in none. E_pde is dominated by backbone roughness (0.7–1.2 for every policy, against 0.004 for the ground truth) |
| H4 efficiency (Sections 4.6–4.7): bounded KV memory, and a ≥ 1.5× speed-up that the paper targets for memory-intensive configurations | **Memory as designed; at this scale PhysCache is slower than the full cache** | Persistent KV bytes −75.0 % at r = 0.25 for every compressed policy. Step-time speed-up, median of five repeated measurements per seed: PhysCache 0.78 / 0.82 / 0.83× (at most 0.85× in 15 repetitions); attention-only with tuned ρ 0.89 / 0.93 / 0.94× (at most 0.98×); sliding window 1.18 / 1.23 / 1.27×. No policy reached 1.5× |
| H5: the benefit holds for data-driven and physics-informed backbones | **Direction held, weaker on the physics-informed backbone** (seed 0 only) | physics-informed: PhysCache +0.8 % vs attention-only +4.5 %, difference −0.012 [−0.025, +0.001]; vs shuffled −0.033 [−0.061, −0.004] |
| Eq. 86: an intermediate λ beats both endpoints | **Not supported in any seed** | PhysCache − physics-only (λ = 1) RMSE at r = 0.25: −0.0009 [−0.0027, +0.0008] / +0.0055 [+0.0009, +0.0125] / +0.0008 [−0.0021, +0.0035]; physics-only is never significantly worse and needs no attention scores |

In one sentence: a physics-aware policy (PhysCache or physics-only) had the lowest RMSE in all nine seed
× budget cells with r ≤ 0.25, and PhysCache had a lower RMSE than the sliding window, StreamingLLM, H2O,
random eviction and the paper's matched attention-only and shuffled-physics controls in every one of
them, but its margin over an attention-only cache with a well-chosen decay was significant at every
tight budget in only one of three seeds (in a second only at r = 0.10, in the third nowhere).

Symbolic filters (Section 9; seeds 0 and 1):

* **PhysicalProjectionFilter gave by far the largest gains** in both seeds: RMSE −1 to −5 % (clean) and
  −3 to −8 % (noisy) relative to vanilla PhysCache, significant in 11 of the 12 seed × budget × regime
  cells, E_grad −12 to −36 %, E_pde −84 to −94 %. The same gain appears when it is applied to the *full*
  cache, so it improves the rollout state and is not a cache-selection effect.
* **SpectralDiagnosticFilter** does what it was designed for at the diagnostic level: under σ = 0.03
  noise the raw PDE-residual diagnostic saturates at 1 for 100 % of tokens, and after filtering its rank
  correlation with the clean diagnostic is 0.90 (seed 0) and 0.99 (seed 1). It rescues accuracy when the
  PDE residual carries weight under noise (PDE-only weights, r = 0.25: +12.7 % → −1.2 % in seed 0,
  +3.3 % → +1.6 % in seed 1; significant at every budget in both seeds). It is not harmless elsewhere:
  at r = 0.10 in seed 0 it made the PDE-only score significantly worse without noise and the
  uniform-weight score significantly worse with noise. With the validation-calibrated weights its effect
  stays within ±0.7 % at r ≥ 0.15.
* **DynamicRegimeSymbolicGate** and **UpstreamTransportSymbolicFilter** produced no consistent gain. The
  transport filter stayed within ±1 % everywhere. The gate was slightly helpful at r = 0.25 in seed 1
  (−0.5 %, significant) and harmful at r = 0.10 in seed 0 (+4 to +7 %, not significant).
* Combining all four follows the projection and adds nothing reliable to it. In seed 1 it is marginally
  better than the projection alone at r = 0.25 and r = 0.10; in seed 0 it is never better than the
  projection alone and at r = 0.10 nominally worse than vanilla PhysCache (+5 %, not significant).

## 2. Experimental configuration

| Item | Value |
|---|---|
| System | 2D advection–reaction–diffusion, Gray–Scott kinetics, periodic 32 × 32 grid, C = 2 channels (u, c) |
| PDE parameters | D_u = 0.16, D_c = 0.08, F = 0.0367, k = 0.065; RK4 with dt = 1; 20 solver steps per frame (Δt_frame = 20); 200 spin-up steps |
| Hidden wind | uniform, v(t) = v_mean + a·sin(2πt/T + φ); \|v_mean\| ∈ [0.005, 0.03], \|a\| ∈ [0.02, 0.05] cells per unit time; period 8 frames; not an input of the forecaster |
| Initial condition | 1–3 flat-top seeds (radius 2.5–4 cells) on the rest state (u, c) = (1, 0) |
| Splits | 64 / 16 / 16 independent trajectories (train / validation / test), 25 frames each |
| Protocol | L = 10 observed frames, K = 15 autoregressive steps |
| Tokens | patch 4 × 4 → N = 64 per step; N_full = 24 · 64 = 1536 |
| Budgets | B = ⌊r · N_full⌋ = 153, 230, 384, 768, 1152, 1536 for r = 0.10, 0.15, 0.25, 0.50, 0.75, 1.00; w = 2 protected blocks (128 tokens) |
| Backbone | block-causal Transformer, d_model = 64, 4 heads, 3 layers, MLP ratio 2, 126,816 parameters, float32 |
| Training | AdamW, lr 2·10⁻³ (warm-up 40, cosine), batch 8; 900 teacher-forced + 300 rollout steps; data-driven: β_s = β_r = 0; physics-informed: β_s = 1.0, β_r = 0.05 |
| Diagnostics | Eqs. 10–12 on the grid, channel std normalisation, training-set 5th / 95th percentiles |
| Calibration grid (validation) | λ ∈ {0.25, 0.5, 0.75} × ρ ∈ {0, 0.5, 0.9} × 7 weight sets; objective: mean validation RMSE over r ∈ {0.15, 0.25, 0.5} |
| Oracle analysis | reference = full cache at t = L; candidates = blocks 1–8 (512 tokens per trajectory); float64; horizons h = 5 and 15; about 2,900 single-token rollouts per seed |
| Noise regime | σ = 0.03 channel std on every field entering the model, 5 noise realisations |
| Statistics | paired bootstrap over test trajectories, 2,000 resamples, 95 % percentile intervals |

Deviations from the paper's setup are listed in `README.md` ("Adaptations and departures").

## 3. Frozen backbones and calibration (seed 0)

#### Backbone quality (frozen, full KV cache)

| Backbone | Params | Train time (s) | Test RMSE h=1 | h=5 | h=10 | h=15 | mean over K=15 |
|---|---|---|---|---|---|---|---|
| data | 126,816 | 720 | 0.054 | 0.209 | 0.350 | 0.463 | 0.3024 |
| physics | 126,816 | 1067 | 0.053 | 0.242 | 0.367 | 0.496 | 0.3326 |
| persistence (no model) | - | - | 0.184 | 0.581 | 0.929 | 1.154 | 0.8095 |

Both backbones forecast far better than persistence at every horizon, so there is a real signal for the
cache to preserve. (The training times in this table include other jobs that shared the two CPUs;
undisturbed training took 549–629 s, see Section 11.) The physics-informed backbone trades accuracy
(0.3326 vs 0.3024) for a residual that is 2.4× smaller (E_pde 0.4077 vs 0.9902). The frozen-parameter
check (Eq. 29) passed in every run: parameter fingerprints were identical before and after all cache
policies ran, and no parameter requires gradients.

#### Validation calibration (data-driven backbone)

Selected: lambda = 0.75, weights = `spat` (0.0, 1.0, 0.0) (w_temp, w_spat, w_pde), rho = 0.5 (validation RMSE 0.2747; objective: mean validation RMSE over r in [0.15, 0.25, 0.5]).  
Attention-only (lambda = 0) validation RMSE by rho: rho=0.0: 0.3512, rho=0.5: 0.3323, rho=0.9: 0.3043.

In this seed the selected physics score uses the spatial-gradient diagnostic only, so the cache manager
needs no knowledge of the hidden wind. The calibration is not stable across seeds (Section 8).

## 4. H4 — accuracy, physical consistency, memory and latency across budgets (seed 0)

#### H4a. Relative RMSE degradation vs. full cache, Delta_RMSE % (Eq. 65), test set

| Policy | r=0.10 (B=153) | r=0.15 (B=230) | r=0.25 (B=384) | r=0.50 (B=768) | r=0.75 (B=1152) | r=1.00 (B=1536) |
|---|---|---|---|---|---|---|
| Sliding Window | +94.1 | +70.8 | +24.0 | +2.7 | -0.0 | +0.0 |
| Random Eviction | +89.1 | +50.0 | +15.7 | +0.8 | +0.2 | +0.0 |
| H2O | +95.6 | +59.9 | +13.6 | +0.3 | -0.1 | +0.0 |
| StreamingLLM | +96.8 | +89.9 | +41.4 | +1.9 | -0.0 | +0.0 |
| Attention-Only (matched, lam=0) | +96.8 | +48.6 | +13.5 | +1.6 | -0.0 | +0.0 |
| Physics-Only (lam=1) | +49.2 | +6.0 | -0.7 | -0.1 | -0.0 | +0.0 |
| Shuffled Physics | +84.7 | +45.1 | +17.6 | +1.9 | +0.1 | +0.0 |
| PhysCache (ours) | +51.9 | +5.2 | -1.0 | -0.1 | -0.0 | +0.0 |
| Attention-Only (best rho) | +72.6 | +21.4 | +2.6 | -0.0 | -0.0 | +0.0 |

Full KV cache test RMSE = 0.3024 (normalised units).

#### H4b. Absolute RMSE (pooled over 16 test trajectories and K = 15 steps)

| Policy | r=0.10 | r=0.15 | r=0.25 | r=0.50 | r=0.75 | r=1.00 |
|---|---|---|---|---|---|---|
| Sliding Window | 0.5870 | 0.5164 | 0.3751 | 0.3104 | 0.3024 | 0.3024 |
| Random Eviction | 0.5719 | 0.4535 | 0.3498 | 0.3048 | 0.3029 | 0.3024 |
| H2O | 0.5915 | 0.4835 | 0.3434 | 0.3032 | 0.3022 | 0.3024 |
| StreamingLLM | 0.5950 | 0.5742 | 0.4277 | 0.3082 | 0.3023 | 0.3024 |
| Attention-Only (matched, lam=0) | 0.5951 | 0.4495 | 0.3431 | 0.3071 | 0.3023 | 0.3024 |
| Physics-Only (lam=1) | 0.4511 | 0.3205 | 0.3004 | 0.3020 | 0.3023 | 0.3024 |
| Shuffled Physics | 0.5585 | 0.4388 | 0.3557 | 0.3082 | 0.3025 | 0.3024 |
| PhysCache (ours) | 0.4592 | 0.3181 | 0.2995 | 0.3020 | 0.3023 | 0.3024 |
| Attention-Only (best rho) | 0.5220 | 0.3672 | 0.3102 | 0.3024 | 0.3023 | 0.3024 |

#### H4e. PhysCache minus attention-only RMSE at every budget (paired bootstrap, 95 % CI; negative = PhysCache better)

| Compared with | r=0.10 | r=0.15 | r=0.25 | r=0.50 | r=0.75 |
|---|---|---|---|---|---|
| Attention-Only (matched, lam=0) | -0.1359 [-0.1958, -0.0819] | -0.1313 [-0.1730, -0.0884] | -0.0436 [-0.0706, -0.0193] | -0.0051 [-0.0094, -0.0014] | +0.0001 [-0.0003, +0.0005] |
| Attention-Only (best rho) | -0.0628 [-0.1058, -0.0132] | -0.0491 [-0.0897, -0.0071] | -0.0107 [-0.0203, -0.0014] | -0.0004 [-0.0012, +0.0002] | +0.0000 [-0.0000, +0.0001] |

What the budget sweep shows:

* **r ≥ 0.5 is uninformative.** Every policy is within 3 % of the full cache at r = 0.5 and within 0.2 %
  at r = 0.75; the model does not need that much history.
* **r = 0.25 and r = 0.15 separate the policies.** PhysCache and physics-only stay at the full-cache
  level at r = 0.25 and lose about 5–6 % at r = 0.15, where the other policies lose 21–90 %.
* **r = 0.10 breaks everything.** With only 25 unprotected slots PhysCache degrades by 52 %; it is still
  the best family, but no policy is usable.
* **The attention baseline depends strongly on its decay.** With PhysCache's ρ = 0.5 (the paper's
  matched control) it is +13.5 % at r = 0.25; with its own best ρ = 0.9 it is +2.6 %. PhysCache beats
  the tuned variant significantly in this seed (−0.0107 [−0.0203, −0.0014] at r = 0.25), but not in
  seeds 1 and 2.
* PhysCache at r = 0.25 is nominally better than the full cache (−1.0 %); the interval includes zero
  (−0.0029 [−0.0078, +0.0018]).

#### H4c. Physical consistency, memory and latency at r = 0.25

| Policy | RMSE | Delta_RMSE % | E_grad (Eq. 66) | E_pde (Eq. 67) | Spectral err. | HF spectral |log10| | Mass drift | Var. drift | eta_mem % (peak) | eta_mem % (mean) | Step ms (median) | Speed-up |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Full KV Cache (r=1) | 0.3024 | +0.0 | 0.02116 | 0.9902 | 0.1236 | 1.0509 | 0.0418 | 0.0663 | 0.0 | 0.0 | 3.12 | 1.00x |
| Sliding Window | 0.3751 | +24.0 | 0.02549 | 0.8694 | 0.1646 | 1.0134 | 0.0483 | 0.1252 | 75.0 | 57.0 | 2.38 | 1.31x |
| Random Eviction | 0.3498 | +15.7 | 0.02322 | 0.8784 | 0.1507 | 1.0113 | 0.0453 | 0.1064 | 75.0 | 57.0 | 2.40 | 1.30x |
| H2O | 0.3434 | +13.6 | 0.02540 | 1.1301 | 0.1379 | 1.0908 | 0.0457 | 0.0755 | 75.0 | 57.0 | 3.36 | 0.93x |
| StreamingLLM | 0.4277 | +41.4 | 0.02881 | 0.7813 | 0.2013 | 0.9651 | 0.0780 | 0.1595 | 75.0 | 57.0 | 2.40 | 1.30x |
| Attention-Only (matched, lam=0) | 0.3431 | +13.5 | 0.02437 | 1.0163 | 0.1371 | 1.0543 | 0.0383 | 0.0874 | 75.0 | 57.0 | 3.42 | 0.91x |
| Physics-Only (lam=1) | 0.3004 | -0.7 | 0.02087 | 0.9930 | 0.1233 | 1.0473 | 0.0345 | 0.0697 | 75.0 | 57.0 | 2.95 | 1.06x |
| Shuffled Physics | 0.3557 | +17.6 | 0.02450 | 0.9666 | 0.1542 | 1.0286 | 0.0470 | 0.1053 | 75.0 | 57.0 | 4.10 | 0.76x |
| PhysCache (ours) | 0.2995 | -1.0 | 0.02082 | 0.9921 | 0.1218 | 1.0470 | 0.0346 | 0.0685 | 75.0 | 57.0 | 3.96 | 0.79x |
| Attention-Only (best rho) | 0.3102 | +2.6 | 0.02184 | 1.0040 | 0.1293 | 1.0513 | 0.0412 | 0.0763 | 75.0 | 57.0 | 3.50 | 0.89x |

E_pde of the ground truth itself (frame-interval truncation error): 0.0043.  
Persistent KV bytes per sequence: full cache 2,359,296 B (peak); r = 0.25: 589,824 B.

#### H4d. Paired bootstrap, PhysCache minus other policy at r = 0.25 (95 % CI over test trajectories; negative = PhysCache better)

| Compared with | RMSE diff | E_grad diff | E_pde diff | Spectral err. diff | Mass drift diff |
|---|---|---|---|---|---|
| Sliding Window | -0.0756 [-0.1035, -0.0450] | -0.00467 [-0.00750, -0.00209] | +0.1227 [+0.0413, +0.2253] | -0.0428 [-0.0664, -0.0183] | -0.0137 [-0.0323, +0.0057] |
| Random Eviction | -0.0503 [-0.0863, -0.0181] | -0.00240 [-0.00571, +0.00055] | +0.1137 [+0.0247, +0.2190] | -0.0289 [-0.0529, -0.0062] | -0.0107 [-0.0276, +0.0068] |
| H2O | -0.0439 [-0.0737, -0.0206] | -0.00459 [-0.00759, -0.00214] | -0.1381 [-0.2188, -0.0671] | -0.0160 [-0.0248, -0.0072] | -0.0111 [-0.0214, -0.0021] |
| StreamingLLM | -0.1282 [-0.1558, -0.0968] | -0.00799 [-0.01068, -0.00524] | +0.2108 [+0.0809, +0.3724] | -0.0795 [-0.1147, -0.0424] | -0.0434 [-0.0685, -0.0173] |
| Attention-Only (matched, lam=0) | -0.0436 [-0.0706, -0.0193] | -0.00356 [-0.00595, -0.00175] | -0.0243 [-0.0642, +0.0149] | -0.0152 [-0.0312, -0.0009] | -0.0037 [-0.0161, +0.0093] |
| Physics-Only (lam=1) | -0.0009 [-0.0027, +0.0008] | -0.00005 [-0.00025, +0.00010] | -0.0009 [-0.0051, +0.0038] | -0.0015 [-0.0033, +0.0001] | +0.0001 [-0.0007, +0.0009] |
| Shuffled Physics | -0.0562 [-0.0856, -0.0278] | -0.00369 [-0.00635, -0.00146] | +0.0254 [-0.0377, +0.0852] | -0.0323 [-0.0568, -0.0104] | -0.0124 [-0.0258, +0.0003] |
| Attention-Only (best rho) | -0.0107 [-0.0203, -0.0014] | -0.00103 [-0.00198, -0.00012] | -0.0120 [-0.0278, +0.0053] | -0.0075 [-0.0155, +0.0007] | -0.0066 [-0.0120, -0.0014] |
| Full KV Cache | -0.0029 [-0.0078, +0.0018] | | | | |

* **E_grad** follows RMSE: PhysCache is significantly better than every baseline except random eviction
  (−0.0024 [−0.0057, +0.0006]) and physics-only.
* **E_pde does not behave as the paper expects.** All policies sit near 1.0, about 230× the residual of
  the ground truth (0.0043). The metric is dominated by small-scale roughness of the backbone's own
  predictions, not by the cache: the projection filter of Section 9, which only removes that roughness,
  lowers it by 84 %. Three policies with worse forecasts carry less excess small-scale energy (HF column
  0.97–1.01 against 1.05) and have *lower* residuals (sliding window 0.87, random eviction 0.88,
  StreamingLLM 0.78); PhysCache's E_pde is significantly higher than theirs. It is significantly lower
  than H2O's (−0.138 [−0.219, −0.067]) and not significantly different from either attention-only
  variant, physics-only or the shuffled control.
* **Metrics not used by any cache score.** Spectral-energy error improves relative to matched
  attention-only (−0.0152 [−0.0312, −0.0009]) and mass-budget drift relative to tuned attention (−0.0066
  [−0.0120, −0.0014]); the spectral difference to tuned attention is not significant (−0.0075 [−0.0155,
  +0.0007]).
* **Memory.** The persistent KV tensors shrink from 2,359,296 to 589,824 bytes per sequence at r = 0.25,
  exactly the nominal 75 %. Averaged over all 24 steps of a sequence the saving is 57 %, because nothing
  is evicted until the budget is reached after six frames and the full cache is itself still growing.
  The saving is identical for every compressed policy.
* **Latency.** Median autoregressive step time for one sequence on one CPU thread, all policies timed
  round-robin. In the run tabulated above: full cache 3.12 ms; sliding window, random eviction and
  StreamingLLM 2.38–2.40 ms (1.30–1.31×); physics-only 2.95 ms (1.06×); H2O and attention-only
  3.36–3.50 ms (0.89–0.93×); PhysCache 3.96 ms (0.79×). Timing on this shared machine is noisy: the
  full-cache step time ranged from 3.1 to 4.9 ms between runs and the speed-up ratios move by about
  ±0.1, so table H4f repeats the whole measurement five times per seed. What is stable over those 15
  repetitions: PhysCache was always slower than the full cache (0.73–0.85×); H2O and attention-only
  stayed at or below parity (0.80–1.00×); physics-only was about at parity (0.94–1.15×); the three
  score-free policies were faster (1.11–1.37×). The single measurement inside the from-scratch re-run
  (`results/rerun_seed0/`) agrees: PhysCache 0.82×, attention-only 0.94–0.97×, H2O 0.99×, physics-only
  1.13×, sliding window 1.35×. Policies that need no attention scores use the fused attention kernel and
  profit from the shorter key set. Policies that rank by attention must materialise the attention
  matrix, which at 64 tokens per step costs about as much as eviction saves, and PhysCache also pays for
  the diagnostics. No policy reaches 1.5×. The paper sets that target for memory-intensive
  configurations and warns that extracting attention statistics from memory-efficient kernels has a cost
  (Section 4.7); at 1,536 tokens that cost outweighs the saving.

#### H4f. Repeated latency measurement at r = 0.25 (single sequence, one CPU thread)

Speed-up over the full KV cache (Eq. 69), median [min, max] over independent repetitions of the whole round-robin measurement; `step ms` is the median step time of the full cache in each repetition.

| Policy | seed 0 (5 repetitions) | seed 1 (5 repetitions) | seed 2 (5 repetitions) |
|---|---|---|---|
| Full KV Cache | step ms: 3.83, 4.66, 3.60, 4.56, 4.14 | step ms: 4.53, 3.30, 4.18, 4.52, 3.98 | step ms: 4.40, 3.49, 3.39, 4.34, 4.34 |
| Sliding Window | 1.18x [1.12, 1.21] | 1.23x [1.18, 1.32] | 1.27x [1.18, 1.35] |
| Random Eviction | 1.16x [1.12, 1.29] | 1.20x [1.15, 1.28] | 1.23x [1.18, 1.32] |
| H2O | 0.91x [0.82, 0.99] | 0.94x [0.86, 1.00] | 0.93x [0.85, 0.98] |
| StreamingLLM | 1.18x [1.14, 1.23] | 1.25x [1.11, 1.32] | 1.25x [1.16, 1.37] |
| Attention-Only (matched, lam=0) | 0.90x [0.80, 0.92] | 0.93x [0.90, 0.98] | 0.92x [0.89, 0.99] |
| Physics-Only (lam=1) | 0.97x [0.94, 0.98] | 1.02x [0.94, 1.06] | 1.01x [1.00, 1.15] |
| Shuffled Physics | 0.75x [0.70, 0.78] | 0.81x [0.74, 0.82] | 0.79x [0.75, 0.83] |
| PhysCache (ours) | 0.78x [0.73, 0.78] | 0.82x [0.77, 0.84] | 0.83x [0.73, 0.85] |
| Attention-Only (best rho) | 0.89x [0.83, 0.91] | 0.93x [0.89, 0.98] | 0.94x [0.85, 0.97] |

#### Ablations at r = 0.25 (test set, Delta_RMSE % vs. full cache)

| lambda | 0.0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| Delta_RMSE % | +13.5 | -0.5 | -1.1 | -1.0 | -0.7 |

| Diagnostic weights | uniform | temp | spat | pde | temp+spat | temp+pde | spat+pde |
|---|---|---|---|---|---|---|---|
| Delta_RMSE % | -0.8 | +1.8 | -1.0 | +1.9 | -0.2 | +1.1 | -1.0 |

| rho | 0.0 | 0.5 | 0.9 |
|---|---|---|---|
| Delta_RMSE % | -0.9 | -1.0 | -0.3 |

Physics-only (λ = 1) is statistically indistinguishable from the calibrated joint score, and every
λ ≥ 0.25 lands within 0.6 percentage points of it. In this seed the attention term adds nothing
measurable once the physics term is present, contrary to the expectation of Eq. 86. Among single
diagnostics the spatial gradient is best here; temporal difference or PDE residual alone cost about 3
percentage points.

## 5. H1 — agreement with counterfactual oracle importance (seed 0)

#### H1. Agreement with counterfactual oracle importance (mean over test trajectories [95 % bootstrap CI])

Reference cache: full cache at t = L; eligible tokens: blocks 1..8; 2942 single-token counterfactual rollouts in float64; P@k with k = 10 % of tokens.

**Single-token removal (Eq. 56)**

| Score | Spearman h=5 | Kendall h=5 | P@k h=5 | Spearman h=15 | Kendall h=15 | P@k h=15 |
|---|---|---|---|---|---|---|
| attn | 0.027 [-0.009, 0.061] | 0.019 [-0.005, 0.041] | 0.166 [0.122, 0.208] | 0.055 [0.019, 0.089] | 0.034 [0.008, 0.058] | 0.191 [0.147, 0.234] |
| phys | 0.030 [-0.030, 0.089] | 0.020 [-0.026, 0.064] | 0.411 [0.370, 0.453] | 0.001 [-0.036, 0.043] | -0.012 [-0.043, 0.023] | 0.428 [0.396, 0.463] |
| joint | 0.043 [-0.020, 0.103] | 0.032 [-0.014, 0.076] | 0.424 [0.378, 0.465] | 0.024 [-0.015, 0.065] | 0.011 [-0.022, 0.046] | 0.437 [0.398, 0.482] |
| shuffle | 0.008 [-0.007, 0.023] | 0.005 [-0.004, 0.015] | 0.105 [0.099, 0.112] | 0.021 [0.008, 0.034] | 0.013 [0.005, 0.023] | 0.103 [0.095, 0.110] |
| recency | 0.021 [-0.051, 0.089] | 0.012 [-0.035, 0.056] | 0.110 [0.074, 0.149] | 0.099 [0.010, 0.185] | 0.061 [0.001, 0.119] | 0.114 [0.079, 0.149] |
| joint_minus_attn | 0.016 [-0.037, 0.072] | 0.014 [-0.027, 0.057] | 0.258 [0.193, 0.320] | -0.031 [-0.073, 0.009] | -0.023 [-0.058, 0.009] | 0.246 [0.188, 0.308] |
| joint_minus_phys | 0.013 [0.000, 0.025] | 0.012 [0.002, 0.024] | 0.013 [-0.001, 0.029] | 0.023 [0.015, 0.031] | 0.023 [0.015, 0.030] | 0.010 [-0.007, 0.027] |
| joint_minus_shuffle | 0.035 [-0.024, 0.092] | 0.027 [-0.018, 0.071] | 0.318 [0.274, 0.359] | 0.003 [-0.033, 0.043] | -0.002 [-0.033, 0.030] | 0.335 [0.295, 0.381] |

**2x2 spatial patch-group removal (Eq. 64, 4 tokens)**

| Score | Spearman h=5 | Kendall h=5 | P@k h=5 | Spearman h=15 | Kendall h=15 | P@k h=15 |
|---|---|---|---|---|---|---|
| attn | -0.069 [-0.136, -0.001] | -0.041 [-0.081, 0.003] | 0.154 [0.111, 0.197] | -0.043 [-0.114, 0.037] | -0.033 [-0.079, 0.020] | 0.188 [0.135, 0.245] |
| phys | -0.002 [-0.091, 0.082] | -0.005 [-0.070, 0.057] | 0.255 [0.188, 0.322] | 0.018 [-0.023, 0.059] | 0.001 [-0.030, 0.033] | 0.288 [0.212, 0.361] |
| joint | 0.011 [-0.075, 0.096] | 0.014 [-0.050, 0.076] | 0.255 [0.192, 0.317] | 0.034 [-0.011, 0.083] | 0.019 [-0.015, 0.057] | 0.298 [0.212, 0.385] |
| recency | -0.074 [-0.146, -0.000] | -0.049 [-0.095, 0.001] | 0.125 [0.087, 0.163] | -0.005 [-0.087, 0.090] | -0.009 [-0.065, 0.054] | 0.149 [0.106, 0.197] |
| joint_minus_attn | 0.081 [0.009, 0.150] | 0.055 [0.002, 0.108] | 0.101 [0.024, 0.183] | 0.076 [0.015, 0.134] | 0.052 [0.010, 0.093] | 0.111 [0.034, 0.192] |
| joint_minus_phys | 0.013 [-0.004, 0.038] | 0.019 [0.003, 0.042] | 0.000 [-0.024, 0.024] | 0.016 [0.001, 0.036] | 0.018 [0.006, 0.034] | 0.010 [-0.029, 0.053] |

**Whole temporal-block removal (Eq. 64, 64 tokens; P@k with k = 25 %)**

| Score | Spearman h=5 | Kendall h=5 | P@k h=5 | Spearman h=15 | Kendall h=15 | P@k h=15 |
|---|---|---|---|---|---|---|
| attn | -0.327 [-0.491, -0.143] | -0.201 [-0.321, -0.067] | 0.062 [0.000, 0.156] | 0.034 [-0.131, 0.208] | 0.040 [-0.076, 0.161] | 0.375 [0.250, 0.500] |
| phys | -0.222 [-0.384, -0.060] | -0.121 [-0.228, -0.018] | 0.094 [0.000, 0.188] | -0.028 [-0.183, 0.134] | -0.004 [-0.121, 0.112] | 0.188 [0.062, 0.312] |
| joint | -0.287 [-0.449, -0.104] | -0.187 [-0.308, -0.054] | 0.062 [0.000, 0.156] | 0.064 [-0.103, 0.241] | 0.080 [-0.040, 0.205] | 0.375 [0.250, 0.500] |
| recency | -0.283 [-0.446, -0.115] | -0.156 [-0.259, -0.062] | 0.062 [0.000, 0.156] | 0.091 [-0.089, 0.293] | 0.094 [-0.027, 0.232] | 0.375 [0.250, 0.500] |
| joint_minus_attn | 0.040 [-0.003, 0.085] | 0.013 [-0.013, 0.036] | 0.000 [0.000, 0.000] | 0.030 [-0.018, 0.071] | 0.040 [0.013, 0.076] | 0.000 [0.000, 0.000] |
| joint_minus_phys | -0.065 [-0.210, 0.092] | -0.067 [-0.174, 0.049] | -0.031 [-0.125, 0.062] | 0.092 [-0.034, 0.240] | 0.085 [-0.027, 0.210] | 0.188 [0.031, 0.375] |

**Agreement with the magnitude |I_oracle| of single-token effects (sensitivity, sign ignored)**

| Score | Spearman h=5 | P@k h=5 | Spearman h=15 | P@k h=15 |
|---|---|---|---|---|
| attn | 0.250 [0.221, 0.280] | 0.221 [0.185, 0.257] | 0.239 [0.207, 0.272] | 0.222 [0.191, 0.256] |
| phys | 0.677 [0.652, 0.705] | 0.442 [0.383, 0.503] | 0.669 [0.635, 0.700] | 0.470 [0.418, 0.519] |
| joint | 0.716 [0.688, 0.744] | 0.449 [0.384, 0.511] | 0.712 [0.687, 0.738] | 0.466 [0.410, 0.517] |
| recency | 0.216 [0.185, 0.247] | 0.133 [0.105, 0.161] | 0.124 [0.090, 0.161] | 0.129 [0.098, 0.162] |

**Set-level oracle with matched removal sizes (Eq. 64).** A fraction of the 512 eligible tokens is evicted at t = L and the rollout repeated; entries are the increase of the normalised MSE x1e3 (mean over trajectories [95 % CI]). *Least-important-first* evicts the tokens a score ranks lowest - what a cache policy does, so smaller is better; *most-important-first* evicts the tokens it ranks highest, so larger is better.

Horizon h = 15:

| Score | evict lowest 25 % | lowest 50 % | lowest 75 % | evict highest 25 % | highest 50 % | highest 75 % |
|---|---|---|---|---|---|---|
| attn | 0.28 [-0.80, 1.62] | 3.77 [0.24, 7.32] | 38.82 [14.97, 68.91] | 70.66 [35.18, 109.10] | 99.86 [51.77, 153.74] | 156.35 [94.18, 224.76] |
| phys | -0.20 [-0.36, -0.01] | -0.98 [-1.64, -0.34] | -3.85 [-9.70, 1.85] | 87.44 [48.72, 127.26] | 164.18 [98.93, 240.49] | 164.35 [99.72, 241.54] |
| joint | -0.31 [-0.50, -0.11] | -0.88 [-1.56, -0.25] | -2.17 [-8.37, 5.23] | 90.49 [54.63, 128.90] | 162.64 [96.50, 239.41] | 162.87 [98.64, 238.88] |
| shuffle | 1.68 [-1.46, 4.78] | 7.56 [-1.94, 17.28] | 51.68 [19.20, 96.20] | 4.75 [-3.09, 12.57] | 29.91 [9.69, 52.15] | 116.76 [58.16, 182.54] |
| recency | 0.51 [-0.79, 1.91] | 23.83 [13.04, 34.20] | 73.30 [28.57, 126.69] | 55.62 [26.88, 87.75] | 210.48 [124.55, 301.23] | 167.17 [101.70, 243.22] |
| random | 0.96 [-7.82, 10.51] | 7.11 [-7.11, 22.90] | 38.47 [20.48, 55.80] | -3.06 [-7.83, 2.37] | 7.51 [-3.49, 20.25] | 46.91 [11.21, 93.42] |
| joint - attn (paired) | -0.58 [-1.90, 0.47] | -4.65 [-7.96, -1.27] | -41.00 [-71.61, -17.93] | 19.83 [-22.76, 61.16] | 62.78 [23.32, 116.89] | 6.52 [-5.16, 19.76] |
| joint - shuffle (paired) | -1.99 [-5.06, 1.11] | -8.44 [-18.22, 0.94] | -53.85 [-98.98, -19.90] | 85.73 [52.25, 121.48] | 132.74 [76.15, 204.01] | 46.11 [18.30, 75.51] |

Horizon h = 5:

| Score | evict lowest 25 % | lowest 50 % | lowest 75 % | evict highest 25 % | highest 50 % | highest 75 % |
|---|---|---|---|---|---|---|
| attn | -0.07 [-0.37, 0.19] | 0.71 [-0.44, 2.00] | 6.55 [1.04, 13.36] | 0.07 [-5.05, 4.83] | 8.22 [1.62, 14.51] | 20.14 [11.48, 28.24] |
| phys | -0.00 [-0.04, 0.04] | -0.04 [-0.21, 0.11] | -1.04 [-1.99, -0.19] | 12.52 [5.09, 18.66] | 22.82 [13.46, 31.92] | 23.03 [13.81, 32.12] |
| joint | -0.03 [-0.08, 0.01] | -0.02 [-0.21, 0.16] | -0.52 [-1.43, 0.34] | 12.08 [4.31, 18.38] | 22.28 [12.51, 31.66] | 22.60 [13.44, 31.56] |
| shuffle | 0.29 [-0.56, 1.28] | 0.79 [-1.29, 3.18] | 6.84 [1.44, 11.99] | -0.56 [-1.80, 0.61] | 0.60 [-4.47, 4.91] | 10.27 [3.28, 16.97] |
| recency | -0.18 [-0.47, 0.07] | 3.11 [1.60, 4.96] | 11.96 [4.17, 20.70] | -1.96 [-6.42, 2.01] | 22.23 [10.64, 33.71] | 22.70 [13.47, 31.65] |
| random | 0.09 [-2.13, 2.90] | 0.96 [-2.58, 4.49] | 4.73 [0.04, 9.06] | -1.25 [-2.53, -0.16] | -0.43 [-2.82, 1.70] | 6.18 [-0.18, 12.04] |
| joint - attn (paired) | 0.04 [-0.22, 0.35] | -0.73 [-1.91, 0.36] | -7.07 [-14.04, -1.52] | 12.01 [8.42, 15.70] | 14.06 [8.84, 19.80] | 2.46 [0.64, 4.56] |
| joint - shuffle (paired) | -0.32 [-1.32, 0.53] | -0.81 [-3.19, 1.28] | -7.36 [-12.44, -1.84] | 12.63 [5.97, 18.25] | 21.69 [14.35, 29.58] | 12.34 [7.97, 16.82] |

Three different pictures come out of the same counterfactual data:

1. **Signed single-token importance is not predicted by any score.** Spearman and Kendall correlations
   are at most 0.10 in absolute value for attention, physics, joint and recency alike, and the paired
   differences joint − attention include zero at both horizons. Removing one token from a full cache
   perturbs the forecast by a small amount whose sign is as often helpful as harmful (39–53 % of
   single-token removals increase the error), so the quantity of Eq. 56 behaves like a first-order
   perturbation with random sign. The paper's caveat that it is a conditional marginal contribution is
   the dominant effect here. This was the same in all three seeds. The paired difference joint − physics
   (second line of Eq. 73) is significant in this seed (+0.013 and +0.023) but negligible in size, since
   both correlations are near zero. For 2 × 2 patch groups the joint score has a significantly higher
   rank correlation than attention in this seed (+0.08 at both horizons), although every correlation
   stays below 0.08 in absolute value; seeds 1 and 2 show no such difference.
2. **The magnitude of the effect is predicted well by physics.** Spearman correlation with |I_oracle| is
   0.72 / 0.71 for the joint score and 0.68 / 0.67 for physics, against 0.25 / 0.24 for attention.
   Top-10 % retrieval of the most harmful removals is 0.41–0.44 for joint and physics against 0.17–0.19
   for attention and 0.10 (chance) for the shuffled score. Also consistent across seeds.
3. **At set level the ordering is unambiguous in this seed.** Evicting the 75 % of eligible tokens that
   the joint or physics score ranks lowest leaves the 15-step error unchanged (−2.2 and −3.9 ×10⁻³,
   intervals include zero), while evicting the 75 % ranked lowest by attention raises the MSE by
   38.8 ×10⁻³ — 42 % of the full-cache MSE of 91.4 ×10⁻³ and no better than a random subset
   (38.5 ×10⁻³). Conversely, evicting the 25 % ranked *highest* by the joint score costs 90.5 ×10⁻³, by
   a shuffled score 4.8 ×10⁻³. Seed 2 agrees; seed 1, whose backbone depends much less on old context
   (Section 8), shows no significant set-level difference.

Whole temporal blocks give no stable picture. In this seed every score, including recency, correlates
*negatively* with block importance at h = 5 (−0.22 to −0.33): the blocks whose removal hurts the next
few steps most are older ones, not the most recent unprotected ones. In seed 2 the block-level
correlations at h = 15 are positive (0.35 for physics and joint, 0.40 for recency, 0.18 for attention)
and the joint score is significantly closer to the oracle than attention at both horizons (+0.19 and
+0.18); in seed 1 that difference is +0.05 at h = 5 (significant) and zero at h = 15. With eight blocks
per trajectory these estimates are coarse.

So Eq. 74 (P@k) holds at token level in every seed, while Eq. 73 (rank correlation) fails at token level
in every seed and holds for coarser units only in some. The policy-relevant version of the question —
which *set* can be evicted — is answered in favour of the physics-aware scores in the two seeds whose
backbone depends strongly on history.

## 6. H2 — physics–attention disagreement (seed 0)

#### H2. Physics-attention disagreement (Eq. 61-62)

Thresholds from validation medians: tau_p = 0.0284, tau_a = 0.0724.  Importance values are mean increases of the normalised MSE, multiplied by 1e6.

| Group (physics, attention) | # sampled tokens | mean age (blocks) | I_oracle h=5 (x1e6) | I_oracle h=15 (x1e6) | mean abs. I h=15 (x1e6) | frac. I>0 (h=15) |
|---|---|---|---|---|---|---|
| G_HH | 835 | 4.86 | -6.74 [-39.53, 22.23] | 44.54 [-33.93, 128.41] | 597.03 [465.28, 745.44] | 0.51 |
| G_HL | 700 | 6.72 | 2.60 [-4.77, 12.41] | -1.91 [-60.51, 46.70] | 166.51 [115.17, 225.22] | 0.42 |
| G_LH | 774 | 4.83 | 0.13 [-0.25, 0.52] | -1.66 [-3.16, -0.27] | 8.85 [6.73, 10.96] | 0.53 |
| G_LL | 633 | 6.78 | -0.29 [-0.60, -0.03] | -2.35 [-3.88, -0.82] | 5.40 [3.72, 7.23] | 0.39 |

Census of all eligible tokens: G_HH = 2653, G_HL = 2361, G_LH = 1710, G_LL = 1468.

| Contrast | h=5 (x1e6) | P(>0) | h=15 (x1e6) | P(>0) |
|---|---|---|---|---|
| mean(I_HL) - mean(I_LL) | 2.89 [-4.39, 12.50] | 0.720 | 0.44 [-58.82, 49.90] | 0.542 |
| same, within identical age (temporal block) | 2.20 [-3.95, 10.13] | 0.692 | 10.93 [-42.99, 58.39] | 0.682 |

Set-level version with matched sizes and ages: within every temporal block the same number of G_HL and G_LL tokens is evicted together (mean set size 74 tokens, 16 trajectories); entries are the increase of the normalised MSE x1e3.

| Evicted set | h=5 (x1e3) | h=15 (x1e3) |
|---|---|---|
| all matched G_HL tokens | -0.116 [-0.763, 0.549] | 0.281 [-1.574, 2.339] |
| all matched G_LL tokens | -0.018 [-0.041, 0.002] | -0.179 [-0.303, -0.065] |
| difference HL - LL (paired) | -0.098 [-0.742, 0.553] | 0.461 [-1.399, 2.579] |

P(HL - LL > 0) under the bootstrap: h=5: 0.373, h=15: 0.668.

Partial rank regression of oracle importance on physics rank and attention rank with age fixed effects (per-trajectory coefficients, mean [95 % CI]):

| Horizon | physics-rank coefficient | attention-rank coefficient |
|---|---|---|
| h=5 | 0.026 [-0.038, 0.088] | 0.018 [-0.046, 0.081] |
| h=15 | 0.007 [-0.032, 0.049] | 0.038 [-0.052, 0.128] |

Eq. 75 is not established in this seed. The mean signed importance of G_HL tokens is not distinguishable
from that of G_LL tokens at either horizon, with or without the age control, and the same holds when
size- and age-matched sets of about 74 tokens are evicted together (0.46 [−1.40, 2.58] ×10⁻³ at h = 15,
bootstrap P(>0) = 0.67). What is clearly different is the scale of the effects: removing a G_HL token
moves the 15-step error by 167 ×10⁻⁶ on average in absolute value, a G_LL token by 5 ×10⁻⁶. Evicting
matched G_LL sets is reliably harmless at h = 15 (−0.18 [−0.30, −0.07] ×10⁻³, i.e. slightly beneficial).

Across seeds (Section 8) the contrast is positive and significant only in seed 2 at h = 5, both for
single tokens of the same age (17.0 [3.9, 32.7] ×10⁻⁶) and for matched sets (0.48 [0.01, 1.01] ×10⁻³).
It is not significant at h = 15 in any seed, and in seed 1 it leans negative. Two significant results
among 18 contrasts (three seeds, two horizons, and three variants: raw, same age, matched sets), both
from the same seed and horizon, are weak support.

The census of all eligible tokens is consistent with the poor result of the matched attention-only cache
on this backbone: a high-physics token has above-median attention in 2653 / (2653 + 2361) = 52.9 % of
cases, a low-physics token in 1710 / (1710 + 1468) = 53.8 %. Aggregated attention is unrelated to
physical activity here. That relation differs between backbones (Section 8).

## 7. H3 and H5 (seed 0)

#### H3. Shuffled-physics control at r = 0.25

| Quantity | PhysCache | Shuffled physics | Difference (PhysCache - shuffled) [95 % CI] |
|---|---|---|---|
| Test RMSE (Eq. 76) | 0.2995 | 0.3396 +/- 0.0106 (5 permutations) | -0.0403 [-0.0597, -0.0222] |
| Spearman rho_rank vs. oracle, h=5 (Eq. 77) | 0.043 | 0.008 | 0.035 [-0.024, 0.092] |
| Spearman rho_rank vs. oracle, h=15 (Eq. 77) | 0.024 | 0.021 | 0.003 [-0.033, 0.043] |

Shuffling keeps the marginal distribution of physical scores and destroys their association with tokens;
accuracy then falls to the level of attention-only and random eviction. The benefit of PhysCache
therefore comes from *which* tokens carry high physical scores, not from adding a second ranking signal.
The oracle-ranking half of H3 inherits the H1 result: no difference in Spearman, a clear one in P@k and
in the set-level test.

#### H5. Backbone generalisation at r = 0.25 (test set)

| Backbone | Full-cache RMSE | Full-cache E_pde | Calibration (lambda, weights, rho) | Policy | RMSE | Delta_RMSE % | PhysCache - policy RMSE [95 % CI] |
|---|---|---|---|---|---|---|---|
| data | 0.3024 | 0.9902 | (0.75, spat, 0.5) | Sliding Window | 0.3751 | +24.0 | -0.0756 [-0.1035, -0.0450] |
| data | 0.3024 | 0.9902 | (0.75, spat, 0.5) | H2O | 0.3434 | +13.6 | -0.0439 [-0.0737, -0.0206] |
| data | 0.3024 | 0.9902 | (0.75, spat, 0.5) | Attention-Only (matched) | 0.3431 | +13.5 | -0.0436 [-0.0706, -0.0193] |
| data | 0.3024 | 0.9902 | (0.75, spat, 0.5) | Attention-Only (best rho) | 0.3102 | +2.6 | -0.0107 [-0.0203, -0.0014] |
| data | 0.3024 | 0.9902 | (0.75, spat, 0.5) | Shuffled Physics | 0.3557 | +17.6 | -0.0562 [-0.0856, -0.0278] |
| data | 0.3024 | 0.9902 | (0.75, spat, 0.5) | PhysCache (own calibration) | 0.2995 | -1.0 | - |
| physics | 0.3326 | 0.4077 | (0.5, temp, 0.9) | Sliding Window | 0.4512 | +35.7 | -0.1160 [-0.1579, -0.0755] |
| physics | 0.3326 | 0.4077 | (0.5, temp, 0.9) | H2O | 0.3651 | +9.8 | -0.0299 [-0.0479, -0.0121] |
| physics | 0.3326 | 0.4077 | (0.5, temp, 0.9) | Attention-Only (matched) | 0.3476 | +4.5 | -0.0124 [-0.0250, +0.0014] |
| physics | 0.3326 | 0.4077 | (0.5, temp, 0.9) | Attention-Only (best rho) | 0.3476 | +4.5 | -0.0124 [-0.0250, +0.0014] |
| physics | 0.3326 | 0.4077 | (0.5, temp, 0.9) | Shuffled Physics | 0.3685 | +10.8 | -0.0333 [-0.0614, -0.0041] |
| physics | 0.3326 | 0.4077 | (0.5, temp, 0.9) | PhysCache (own calibration) | 0.3352 | +0.8 | - |
| physics | 0.3326 | 0.4077 | (0.5, temp, 0.9) | PhysCache (calibration transferred from data-driven) | 0.3392 | +2.0 | -0.0040 [-0.0110, +0.0033] |

On the physics-informed backbone PhysCache is again closest to the full cache (+0.8 %), but the margin
over attention-only is smaller (+4.5 %) and its interval includes zero. PhysCache's calibrated ρ equals
the best attention-only ρ here (0.9), so the matched and the tuned attention-only control are the same
policy. The calibration differs between backbones (temporal diagnostic, ρ = 0.9, λ = 0.5); transferring
the data-driven calibration costs about one percentage point (+2.0 %), within noise of the backbone's
own calibration. The physics-informed backbone was trained for seed 0 only.

## 8. Replication across three seeds

| Quantity | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Full-cache test RMSE (persistence) | 0.3024 (0.8095) | 0.3931 (0.7273) | 0.3632 (0.6887) |
| Calibrated (λ, weights, ρ); best ρ of attention-only | (0.75, spat, 0.5); 0.9 | (0.25, temp+spat, 0.0); 0.9 | (0.5, temp+pde, 0.0); 0.9 |
| ΔRMSE % at r = 0.10 / 0.15 / 0.25 / 0.50 — PhysCache | +51.9 / +5.2 / -1.0 / -0.1 | +15.6 / +3.1 / +1.1 / +0.0 | +34.6 / +6.8 / -0.4 / -0.1 |
| ΔRMSE % at r = 0.10 / 0.15 / 0.25 / 0.50 — Physics-only | +49.2 / +6.0 / -0.7 / -0.1 | +13.9 / +4.4 / -0.3 / -0.0 | +39.4 / +6.3 / -0.7 / -0.1 |
| ΔRMSE % at r = 0.10 / 0.15 / 0.25 / 0.50 — Attention-only, best ρ | +72.6 / +21.4 / +2.6 / -0.0 | +20.6 / +5.3 / +0.7 / +0.1 | +39.9 / +8.2 / -0.0 / -0.1 |
| ΔRMSE % at r = 0.10 / 0.15 / 0.25 / 0.50 — Attention-only, matched | +96.8 / +48.6 / +13.5 / +1.6 | +25.8 / +11.3 / +3.4 / +0.1 | +73.6 / +38.2 / +1.8 / -0.1 |
| ΔRMSE % at r = 0.10 / 0.15 / 0.25 / 0.50 — H2O | +95.6 / +59.9 / +13.6 / +0.3 | +29.2 / +20.2 / +5.2 / +0.2 | +82.6 / +33.5 / +5.5 / +1.2 |
| ΔRMSE % at r = 0.10 / 0.15 / 0.25 / 0.50 — Sliding window | +94.1 / +70.8 / +24.0 / +2.7 | +23.7 / +12.0 / +4.7 / +0.5 | +89.5 / +75.1 / +31.8 / +0.5 |
| ΔRMSE % at r = 0.10 / 0.15 / 0.25 / 0.50 — Shuffled physics | +84.7 / +45.1 / +17.6 / +1.9 | +27.9 / +11.4 / +3.5 / +0.2 | +72.3 / +38.3 / +16.4 / -0.1 |
| PhysCache − attention-only (best ρ) RMSE, r = 0.25 | -0.0107 [-0.0203, -0.0014] | +0.0016 [-0.0039, +0.0074] | -0.0016 [-0.0123, +0.0098] |
| PhysCache − attention-only (best ρ) RMSE, r = 0.15 | -0.0491 [-0.0897, -0.0071] | -0.0089 [-0.0218, +0.0011] | -0.0052 [-0.0236, +0.0149] |
| PhysCache − attention-only (best ρ) RMSE, r = 0.10 | -0.0628 [-0.1058, -0.0132] | -0.0199 [-0.0370, -0.0053] | -0.0194 [-0.0729, +0.0277] |
| PhysCache − attention-only (matched) RMSE, r = 0.25 | -0.0436 [-0.0706, -0.0193] | -0.0091 [-0.0152, -0.0024] | -0.0083 [-0.0189, +0.0013] |
| PhysCache − attention-only (matched) RMSE, r = 0.15 | -0.1313 [-0.1730, -0.0884] | -0.0322 [-0.0511, -0.0159] | -0.1141 [-0.1394, -0.0897] |
| PhysCache − sliding window RMSE, r = 0.25 | -0.0756 [-0.1035, -0.0450] | -0.0141 [-0.0285, +0.0002] | -0.1172 [-0.1420, -0.0900] |
| PhysCache − H2O RMSE, r = 0.25 | -0.0439 [-0.0737, -0.0206] | -0.0160 [-0.0280, -0.0045] | -0.0215 [-0.0344, -0.0102] |
| PhysCache − full cache RMSE, r = 0.25 | -0.0029 [-0.0078, +0.0018] | +0.0043 [+0.0009, +0.0083] | -0.0016 [-0.0091, +0.0068] |
| PhysCache − physics-only RMSE, r = 0.25 | -0.0009 [-0.0027, +0.0008] | +0.0055 [+0.0009, +0.0125] | +0.0008 [-0.0021, +0.0035] |
| ΔRMSE % at r = 0.25 for λ = 0 / 0.25 / 0.5 / 0.75 / 1 | +13.5 / -0.5 / -1.1 / -1.0 / -0.7 | +3.4 / +1.1 / +0.5 / -0.4 / -0.3 | +1.8 / +0.2 / -0.4 / -0.5 / -0.7 |
| H3: PhysCache − shuffled RMSE, r = 0.25 | -0.0403 [-0.0597, -0.0222] | -0.0106 [-0.0197, -0.0006] | -0.0562 [-0.0750, -0.0374] |
| PhysCache − attention-only (best ρ) E_grad, r = 0.25 | -0.00103 [-0.00198, -0.00012] | -0.00004 [-0.00055, +0.00049] | -0.00013 [-0.00113, +0.00070] |
| PhysCache − attention-only (best ρ) E_pde, r = 0.25 | -0.0120 [-0.0278, +0.0053] | -0.0118 [-0.0234, -0.0018] | +0.0042 [-0.0174, +0.0253] |
| PhysCache − attention-only (best ρ) spectral error, r = 0.25 | -0.0075 [-0.0155, +0.0007] | +0.0032 [-0.0011, +0.0074] | +0.0050 [-0.0043, +0.0144] |
| PhysCache − attention-only (best ρ) mass drift, r = 0.25 | -0.0066 [-0.0120, -0.0014] | +0.0004 [-0.0011, +0.0018] | +0.0049 [-0.0019, +0.0133] |
| E_pde at r = 0.25, lowest–highest over all policies (ground truth) | 0.78–1.13 (0.0043) | 0.68–0.76 (0.0036) | 1.01–1.19 (0.0042) |
| Step-time speed-up vs full cache, r = 0.25 — sliding window / attention-only (best ρ) / physics-only / PhysCache | 1.31× / 0.89× / 1.06× / 0.79× | 1.24× / 0.90× / 0.97× / 0.77× | 1.26× / 0.90× / 0.96× / 0.78× |
| The same, median of 5 repeated measurements (`results/latency_repeats.md`) | 1.18× / 0.89× / 0.97× / 0.78× | 1.23× / 0.93× / 1.02× / 0.82× | 1.27× / 0.94× / 1.01× / 0.83× |
| H1: P@10 %, h = 15, joint − attention | 0.246 [0.188, 0.308] | 0.153 [0.105, 0.200] | 0.093 [0.038, 0.145] |
| H1: Spearman with signed I_oracle, h = 15 — joint / attention | 0.024 / 0.055 | -0.001 / 0.026 | 0.023 / 0.017 |
| H1: Spearman joint − attention, single tokens, h = 5; h = 15 | 0.016 [-0.037, 0.072]; -0.031 [-0.073, 0.009] | -0.050 [-0.131, 0.036]; -0.027 [-0.068, 0.018] | 0.034 [-0.019, 0.092]; 0.005 [-0.047, 0.058] |
| H1: Spearman joint − attention, 2 × 2 patch groups, h = 5; h = 15 | 0.081 [0.009, 0.150]; 0.076 [0.015, 0.134] | -0.042 [-0.123, 0.032]; -0.001 [-0.052, 0.048] | 0.060 [-0.012, 0.133]; -0.013 [-0.086, 0.065] |
| H1: Spearman joint − attention, temporal blocks, h = 5; h = 15 | 0.040 [-0.003, 0.085]; 0.030 [-0.018, 0.071] | 0.048 [0.003, 0.088]; -0.000 [-0.052, 0.045] | 0.188 [0.076, 0.304]; 0.176 [0.057, 0.318] |
| H1: Spearman joint − physics, single tokens, h = 5; h = 15 | 0.013 [0.000, 0.025]; 0.023 [0.015, 0.031] | 0.018 [-0.013, 0.048]; -0.001 [-0.037, 0.034] | 0.000 [-0.025, 0.026]; 0.020 [0.000, 0.038] |
| H1: block-level Spearman with I_oracle, h = 5 — joint / physics / attention / recency | -0.29 / -0.22 / -0.33 / -0.28 | -0.07 / 0.20 / -0.12 / -0.17 | -0.03 / 0.06 / -0.22 / -0.01 |
| H1: block-level Spearman with I_oracle, h = 15 — joint / physics / attention / recency | 0.06 / -0.03 / 0.03 / 0.09 | -0.03 / 0.06 / -0.03 / -0.01 | 0.35 / 0.35 / 0.18 / 0.40 |
| H1: P@10 %, h = 15 — joint / attention / shuffled | 0.437 / 0.191 / 0.103 | 0.294 / 0.141 / 0.127 | 0.318 / 0.224 / 0.111 |
| H1: Spearman with \|I_oracle\|, h = 15 — joint / physics / attention | 0.712 / 0.669 / 0.239 | 0.505 / 0.578 / 0.194 | 0.672 / 0.663 / 0.225 |
| H1 set level: evict lowest 75 %, h = 15 (×10⁻³ MSE) — joint / attention / random | -2.2 / 38.8 / 38.5 | 1.5 / 3.8 / -1.8 | -0.2 / 14.3 / 56.9 |
| H1 set level: joint − attention, lowest 75 % (×10⁻³) | -41.0 [-71.6, -17.9] | -2.3 [-8.1, 3.0] | -14.5 [-29.0, -2.6] |
| H2: matched sets, HL − LL, h = 15 (×10⁻³) | 0.46 [-1.40, 2.58] | -0.65 [-4.07, 2.64] | 0.16 [-1.70, 2.14] |
| H2: matched sets, HL − LL, h = 5 (×10⁻³) | -0.10 [-0.74, 0.55] | 0.23 [-0.58, 1.04] | 0.48 [0.01, 1.01] |
| H2: single tokens within the same age, HL − LL, h = 15 (×10⁻⁶) | 10.9 [-43.0, 58.4] | -5.9 [-38.6, 26.2] | 27.1 [-19.6, 79.9] |
| H2: single tokens within the same age, HL − LL, h = 5 (×10⁻⁶) | 2.2 [-3.9, 10.1] | -5.7 [-13.5, 1.7] | 17.0 [3.9, 32.7] |
| H2: mean \|I_oracle\| of a G_HL / G_LL token, h = 15 (×10⁻⁶) | 166.5 / 5.4 | 127.0 / 4.5 | 167.1 / 6.5 |
| Share of tokens with above-median attention: high-physics / low-physics | 52.9 % / 53.8 % | 43.9 % / 55.1 % | 58.8 % / 48.8 % |
| Projection filter vs vanilla PhysCache, RMSE %, clean: r = 0.25 / 0.15 / 0.10 (* = significant) | -4.9* / -4.1* / -3.8* | -2.4* / -2.5* / -1.1 | not run |
| Projection filter vs vanilla PhysCache, RMSE %, noisy: r = 0.25 / 0.15 / 0.10 (* = significant) | -8.0* / -6.9* / -3.0* | -4.4* / -4.4* / -2.8* | not run |
| Spectral filter vs vanilla PhysCache, RMSE %, clean: r = 0.25 / 0.15 / 0.10 (* = significant) | +0.2* / +0.3 / -3.5 | -0.6* / -0.1 / +0.6 | not run |
| Spectral filter vs vanilla PhysCache, RMSE %, noisy: r = 0.25 / 0.15 / 0.10 (* = significant) | +0.3* / +0.2 / -1.3 | -0.7* / -0.4* / -0.3 | not run |
| Regime gate vs vanilla PhysCache, RMSE %, clean: r = 0.25 / 0.15 / 0.10 (* = significant) | +0.1 / -0.3 / +4.2 | -0.5* / +0.5 / -0.8 | not run |
| Regime gate vs vanilla PhysCache, RMSE %, noisy: r = 0.25 / 0.15 / 0.10 (* = significant) | +0.1 / -0.1 / +7.4 | -0.6* / -0.2 / -0.7 | not run |
| Transport filter vs vanilla PhysCache, RMSE %, clean: r = 0.25 / 0.15 / 0.10 (* = significant) | +0.0 / +0.1 / -0.4 | +0.0 / -0.2 / -0.6 | not run |
| Transport filter vs vanilla PhysCache, RMSE %, noisy: r = 0.25 / 0.15 / 0.10 (* = significant) | +0.0* / +0.2 / +1.0 | -0.2* / -0.2 / -0.1 | not run |
| All four filters vs vanilla PhysCache, RMSE %, clean: r = 0.25 / 0.15 / 0.10 (* = significant) | -4.7* / -3.3* / +5.4 | -2.8* / -1.8* / -2.2* | not run |
| All four filters vs vanilla PhysCache, RMSE %, noisy: r = 0.25 / 0.15 / 0.10 (* = significant) | -7.8* / -6.2* / +5.3 | -5.1* / -4.4* / -4.2* | not run |
| Vanilla with ρ re-calibrated on noisy validation vs vanilla PhysCache, RMSE %, clean: r = 0.25 / 0.15 / 0.10 (* = significant) | +0.1 / +1.2 / -8.8* | +0.1 / -0.3 / -3.1* | not run |
| Vanilla with ρ re-calibrated on noisy validation vs vanilla PhysCache, RMSE %, noisy: r = 0.25 / 0.15 / 0.10 (* = significant) | +0.1 / +0.6 / -5.9* | -0.0 / -0.4 / -2.8* | not run |
| Full cache + projection vs full cache, RMSE %: clean / noisy (* = significant) | -4.5* / -7.6* | -2.1* / -4.2* | not run |
| All four filters − projection alone, RMSE, clean: r = 0.25 / 0.15 / 0.10 | +0.0006 / +0.0025 / +0.0422 | -0.0017 / +0.0027 / -0.0046 | not run |
| Spectral filter, PDE-only weights, noisy, r = 0.25: ΔRMSE % raw → filtered | +12.7 → -1.2 | +3.3 → +1.6 | not run |
| Spectral filter, PDE-only weights, noisy: filtered − raw RMSE at r = 0.25 / 0.15 / 0.10 (* = significant) | -0.0443* / -0.0725* / -0.0368* | -0.0070* / -0.0196* / -0.0243* | not run |
| Spectral filter, PDE-only weights, clean: filtered − raw RMSE at r = 0.25 / 0.15 / 0.10 (* = significant) | -0.0090* / +0.0046 / +0.0503* | +0.0029 / -0.0058 / -0.0043 | not run |
| Spectral filter, uniform weights, noisy: filtered − raw RMSE at r = 0.25 / 0.15 / 0.10 (* = significant) | -0.0004 / -0.0020 / +0.0495* | -0.0036* / -0.0061* / -0.0068* | not run |
| Spectral filter, uniform weights, clean: filtered − raw RMSE at r = 0.25 / 0.15 / 0.10 (* = significant) | +0.0008 / -0.0043 / -0.0045 | -0.0008 / -0.0023 / +0.0041 | not run |
| Noisy / clean rank correlation of the PDE-residual diagnostic: raw → filtered | undefined (constant) → 0.90 | undefined (constant) → 0.99 | not run |
| Step time relative to full cache: vanilla / one filter (min–max) / all four | 1.32× / 1.34–1.48× / 1.71× | 1.26× / 1.36–1.51× / 1.70× | not run |

**Replicated in all three seeds**

* A physics-aware policy has the lowest RMSE at r = 0.10, 0.15 and 0.25: PhysCache in four of the nine
  seed × budget cells, physics-only in five.
* PhysCache has a lower RMSE than the shuffled-physics control, the matched attention-only control, H2O,
  random eviction, the sliding window and StreamingLLM at every budget ≤ 0.25. The difference is
  significant against the shuffled control at r = 0.25 (mean of five permutations) and against matched
  attention-only at r = 0.15 in every seed. It is not significant everywhere: in seed 1 at r = 0.25 the
  intervals against the sliding window (−0.0141 [−0.0285, +0.0002]) and StreamingLLM reach zero.
* Signed single-token oracle importance is essentially uncorrelated with every score (no rank
  correlation above 0.10 in absolute value); top-k retrieval and the correlation with effect magnitude
  favour the physics-aware scores.
* H2 is not established at h = 15, and an intermediate λ is not better than physics-only.
* PhysCache is slower than the full cache in every latency measurement (0.73–0.85× over 15 repetitions);
  score-free eviction is faster (1.11–1.37×).

**Not replicated, or strongly seed-dependent**

* *The margin over tuned attention-only.* It is significant at every budget ≤ 0.25 in seed 0, at
  r = 0.10 only in seed 1, and nowhere in seed 2. Attention-only with ρ = 0.9 matches the full cache at
  r = 0.25 in seeds 1 and 2 (+0.7 %, −0.0 %).
* *How much the backbone needs its history.* A sliding window at r = 0.25 loses 24.0 %, 4.7 % and
  31.8 %. Seed 1's backbone leans least on old context (it also has the highest full-cache RMSE, 0.39),
  so every policy is close to the full cache and all differences shrink. There PhysCache at r = 0.25 is
  significantly *worse* than the full cache, by 1.1 %.
* *The set-level oracle result.* Significant in seeds 0 and 2, absent in seed 1, plausibly for the same
  reason.
* *H2 at the short horizon, and rank correlation for coarser units.* The HL − LL contrast is significant
  only in seed 2 at h = 5. The joint score's rank correlation exceeds that of attention for 2 × 2 patch
  groups only in seed 0, and for temporal blocks only in seed 1 (h = 5) and seed 2.
* *The calibration.* The validation optimum is (λ, weights, ρ) = (0.75, spatial, 0.5), (0.25, temporal +
  spatial, 0.0) and (0.5, temporal + PDE residual, 0.0). With 16 validation trajectories the grid
  optimum is noisy; in seed 1 the calibrated λ = 0.25 was significantly worse on the test set than
  physics-only. Only seed 2 selected a score that uses the hidden wind (through the PDE residual).
* *Whether attention tracks physical activity.* Tokens with above-median attention make up 52.9 % of
  high-physics and 53.8 % of low-physics tokens in seed 0 (unrelated), 43.9 % and 55.1 % in seed 1
  (inverse), 58.8 % and 48.8 % in seed 2 (aligned). In seed 2, where attention is aligned with activity,
  tuned attention-only is statistically as good as PhysCache at every budget. Three seeds are too few to
  call this a relation: in seed 1, where it is inverse, tuned attention-only is also within noise of
  PhysCache at r ≥ 0.15.

## 9. Symbolic-filter ablation (seed 0 tables; seed 1 in `results/symbolic_tables_seed1.md`)

#### Symbolic-filter settings (all calibrated without the test set)

| Filter | Symbolic calibration (training set) | Validation-selected knob(s) |
|---|---|---|
| DynamicRegimeSymbolicGate | Pe_ref = 0.857, Da_ref = 0.997, beta = 2 | {'delta': 0.3, 'lam_span': 0.15, 'tau_age': 4.0} |
| SpectralDiagnosticFilter | Butterworth order 4, cutoff k_c = 5.71 (Nyquist = 16) | {'energy': 0.99} |
| UpstreamTransportSymbolicFilter | r_diff = c sqrt(D_mean (t-s) dt) + L_patch, D_mean = 0.12, dt = 20.0 | {'c_diff': 1.0, 'floor': 0.75} |
| PhysicalProjectionFilter | Butterworth order 8, cutoff k_c = 8.21; bounds u in [0.222, 1.015], c in [-0.009, 0.464] | {'energy': 0.999} |

Vanilla PhysCache uses the clean validation calibration lambda = 0.75, weights = `spat`, rho = 0.5. Re-calibration on noisy validation data selects lambda = 0.75, weights = `spat`, rho = 0.0. Knob selection objective: mean over r in [0.25, 0.15, 0.1] of 0.5 * (clean validation RMSE + noisy validation RMSE, 2 noise seeds).

#### r = 0.25 (B = 384), clean rollout

| Variant | RMSE | Delta_RMSE % vs full | RMSE diff vs vanilla [95 % CI] | E_grad | E_pde | Spectral err. | HF energy log10 ratio | Mass drift | Var. drift |
|---|---|---|---|---|---|---|---|---|---|
| Full KV Cache | 0.3024 | +0.0 | - | 0.02116 | 0.9902 | 0.1236 | +1.05 | 0.0418 | 0.0663 |
| Full KV Cache + projection | 0.2889 | -4.5 | -0.0106 [-0.0217, +0.0005] | 0.01547 | 0.1518 | 0.1166 | -0.21 | 0.0485 | 0.0678 |
| Sliding Window | 0.3751 | +24.0 | +0.0756 [+0.0450, +0.1035] | 0.02549 | 0.8694 | 0.1646 | +1.01 | 0.0483 | 0.1252 |
| Vanilla PhysCache (re-calibrated on noisy validation) | 0.2997 | -0.9 | +0.0002 [-0.0005, +0.0012] | 0.02086 | 0.9937 | 0.1219 | +1.05 | 0.0345 | 0.0686 |
| Matched Attention-Only (lam=0) | 0.3431 | +13.5 | +0.0436 [+0.0193, +0.0706] | 0.02437 | 1.0163 | 0.1371 | +1.05 | 0.0383 | 0.0874 |
| Vanilla PhysCache | 0.2995 | -1.0 | - | 0.02082 | 0.9921 | 0.1218 | +1.05 | 0.0346 | 0.0685 |
| + DynamicRegimeSymbolicGate | 0.2997 | -0.9 | +0.0002 [-0.0006, +0.0010] | 0.02084 | 0.9922 | 0.1221 | +1.05 | 0.0343 | 0.0689 |
| + SpectralDiagnosticFilter | 0.3001 | -0.8 | +0.0006 [+0.0000, +0.0013] | 0.02084 | 0.9921 | 0.1224 | +1.05 | 0.0348 | 0.0692 |
| + UpstreamTransportSymbolicFilter | 0.2996 | -0.9 | +0.0001 [-0.0003, +0.0006] | 0.02084 | 0.9938 | 0.1222 | +1.05 | 0.0347 | 0.0688 |
| + PhysicalProjectionFilter | 0.2847 | -5.8 | -0.0148 [-0.0224, -0.0069] | 0.01519 | 0.1548 | 0.1135 | -0.21 | 0.0388 | 0.0702 |
| Symbolic-PhysCache (all 4) | 0.2853 | -5.6 | -0.0141 [-0.0224, -0.0056] | 0.01523 | 0.1551 | 0.1139 | -0.21 | 0.0384 | 0.0706 |

#### r = 0.25 (B = 384), noisy rollout (sigma = 0.03, mean over 5 noise realisations)

| Variant | RMSE | Delta_RMSE % vs full | RMSE diff vs vanilla [95 % CI] | E_grad | E_pde | Spectral err. | HF energy log10 ratio | Mass drift | Var. drift |
|---|---|---|---|---|---|---|---|---|---|
| Full KV Cache | 0.3192 | +0.0 | - | 0.02535 | 2.0980 | 0.1307 | +1.23 | 0.0431 | 0.0684 |
| Full KV Cache + projection | 0.2948 | -7.6 | -0.0212 [-0.0318, -0.0106] | 0.01625 | 0.1720 | 0.1182 | -0.16 | 0.0492 | 0.0699 |
| Sliding Window | 0.3881 | +21.6 | +0.0721 [+0.0419, +0.1000] | 0.02954 | 1.9752 | 0.1698 | +1.21 | 0.0485 | 0.1199 |
| Vanilla PhysCache (re-calibrated on noisy validation) | 0.3164 | -0.9 | +0.0004 [-0.0001, +0.0010] | 0.02503 | 2.1007 | 0.1288 | +1.23 | 0.0356 | 0.0704 |
| Matched Attention-Only (lam=0) | 0.3580 | +12.2 | +0.0420 [+0.0216, +0.0655] | 0.02854 | 2.1198 | 0.1454 | +1.23 | 0.0393 | 0.0878 |
| Vanilla PhysCache | 0.3160 | -1.0 | - | 0.02501 | 2.1005 | 0.1288 | +1.23 | 0.0354 | 0.0704 |
| + DynamicRegimeSymbolicGate | 0.3163 | -0.9 | +0.0002 [-0.0005, +0.0010] | 0.02501 | 2.1000 | 0.1287 | +1.23 | 0.0354 | 0.0704 |
| + SpectralDiagnosticFilter | 0.3168 | -0.7 | +0.0008 [+0.0001, +0.0016] | 0.02503 | 2.0990 | 0.1293 | +1.23 | 0.0359 | 0.0709 |
| + UpstreamTransportSymbolicFilter | 0.3162 | -0.9 | +0.0001 [+0.0000, +0.0003] | 0.02502 | 2.1014 | 0.1289 | +1.23 | 0.0356 | 0.0704 |
| + PhysicalProjectionFilter | 0.2908 | -8.9 | -0.0252 [-0.0327, -0.0178] | 0.01597 | 0.1743 | 0.1150 | -0.16 | 0.0396 | 0.0727 |
| Symbolic-PhysCache (all 4) | 0.2913 | -8.7 | -0.0247 [-0.0328, -0.0168] | 0.01599 | 0.1746 | 0.1153 | -0.16 | 0.0394 | 0.0728 |

At r = 0.25 vanilla PhysCache already matches the full cache, so the three filters that act on cache
selection have no headroom. The same tables at tighter budgets:

#### r = 0.15 (B = 230), clean rollout

| Variant | RMSE | Delta_RMSE % vs full | RMSE diff vs vanilla [95 % CI] | E_grad | E_pde | Spectral err. | HF energy log10 ratio | Mass drift | Var. drift |
|---|---|---|---|---|---|---|---|---|---|
| Full KV Cache | 0.3024 | +0.0 | - | 0.02116 | 0.9902 | 0.1236 | +1.05 | 0.0418 | 0.0663 |
| Full KV Cache + projection | 0.2889 | -4.5 | -0.0292 [-0.0455, -0.0126] | 0.01547 | 0.1518 | 0.1166 | -0.21 | 0.0485 | 0.0678 |
| Sliding Window | 0.5164 | +70.8 | +0.1983 [+0.1480, +0.2462] | 0.03740 | 0.8002 | 0.2367 | +0.98 | 0.1041 | 0.1912 |
| Vanilla PhysCache (re-calibrated on noisy validation) | 0.3218 | +6.4 | +0.0037 [-0.0002, +0.0082] | 0.02192 | 0.9602 | 0.1304 | +1.03 | 0.0371 | 0.0863 |
| Matched Attention-Only (lam=0) | 0.4495 | +48.6 | +0.1313 [+0.0884, +0.1730] | 0.03165 | 0.9191 | 0.2160 | +1.01 | 0.0880 | 0.1702 |
| Vanilla PhysCache | 0.3181 | +5.2 | - | 0.02151 | 0.9503 | 0.1292 | +1.03 | 0.0357 | 0.0846 |
| + DynamicRegimeSymbolicGate | 0.3172 | +4.9 | -0.0009 [-0.0049, +0.0022] | 0.02162 | 0.9774 | 0.1293 | +1.04 | 0.0372 | 0.0849 |
| + SpectralDiagnosticFilter | 0.3189 | +5.5 | +0.0008 [-0.0029, +0.0054] | 0.02174 | 0.9658 | 0.1281 | +1.04 | 0.0351 | 0.0830 |
| + UpstreamTransportSymbolicFilter | 0.3184 | +5.3 | +0.0003 [-0.0020, +0.0024] | 0.02149 | 0.9481 | 0.1304 | +1.03 | 0.0363 | 0.0859 |
| + PhysicalProjectionFilter | 0.3050 | +0.9 | -0.0131 [-0.0197, -0.0065] | 0.01621 | 0.1492 | 0.1194 | -0.23 | 0.0362 | 0.0880 |
| Symbolic-PhysCache (all 4) | 0.3075 | +1.7 | -0.0106 [-0.0186, -0.0024] | 0.01640 | 0.1507 | 0.1236 | -0.22 | 0.0412 | 0.0940 |

#### r = 0.15 (B = 230), noisy rollout (sigma = 0.03, mean over 5 noise realisations)

| Variant | RMSE | Delta_RMSE % vs full | RMSE diff vs vanilla [95 % CI] | E_grad | E_pde | Spectral err. | HF energy log10 ratio | Mass drift | Var. drift |
|---|---|---|---|---|---|---|---|---|---|
| Full KV Cache | 0.3192 | +0.0 | - | 0.02535 | 2.0980 | 0.1307 | +1.23 | 0.0431 | 0.0684 |
| Full KV Cache + projection | 0.2948 | -7.6 | -0.0378 [-0.0542, -0.0214] | 0.01625 | 0.1720 | 0.1182 | -0.16 | 0.0492 | 0.0699 |
| Sliding Window | 0.5266 | +65.0 | +0.1940 [+0.1427, +0.2442] | 0.04151 | 1.9117 | 0.2444 | +1.18 | 0.1039 | 0.1866 |
| Vanilla PhysCache (re-calibrated on noisy validation) | 0.3347 | +4.9 | +0.0021 [-0.0008, +0.0065] | 0.02581 | 2.0640 | 0.1378 | +1.22 | 0.0373 | 0.0856 |
| Matched Attention-Only (lam=0) | 0.4605 | +44.3 | +0.1279 [+0.0861, +0.1730] | 0.03572 | 2.0337 | 0.2240 | +1.20 | 0.0872 | 0.1657 |
| Vanilla PhysCache | 0.3326 | +4.2 | - | 0.02550 | 2.0538 | 0.1355 | +1.22 | 0.0363 | 0.0834 |
| + DynamicRegimeSymbolicGate | 0.3324 | +4.1 | -0.0002 [-0.0024, +0.0021] | 0.02564 | 2.0781 | 0.1373 | +1.22 | 0.0381 | 0.0853 |
| + SpectralDiagnosticFilter | 0.3333 | +4.4 | +0.0007 [-0.0021, +0.0041] | 0.02570 | 2.0671 | 0.1358 | +1.22 | 0.0359 | 0.0831 |
| + UpstreamTransportSymbolicFilter | 0.3332 | +4.4 | +0.0006 [-0.0004, +0.0017] | 0.02551 | 2.0528 | 0.1374 | +1.22 | 0.0373 | 0.0854 |
| + PhysicalProjectionFilter | 0.3097 | -3.0 | -0.0229 [-0.0292, -0.0167] | 0.01685 | 0.1677 | 0.1214 | -0.17 | 0.0373 | 0.0902 |
| Symbolic-PhysCache (all 4) | 0.3119 | -2.3 | -0.0207 [-0.0281, -0.0130] | 0.01702 | 0.1688 | 0.1260 | -0.17 | 0.0415 | 0.0967 |

#### r = 0.1 (B = 153), clean rollout

| Variant | RMSE | Delta_RMSE % vs full | RMSE diff vs vanilla [95 % CI] | E_grad | E_pde | Spectral err. | HF energy log10 ratio | Mass drift | Var. drift |
|---|---|---|---|---|---|---|---|---|---|
| Full KV Cache | 0.3024 | +0.0 | - | 0.02116 | 0.9902 | 0.1236 | +1.05 | 0.0418 | 0.0663 |
| Full KV Cache + projection | 0.2889 | -4.5 | -0.1703 [-0.2325, -0.1183] | 0.01547 | 0.1518 | 0.1166 | -0.21 | 0.0485 | 0.0678 |
| Sliding Window | 0.5870 | +94.1 | +0.1279 [+0.0790, +0.1731] | 0.04580 | 0.8293 | 0.2365 | +0.99 | 0.1034 | 0.1896 |
| Vanilla PhysCache (re-calibrated on noisy validation) | 0.4187 | +38.5 | -0.0405 [-0.0793, -0.0076] | 0.03001 | 0.9006 | 0.1744 | +1.02 | 0.0589 | 0.1256 |
| Matched Attention-Only (lam=0) | 0.5951 | +96.8 | +0.1359 [+0.0819, +0.1958] | 0.04701 | 0.8755 | 0.2456 | +1.00 | 0.1075 | 0.1946 |
| Vanilla PhysCache | 0.4592 | +51.9 | - | 0.03374 | 0.9072 | 0.1948 | +1.02 | 0.0708 | 0.1424 |
| + DynamicRegimeSymbolicGate | 0.4785 | +58.2 | +0.0193 [-0.0225, +0.0525] | 0.03605 | 0.9597 | 0.1860 | +1.04 | 0.0668 | 0.1362 |
| + SpectralDiagnosticFilter | 0.4432 | +46.6 | -0.0160 [-0.0405, +0.0017] | 0.03234 | 0.9186 | 0.1933 | +1.02 | 0.0673 | 0.1406 |
| + UpstreamTransportSymbolicFilter | 0.4572 | +51.2 | -0.0020 [-0.0238, +0.0201] | 0.03340 | 0.8781 | 0.1978 | +1.02 | 0.0738 | 0.1494 |
| + PhysicalProjectionFilter | 0.4416 | +46.0 | -0.0176 [-0.0370, -0.0019] | 0.02759 | 0.1441 | 0.1884 | -0.23 | 0.0710 | 0.1507 |
| Symbolic-PhysCache (all 4) | 0.4838 | +60.0 | +0.0246 [-0.0163, +0.0564] | 0.03129 | 0.1491 | 0.2019 | -0.24 | 0.0807 | 0.1735 |

#### r = 0.1 (B = 153), noisy rollout (sigma = 0.03, mean over 5 noise realisations)

| Variant | RMSE | Delta_RMSE % vs full | RMSE diff vs vanilla [95 % CI] | E_grad | E_pde | Spectral err. | HF energy log10 ratio | Mass drift | Var. drift |
|---|---|---|---|---|---|---|---|---|---|
| Full KV Cache | 0.3192 | +0.0 | - | 0.02535 | 2.0980 | 0.1307 | +1.23 | 0.0431 | 0.0684 |
| Full KV Cache + projection | 0.2948 | -7.6 | -0.1662 [-0.2259, -0.1184] | 0.01625 | 0.1720 | 0.1182 | -0.16 | 0.0492 | 0.0699 |
| Sliding Window | 0.5943 | +86.2 | +0.1333 [+0.0866, +0.1760] | 0.04965 | 1.9414 | 0.2444 | +1.18 | 0.1034 | 0.1854 |
| Vanilla PhysCache (re-calibrated on noisy validation) | 0.4337 | +35.9 | -0.0273 [-0.0508, -0.0068] | 0.03445 | 2.0184 | 0.1852 | +1.21 | 0.0602 | 0.1245 |
| Matched Attention-Only (lam=0) | 0.5995 | +87.8 | +0.1384 [+0.0907, +0.1895] | 0.05059 | 1.9960 | 0.2563 | +1.19 | 0.1081 | 0.1932 |
| Vanilla PhysCache | 0.4610 | +44.4 | - | 0.03695 | 2.0191 | 0.1998 | +1.20 | 0.0703 | 0.1381 |
| + DynamicRegimeSymbolicGate | 0.4953 | +55.2 | +0.0343 [-0.0046, +0.0658] | 0.04042 | 2.0708 | 0.1998 | +1.22 | 0.0700 | 0.1389 |
| + SpectralDiagnosticFilter | 0.4549 | +42.5 | -0.0061 [-0.0148, +0.0011] | 0.03624 | 2.0180 | 0.2027 | +1.20 | 0.0704 | 0.1418 |
| + UpstreamTransportSymbolicFilter | 0.4658 | +45.9 | +0.0048 [-0.0155, +0.0242] | 0.03737 | 1.9946 | 0.2000 | +1.20 | 0.0710 | 0.1399 |
| + PhysicalProjectionFilter | 0.4472 | +40.1 | -0.0139 [-0.0215, -0.0073] | 0.02851 | 0.1636 | 0.1918 | -0.18 | 0.0717 | 0.1524 |
| Symbolic-PhysCache (all 4) | 0.4857 | +52.2 | +0.0246 [-0.0048, +0.0491] | 0.03191 | 0.1683 | 0.2041 | -0.18 | 0.0794 | 0.1742 |

#### Gains of each filter over vanilla PhysCache, in % of the vanilla value (negative = better)

| Budget | Filter | clean: RMSE | clean: E_grad | clean: E_pde | clean: spectral | noisy: RMSE | noisy: E_grad | noisy: E_pde | noisy: spectral |
|---|---|---|---|---|---|---|---|---|---|
| r = 0.25 | + DynamicRegimeSymbolicGate | +0.1 | +0.1 | +0.0 | +0.2 | +0.1 | +0.0 | -0.0 | -0.1 |
| r = 0.25 | + SpectralDiagnosticFilter | +0.2 | +0.1 | -0.0 | +0.4 | +0.3 | +0.1 | -0.1 | +0.4 |
| r = 0.25 | + UpstreamTransportSymbolicFilter | +0.0 | +0.1 | +0.2 | +0.3 | +0.0 | +0.1 | +0.0 | +0.1 |
| r = 0.25 | + PhysicalProjectionFilter | -4.9 | -27.0 | -84.4 | -6.9 | -8.0 | -36.1 | -91.7 | -10.7 |
| r = 0.25 | Symbolic-PhysCache (all 4) | -4.7 | -26.8 | -84.4 | -6.5 | -7.8 | -36.1 | -91.7 | -10.5 |
| r = 0.15 | + DynamicRegimeSymbolicGate | -0.3 | +0.5 | +2.9 | +0.1 | -0.1 | +0.5 | +1.2 | +1.3 |
| r = 0.15 | + SpectralDiagnosticFilter | +0.3 | +1.1 | +1.6 | -0.8 | +0.2 | +0.8 | +0.6 | +0.2 |
| r = 0.15 | + UpstreamTransportSymbolicFilter | +0.1 | -0.1 | -0.2 | +0.9 | +0.2 | +0.1 | -0.0 | +1.4 |
| r = 0.15 | + PhysicalProjectionFilter | -4.1 | -24.6 | -84.3 | -7.6 | -6.9 | -33.9 | -91.8 | -10.4 |
| r = 0.15 | Symbolic-PhysCache (all 4) | -3.3 | -23.8 | -84.1 | -4.3 | -6.2 | -33.2 | -91.8 | -7.0 |
| r = 0.1 | + DynamicRegimeSymbolicGate | +4.2 | +6.9 | +5.8 | -4.5 | +7.4 | +9.4 | +2.6 | -0.0 |
| r = 0.1 | + SpectralDiagnosticFilter | -3.5 | -4.2 | +1.3 | -0.8 | -1.3 | -1.9 | -0.1 | +1.4 |
| r = 0.1 | + UpstreamTransportSymbolicFilter | -0.4 | -1.0 | -3.2 | +1.5 | +1.0 | +1.1 | -1.2 | +0.1 |
| r = 0.1 | + PhysicalProjectionFilter | -3.8 | -18.2 | -84.1 | -3.3 | -3.0 | -22.8 | -91.9 | -4.0 |
| r = 0.1 | Symbolic-PhysCache (all 4) | +5.4 | -7.3 | -83.6 | +3.6 | +5.3 | -13.6 | -91.7 | +2.2 |

Projection applied to the full cache (no eviction), RMSE difference to the plain full cache: clean -0.0135 [-0.0221, -0.0051], noisy -0.0244 [-0.0325, -0.0162].

#### Stress test of the SpectralDiagnosticFilter: diagnostic weights that include the PDE residual

RMSE (Delta_RMSE % vs. full cache of the same regime); the last two columns are the paired RMSE differences filtered - unfiltered [95 % CI] without and with noise (negative = the filter helps).

| Budget | Diagnostic weights | clean, raw | clean, filtered | noisy, raw | noisy, filtered | clean: filtered - raw | noisy: filtered - raw |
|---|---|---|---|---|---|---|---|
| r = 0.25 | `uniform` | 0.2999 (-0.8) | 0.3007 (-0.6) | 0.3175 (-0.5) | 0.3172 (-0.6) | +0.0008 [-0.0029, +0.0034] | -0.0004 [-0.0019, +0.0011] |
| r = 0.25 | `pde` | 0.3082 (+1.9) | 0.2992 (-1.0) | 0.3596 (+12.7) | 0.3153 (-1.2) | -0.0090 [-0.0180, -0.0014] | -0.0443 [-0.0674, -0.0246] |
| r = 0.15 | `uniform` | 0.3256 (+7.7) | 0.3212 (+6.2) | 0.3357 (+5.2) | 0.3337 (+4.6) | -0.0043 [-0.0112, +0.0031] | -0.0020 [-0.0069, +0.0027] |
| r = 0.15 | `pde` | 0.3674 (+21.5) | 0.3720 (+23.0) | 0.4611 (+44.5) | 0.3887 (+21.8) | +0.0046 [-0.0218, +0.0320] | -0.0725 [-0.1106, -0.0362] |
| r = 0.1 | `uniform` | 0.4647 (+53.7) | 0.4601 (+52.2) | 0.4157 (+30.2) | 0.4652 (+45.7) | -0.0045 [-0.0420, +0.0306] | +0.0495 [+0.0106, +0.0851] |
| r = 0.1 | `pde` | 0.5025 (+66.2) | 0.5528 (+82.8) | 0.5989 (+87.6) | 0.5621 (+76.1) | +0.0503 [+0.0191, +0.0845] | -0.0368 [-0.0709, -0.0041] |

#### Robustness of the diagnostics to sigma = 0.03 input noise (observed context of the test set)

Spearman rank correlation between the diagnostic computed from noisy fields and from clean fields, and the mean normalised value assigned to truly quiescent tokens (clean -> noisy).

| Diagnostics | Spearman temp | spat | pde | p (calibrated weights) | p (uniform weights) | quiescent g_temp | quiescent g_spat | quiescent g_pde | tokens with saturated g_pde = 1 under noise |
|---|---|---|---|---|---|---|---|---|---|
| Eqs. 10-12 on raw fields | 0.857 | 0.972 | n/a | 0.972 | 0.935 | 0.013 -> 0.116 | 0.016 -> 0.041 | 0.009 -> 1.000 | 100.0 % |
| with SpectralDiagnosticFilter | 0.915 | 0.994 | 0.902 | 0.994 | 0.942 | 0.014 -> 0.043 | 0.017 -> 0.021 | 0.041 -> 0.171 | 6.2 % |

Quiescent tokens: unfiltered clean uniform-weight score below 0.05 (4488 of 9216 tokens). `n/a`: the noisy diagnostic is constant, so no rank correlation exists.

#### Cache-management cost at r = 0.25 (single sequence, CPU)

| Variant | Median autoregressive step (ms) +/- std of per-run means | Step time relative to full cache |
|---|---|---|
| Full KV Cache | 4.39 +/- 0.51 | 1.00x |
| Matched Attention-Only (lam=0) | 4.97 +/- 0.63 | 1.13x |
| Vanilla PhysCache | 5.78 +/- 0.59 | 1.32x |
| + DynamicRegimeSymbolicGate | 6.46 +/- 0.85 | 1.47x |
| + SpectralDiagnosticFilter | 5.87 +/- 0.70 | 1.34x |
| + UpstreamTransportSymbolicFilter | 6.50 +/- 0.71 | 1.48x |
| + PhysicalProjectionFilter | 6.11 +/- 0.66 | 1.39x |
| Symbolic-PhysCache (all 4) | 7.51 +/- 0.93 | 1.71x |

Reading the ablation:

* **PhysicalProjectionFilter** is the only extension with a consistent effect on accuracy and physical
  consistency. Its RMSE gain over vanilla PhysCache is significant in 11 of the 12 seed × budget ×
  regime cells (the exception is seed 1, r = 0.10, clean: −0.0052 [−0.0109, +0.0003]). It is not a cache
  effect: "Full KV Cache + projection" improves by the same amount (seed 0: −4.5 % clean, −7.6 % noisy
  against the unprojected full cache; seed 1: −2.1 % and −4.2 %). It works by removing the backbone's
  small-scale artefacts and, in the noisy regime, the injected noise before they are fed back: the raw
  forecasts carry about 11× too much energy in the upper half of the resolved band (log₁₀ ratio +1.05),
  the projected ones about 0.6× (−0.21). It costs a little mass-budget fidelity at r = 0.25 (mass drift
  0.0346 → 0.0388) and on the full cache (0.0418 → 0.0485).
* **SpectralDiagnosticFilter** fixes the failure the paper warns about. Under σ = 0.03 noise the raw
  PDE-residual diagnostic is clipped to 1 for every token and carries no information, and the temporal
  diagnostic on quiescent tokens rises from 0.013 to 0.116. After filtering, the residual diagnostic
  keeps a rank correlation of 0.90 with its clean value. This becomes accuracy for score weights that
  rely on the fragile diagnostics: with PDE-only weights under noise the filter is significantly better
  at every budget in both seeds (seed 0, r = 0.25: +12.7 % → −1.2 %, −0.0443 [−0.0674, −0.0246]). It can
  also hurt. At r = 0.10 in seed 0 the PDE-only score gets significantly worse without noise (0.5025 →
  0.5528, +0.0503 [+0.0191, +0.0845]), presumably because the filter also removes real small-scale
  residual signal, and the uniform-weight score gets significantly worse with noise (+0.0495 [+0.0106,
  +0.0851]); in seed 1 uniform weights under noise improve significantly at every budget (−0.004 to
  −0.007). In seed 0 the validation calibration had already chosen the robust spatial-gradient
  diagnostic, and the filter makes RMSE slightly but significantly worse at r = 0.25 (+0.2 to +0.3 %).
  In seed 1 the calibrated score includes the temporal diagnostic and the filter helps slightly (−0.6 %
  clean, −0.7 % noisy, both significant).
* **DynamicRegimeSymbolicGate** has no consistent effect: no significant change in seed 0, a small
  significant gain at r = 0.25 in seed 1 (−0.5 % clean, −0.6 % noisy). At r = 0.10 in seed 0 it raises
  RMSE far more than any other single filter (+4.2 % clean, +7.4 % noisy, neither significant), which is
  the likely reason the combined Symbolic-PhysCache is nominally worse than vanilla there; no
  leave-one-out run was done. With a spatially uniform wind the Péclet indicator is identical for all
  patches of a step, so only the Damköhler indicator distinguishes patches; and because attention adds
  little in this sandbox (Section 4), re-balancing λ by age has little to work with.
* **UpstreamTransportSymbolicFilter** is neutral everywhere (within ±1 %), and validation selected its
  weakest setting (floor 0.75) in both seeds. A plausible reading: tracing a token along the flow finds
  where its *material* is now, but the current frame already contains that material, and what old tokens
  contribute here is evidence about the wind, which does not move with the flow.
* At r = 0.10 results are fragile in general. Re-calibrating on noisy validation data changed only ρ
  (0.5 → 0.0 in seed 0, 0.0 → 0.5 in seed 1), and that alone improved vanilla PhysCache significantly at
  r = 0.10 in both regimes: by 0.041 and 0.027 RMSE in seed 0, more than any filter, and by 0.014 and
  0.013 in seed 1.
* Every extension adds cache-management time. In three single measurements (seed 0, its re-run and
  seed 1) the step time relative to the full cache was 1.26–1.32× for vanilla PhysCache, 1.34–1.64× with
  one filter and 1.70–1.90× with all four.

## 10. Interpretation and limits

**What held.** Ranking tokens by a physical-activity score kept forecast accuracy within about 1 % of
the full cache at a quarter of the KV memory in all three seeds. Its RMSE was lower than that of
recency, H2O and random eviction in every seed, by a wide margin in the two seeds whose backbone depends
strongly on its history, and a shuffled control removed the benefit in every seed. The physics-informed
backbone (seed 0) gave the same ordering.

**What was nuanced.**

* Against attention-only with a tuned decay, the advantage was large in one seed and small or absent in
  two. The paper's matched attention-only control (same ρ as PhysCache) is a handicapped baseline:
  attention-only preferred ρ = 0.9 on every backbone, PhysCache ρ ≤ 0.5 on the three data-driven ones
  (on the physics-informed backbone both preferred 0.9, so the two controls coincide there).
* Physics-only (λ = 1) matched the joint score: at r = 0.25 it was never significantly worse and in
  seed 1 significantly better. It needs no attention weights, which also makes it the only informed
  policy that runs at about the speed of the full cache (0.94–1.15× over 15 repetitions).
* The token-level oracle analysis supports the physics score for effect magnitude and top-k retrieval,
  not for signed rank correlation; rank correlation for coarser units was seed-dependent. The set-level
  deletion test is the informative version.
* The useful budget range is narrow. At r = 0.25 PhysCache is near-lossless and at r = 0.15 it loses
  3–7 %; at r = 0.10 no policy is usable and hyper-parameters matter; at r ≥ 0.5 every policy, including
  a sliding window, is within 3 % of the full cache, so there is nothing to select.
* Effect sizes scale with how much the backbone relies on old context, which differed by a factor of
  five or more between seeds (sliding-window loss at r = 0.25: 4.7 % in seed 1 against 24.0 % and
  31.8 %).

**What did not hold.** H2 as stated (one seed supports it, at h = 5 only), a physical-consistency
advantage beyond RMSE (Eq. 79), the intermediate-λ expectation (Eq. 86), and the latency target.

**Why this sandbox favours PhysCache, and what it therefore cannot show.**

1. *The benchmark.* A quiescent patch is an almost constant field and carries almost no information: the
   only source of information about the hidden wind is the motion of gradients, and only about 30 % of
   the patches contain part of a spot at any time (README, "The sandbox benchmark"). Physical activity
   and information content therefore coincide by construction. In reanalysis data there is no quiescent
   region and transport is observed in every token, so this coincidence may not hold.
2. *The backbone.* To make a 127k-parameter model trainable in minutes, attention heads were initialised
   as position-and-lag stencils. Attention therefore starts out positional, and how far it tracks
   physical activity after training varied from seed to seed. A larger model with content-driven
   attention might give the attention baselines a better chance.
3. *Scale.* One PDE family, one resolution, 16 test trajectories per seed, three seeds for the main
   comparison, two for the filters, one for the physics-informed backbone. Scissorhands, SnapKV and
   PyramidKV were not run. Peak accelerator memory was not measured.
4. *Latency.* For PhysCache, at 64 tokens per step the attention saved by eviction is smaller than the
   cost of materialising attention weights, computing diagnostics and re-gathering the cache. The
   complexity argument of Section 2.9 may pay off at larger N and longer contexts; this experiment
   cannot confirm it.

## 11. Wall-clock

| Step | Seconds | Note |
|---|---|---|
| Simulate 96 trajectories | 14–20 | float64 RK4, cached in `artifacts/` |
| Train data-driven / physics-informed backbone, seed 0, from-scratch re-run | 576 / 549 | no other compute job running |
| Train data-driven backbone, seed 1 / seed 2 | 629 / 593 | no other compute job running |
| Train data-driven / physics-informed backbone, seed 0, original run | 720 / 1067 | other jobs (unit tests, checks) shared the two CPUs for part of the time |
| `run_sandbox_hypotheses.py`, seed 0, from scratch: simulation, 2 backbones, evaluation (`results/rerun_seed0/`) | 1772 | the default command on a fresh clone |
| `run_sandbox_hypotheses.py`, seed 0, cached backbones (2 backbones) | 559 | calibration, H1–H5, oracle rollouts |
| `run_sandbox_hypotheses.py`, seed 1 / seed 2, including simulation and training (1 backbone) | 1241 / 1170 | |
| `run_symbolic_extensions.py`, seed 0 / seed 0 re-run / seed 1 | 285 / 303 / 332 | |
| `latency_repeats.py --seeds 0 1 2 --reps 5` | 239 | latency only |
| `pytest tests/test_physcache.py` | 11–13 | 55 tests |

Times are single measurements on a shared 2-vCPU machine. From scratch, the default hypothesis command
(two backbones) took 29.5 minutes here — between 9 and 10 minutes per backbone and about 10 minutes of
evaluation, half of it the float64 oracle rollouts — and the ablation script about 5 minutes. The
request's target of a few minutes for the whole pipeline was met only by the unit tests. Training is two
thirds of the time; `--backbones data`, `--tf-steps`, `--ro-steps` and `--oracle-per-cell` shorten the
run at the price of dropping H5, a weaker backbone or a smaller oracle sample, none of which was
evaluated, and no GPU or many-core machine was available to test whether hardware alone reaches the
target.

## 12. After the GPU and ERA5 extension

Sections 1–11 are unchanged: they are the simulator results measured on the CPU. The repository has
since gained a GPU execution path, an ERA5 pipeline and a memory / latency profiler (see `README.md`).
What that work did and did not establish:

**The refactor did not change the simulator numbers.** On the same CPU machine, with the final code,

| Check | Outcome |
|---|---|
| `run_sandbox_hypotheses.py` with the shipped checkpoints, compared with `results/hypotheses.json` | 4,597 of 4,597 non-timing values exactly equal |
| `run_symbolic_extensions.py`, compared with `results/symbolic.json` | 2,529 of 2,529 non-timing values exactly equal |
| retraining the seed-0 data-driven backbone with the new DataLoader-based training loop | bit-identical to `artifacts/backbone_data_seed0.pt` |
| retraining the seed-0 physics-informed backbone | bit-identical to `artifacts/backbone_physics_seed0.pt` |
| `pytest` | 118 passed, 3 skipped (the 3 need a CUDA device) |

The comparisons use `scripts/compare_results.py`, which skips wall-clock fields and the record of the
execution environment. Latency in the regenerated files is now taken through the profiler
(`time.perf_counter` on the CPU), which measures the same interval as before.

**No GPU and no ERA5 number exists yet.** The machine used for this work has no GPU, and the
WeatherBench 2 bucket was not reachable from it. The CUDA code paths (TF32, `bf16` / `fp16` autocast,
`torch.cuda.Event` timing, the peak-memory counters) are therefore exercised only indirectly: mixed
precision through CPU autocast, device placement through PyTorch's `meta` device, timing and memory
bookkeeping through injected stand-ins for the CUDA events and counters. The ERA5 pipeline was run
end to end on a synthetic latitude–longitude series (16 × 32 in the tests; 32 × 64 with `L = 90`,
`K = 30`, read from a Zarr store laid out like the WeatherBench 2 files, with DataLoader workers) and
its readers were tested against local Zarr and NetCDF files with the WeatherBench 2 and CDS naming
conventions. Those runs check that the code executes and that its invariants hold; the numbers they
print describe synthetic waves and are not results.

**What the ERA5 experiment is for.** Section 10 notes that the simulator is a favourable case for
PhysCache: the wind is hidden from the forecaster, so the information needed to infer it exists only
in the roughly 30 % of patches where something moves. In ERA5 the wind is part of the state and the
dynamics are active everywhere, so that structural advantage is absent. Whether the conclusions of
Section 1 carry over is an open question until `scripts/run_era5_experiments.py` has been run on the
real data; its outputs (`results/era5_<H>x<W>_<frequency>.json` and `_tables.md`) and those of
`scripts/benchmark_gpu.py` (`results/benchmark_gpu*.json` / `.md`) belong in this section.
