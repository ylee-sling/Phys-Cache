### Symbolic-filter settings (all calibrated without the test set)

| Filter | Symbolic calibration (training set) | Validation-selected knob(s) |
|---|---|---|
| DynamicRegimeSymbolicGate | Pe_ref = 0.906, Da_ref = 0.997, beta = 2 | {'delta': 0.3, 'lam_span': 0.15, 'tau_age': 4.0} |
| SpectralDiagnosticFilter | Butterworth order 4, cutoff k_c = 3.67 (Nyquist = 16) | {'energy': 0.95} |
| UpstreamTransportSymbolicFilter | r_diff = c sqrt(D_mean (t-s) dt) + L_patch, D_mean = 0.12, dt = 20.0 | {'c_diff': 1.0, 'floor': 0.75} |
| PhysicalProjectionFilter | Butterworth order 8, cutoff k_c = 8.22; bounds u in [0.220, 1.015], c in [-0.009, 0.472] | {'energy': 0.999} |

Vanilla PhysCache uses the clean validation calibration lambda = 0.25, weights = `temp+spat`, rho = 0.0. Re-calibration on noisy validation data selects lambda = 0.25, weights = `temp+spat`, rho = 0.5. Knob selection objective: mean over r in [0.25, 0.15, 0.1] of 0.5 * (clean validation RMSE + noisy validation RMSE, 2 noise seeds).

### r = 0.25 (B = 384), clean rollout

| Variant | RMSE | Delta_RMSE % vs full | RMSE diff vs vanilla [95 % CI] | E_grad | E_pde | Spectral err. | HF energy log10 ratio | Mass drift | Var. drift |
|---|---|---|---|---|---|---|---|---|---|
| Full KV Cache | 0.3931 | +0.0 | - | 0.02623 | 0.7359 | 0.1916 | +0.96 | 0.0345 | 0.1467 |
| Full KV Cache + projection | 0.3848 | -2.1 | -0.0125 [-0.0204, -0.0059] | 0.02194 | 0.1012 | 0.1866 | -0.32 | 0.0367 | 0.1518 |
| Sliding Window | 0.4115 | +4.7 | +0.0141 [-0.0002, +0.0285] | 0.02679 | 0.7067 | 0.2635 | +0.95 | 0.0615 | 0.2259 |
| Vanilla PhysCache (re-calibrated on noisy validation) | 0.3977 | +1.2 | +0.0003 [-0.0018, +0.0024] | 0.02650 | 0.7493 | 0.2017 | +0.97 | 0.0391 | 0.1567 |
| Matched Attention-Only (lam=0) | 0.4065 | +3.4 | +0.0091 [+0.0024, +0.0152] | 0.02705 | 0.7269 | 0.2249 | +0.96 | 0.0463 | 0.1837 |
| Vanilla PhysCache | 0.3974 | +1.1 | - | 0.02645 | 0.7438 | 0.2026 | +0.97 | 0.0381 | 0.1576 |
| + DynamicRegimeSymbolicGate | 0.3953 | +0.6 | -0.0021 [-0.0042, -0.0003] | 0.02624 | 0.7416 | 0.1994 | +0.97 | 0.0369 | 0.1544 |
| + SpectralDiagnosticFilter | 0.3952 | +0.5 | -0.0022 [-0.0045, -0.0002] | 0.02631 | 0.7483 | 0.1993 | +0.97 | 0.0372 | 0.1545 |
| + UpstreamTransportSymbolicFilter | 0.3974 | +1.1 | +0.0000 [-0.0006, +0.0006] | 0.02646 | 0.7447 | 0.2024 | +0.97 | 0.0381 | 0.1576 |
| + PhysicalProjectionFilter | 0.3880 | -1.3 | -0.0094 [-0.0166, -0.0028] | 0.02204 | 0.1013 | 0.1953 | -0.31 | 0.0394 | 0.1617 |
| Symbolic-PhysCache (all 4) | 0.3863 | -1.7 | -0.0111 [-0.0197, -0.0038] | 0.02193 | 0.1023 | 0.1912 | -0.31 | 0.0376 | 0.1573 |

### r = 0.25 (B = 384), noisy rollout (sigma = 0.03, mean over 5 noise realisations)

| Variant | RMSE | Delta_RMSE % vs full | RMSE diff vs vanilla [95 % CI] | E_grad | E_pde | Spectral err. | HF energy log10 ratio | Mass drift | Var. drift |
|---|---|---|---|---|---|---|---|---|---|
| Full KV Cache | 0.4079 | +0.0 | - | 0.03042 | 1.8264 | 0.1968 | +1.20 | 0.0344 | 0.1403 |
| Full KV Cache + projection | 0.3909 | -4.2 | -0.0224 [-0.0292, -0.0167] | 0.02280 | 0.1200 | 0.1861 | -0.25 | 0.0362 | 0.1508 |
| Sliding Window | 0.4248 | +4.1 | +0.0115 [-0.0011, +0.0237] | 0.03087 | 1.7949 | 0.2694 | +1.19 | 0.0615 | 0.2193 |
| Vanilla PhysCache (re-calibrated on noisy validation) | 0.4131 | +1.3 | -0.0001 [-0.0018, +0.0018] | 0.03079 | 1.8390 | 0.2076 | +1.20 | 0.0397 | 0.1510 |
| Matched Attention-Only (lam=0) | 0.4209 | +3.2 | +0.0076 [+0.0012, +0.0137] | 0.03124 | 1.8161 | 0.2301 | +1.19 | 0.0466 | 0.1770 |
| Vanilla PhysCache | 0.4133 | +1.3 | - | 0.03077 | 1.8326 | 0.2085 | +1.20 | 0.0387 | 0.1520 |
| + DynamicRegimeSymbolicGate | 0.4110 | +0.7 | -0.0023 [-0.0043, -0.0004] | 0.03054 | 1.8313 | 0.2046 | +1.20 | 0.0373 | 0.1484 |
| + SpectralDiagnosticFilter | 0.4105 | +0.6 | -0.0028 [-0.0053, -0.0003] | 0.03056 | 1.8369 | 0.2050 | +1.20 | 0.0374 | 0.1484 |
| + UpstreamTransportSymbolicFilter | 0.4122 | +1.1 | -0.0010 [-0.0021, -0.0001] | 0.03067 | 1.8331 | 0.2082 | +1.20 | 0.0385 | 0.1518 |
| + PhysicalProjectionFilter | 0.3952 | -3.1 | -0.0181 [-0.0252, -0.0117] | 0.02302 | 0.1202 | 0.1948 | -0.24 | 0.0389 | 0.1609 |
| Symbolic-PhysCache (all 4) | 0.3923 | -3.8 | -0.0210 [-0.0279, -0.0150] | 0.02281 | 0.1213 | 0.1909 | -0.24 | 0.0373 | 0.1565 |

### r = 0.15 (B = 230), clean rollout

| Variant | RMSE | Delta_RMSE % vs full | RMSE diff vs vanilla [95 % CI] | E_grad | E_pde | Spectral err. | HF energy log10 ratio | Mass drift | Var. drift |
|---|---|---|---|---|---|---|---|---|---|
| Full KV Cache | 0.3931 | +0.0 | - | 0.02623 | 0.7359 | 0.1916 | +0.96 | 0.0345 | 0.1467 |
| Full KV Cache + projection | 0.3848 | -2.1 | -0.0203 [-0.0305, -0.0087] | 0.02194 | 0.1012 | 0.1866 | -0.32 | 0.0367 | 0.1518 |
| Sliding Window | 0.4401 | +12.0 | +0.0350 [+0.0216, +0.0513] | 0.02832 | 0.6653 | 0.3011 | +0.94 | 0.0769 | 0.2676 |
| Vanilla PhysCache (re-calibrated on noisy validation) | 0.4038 | +2.7 | -0.0014 [-0.0049, +0.0016] | 0.02672 | 0.7434 | 0.2196 | +0.97 | 0.0437 | 0.1754 |
| Matched Attention-Only (lam=0) | 0.4374 | +11.3 | +0.0322 [+0.0159, +0.0511] | 0.02865 | 0.6918 | 0.2873 | +0.95 | 0.0714 | 0.2538 |
| Vanilla PhysCache | 0.4051 | +3.1 | - | 0.02689 | 0.7375 | 0.2193 | +0.97 | 0.0442 | 0.1764 |
| + DynamicRegimeSymbolicGate | 0.4070 | +3.6 | +0.0019 [-0.0022, +0.0054] | 0.02699 | 0.7350 | 0.2187 | +0.97 | 0.0434 | 0.1763 |
| + SpectralDiagnosticFilter | 0.4046 | +2.9 | -0.0005 [-0.0026, +0.0014] | 0.02687 | 0.7405 | 0.2221 | +0.97 | 0.0449 | 0.1780 |
| + UpstreamTransportSymbolicFilter | 0.4044 | +2.9 | -0.0008 [-0.0032, +0.0014] | 0.02680 | 0.7409 | 0.2192 | +0.97 | 0.0441 | 0.1763 |
| + PhysicalProjectionFilter | 0.3952 | +0.5 | -0.0100 [-0.0167, -0.0040] | 0.02243 | 0.1012 | 0.2110 | -0.32 | 0.0435 | 0.1804 |
| Symbolic-PhysCache (all 4) | 0.3979 | +1.2 | -0.0073 [-0.0165, -0.0000] | 0.02266 | 0.1023 | 0.2117 | -0.31 | 0.0431 | 0.1772 |

### r = 0.15 (B = 230), noisy rollout (sigma = 0.03, mean over 5 noise realisations)

| Variant | RMSE | Delta_RMSE % vs full | RMSE diff vs vanilla [95 % CI] | E_grad | E_pde | Spectral err. | HF energy log10 ratio | Mass drift | Var. drift |
|---|---|---|---|---|---|---|---|---|---|
| Full KV Cache | 0.4079 | +0.0 | - | 0.03042 | 1.8264 | 0.1968 | +1.20 | 0.0344 | 0.1403 |
| Full KV Cache + projection | 0.3909 | -4.2 | -0.0303 [-0.0409, -0.0189] | 0.02280 | 0.1200 | 0.1861 | -0.25 | 0.0362 | 0.1508 |
| Sliding Window | 0.4511 | +10.6 | +0.0299 [+0.0182, +0.0424] | 0.03225 | 1.7537 | 0.3068 | +1.18 | 0.0767 | 0.2605 |
| Vanilla PhysCache (re-calibrated on noisy validation) | 0.4194 | +2.8 | -0.0017 [-0.0044, +0.0006] | 0.03104 | 1.8314 | 0.2258 | +1.20 | 0.0446 | 0.1702 |
| Matched Attention-Only (lam=0) | 0.4476 | +9.7 | +0.0264 [+0.0136, +0.0407] | 0.03245 | 1.7797 | 0.2913 | +1.19 | 0.0707 | 0.2444 |
| Vanilla PhysCache | 0.4211 | +3.2 | - | 0.03119 | 1.8267 | 0.2270 | +1.20 | 0.0456 | 0.1722 |
| + DynamicRegimeSymbolicGate | 0.4204 | +3.1 | -0.0007 [-0.0031, +0.0014] | 0.03115 | 1.8262 | 0.2239 | +1.20 | 0.0439 | 0.1689 |
| + SpectralDiagnosticFilter | 0.4194 | +2.8 | -0.0018 [-0.0033, -0.0001] | 0.03111 | 1.8298 | 0.2259 | +1.20 | 0.0448 | 0.1699 |
| + UpstreamTransportSymbolicFilter | 0.4203 | +3.0 | -0.0008 [-0.0027, +0.0006] | 0.03114 | 1.8284 | 0.2248 | +1.20 | 0.0445 | 0.1703 |
| + PhysicalProjectionFilter | 0.4027 | -1.3 | -0.0184 [-0.0254, -0.0123] | 0.02341 | 0.1203 | 0.2132 | -0.24 | 0.0444 | 0.1817 |
| Symbolic-PhysCache (all 4) | 0.4027 | -1.3 | -0.0184 [-0.0266, -0.0121] | 0.02345 | 0.1214 | 0.2116 | -0.23 | 0.0434 | 0.1769 |

### r = 0.1 (B = 153), clean rollout

| Variant | RMSE | Delta_RMSE % vs full | RMSE diff vs vanilla [95 % CI] | E_grad | E_pde | Spectral err. | HF energy log10 ratio | Mass drift | Var. drift |
|---|---|---|---|---|---|---|---|---|---|
| Full KV Cache | 0.3931 | +0.0 | - | 0.02623 | 0.7359 | 0.1916 | +0.96 | 0.0345 | 0.1467 |
| Full KV Cache + projection | 0.3848 | -2.1 | -0.0694 [-0.0932, -0.0425] | 0.02194 | 0.1012 | 0.1866 | -0.32 | 0.0367 | 0.1518 |
| Sliding Window | 0.4863 | +23.7 | +0.0320 [+0.0110, +0.0586] | 0.03154 | 0.6363 | 0.3447 | +0.92 | 0.0953 | 0.3154 |
| Vanilla PhysCache (re-calibrated on noisy validation) | 0.4404 | +12.0 | -0.0139 [-0.0239, -0.0044] | 0.02890 | 0.6813 | 0.2754 | +0.95 | 0.0691 | 0.2348 |
| Matched Attention-Only (lam=0) | 0.4946 | +25.8 | +0.0403 [+0.0263, +0.0595] | 0.03261 | 0.6405 | 0.3505 | +0.93 | 0.1021 | 0.3178 |
| Vanilla PhysCache | 0.4543 | +15.6 | - | 0.02979 | 0.6738 | 0.2872 | +0.95 | 0.0777 | 0.2511 |
| + DynamicRegimeSymbolicGate | 0.4507 | +14.7 | -0.0036 [-0.0129, +0.0037] | 0.02978 | 0.6784 | 0.2771 | +0.95 | 0.0723 | 0.2399 |
| + SpectralDiagnosticFilter | 0.4569 | +16.2 | +0.0026 [-0.0010, +0.0061] | 0.03007 | 0.6756 | 0.2874 | +0.95 | 0.0788 | 0.2503 |
| + UpstreamTransportSymbolicFilter | 0.4514 | +14.8 | -0.0029 [-0.0089, +0.0032] | 0.02958 | 0.6723 | 0.2867 | +0.94 | 0.0756 | 0.2503 |
| + PhysicalProjectionFilter | 0.4491 | +14.2 | -0.0052 [-0.0109, +0.0003] | 0.02607 | 0.0970 | 0.2793 | -0.32 | 0.0760 | 0.2554 |
| Symbolic-PhysCache (all 4) | 0.4444 | +13.1 | -0.0098 [-0.0186, -0.0018] | 0.02587 | 0.0973 | 0.2693 | -0.32 | 0.0724 | 0.2417 |

### r = 0.1 (B = 153), noisy rollout (sigma = 0.03, mean over 5 noise realisations)

| Variant | RMSE | Delta_RMSE % vs full | RMSE diff vs vanilla [95 % CI] | E_grad | E_pde | Spectral err. | HF energy log10 ratio | Mass drift | Var. drift |
|---|---|---|---|---|---|---|---|---|---|
| Full KV Cache | 0.4079 | +0.0 | - | 0.03042 | 1.8264 | 0.1968 | +1.20 | 0.0344 | 0.1403 |
| Full KV Cache + projection | 0.3909 | -4.2 | -0.0764 [-0.0977, -0.0530] | 0.02280 | 0.1200 | 0.1861 | -0.25 | 0.0362 | 0.1508 |
| Sliding Window | 0.4961 | +21.6 | +0.0289 [+0.0098, +0.0535] | 0.03544 | 1.7250 | 0.3493 | +1.17 | 0.0948 | 0.3067 |
| Vanilla PhysCache (re-calibrated on noisy validation) | 0.4543 | +11.4 | -0.0129 [-0.0211, -0.0048] | 0.03308 | 1.7674 | 0.2829 | +1.19 | 0.0702 | 0.2316 |
| Matched Attention-Only (lam=0) | 0.5022 | +23.1 | +0.0349 [+0.0226, +0.0520] | 0.03627 | 1.7303 | 0.3555 | +1.17 | 0.1018 | 0.3098 |
| Vanilla PhysCache | 0.4672 | +14.5 | - | 0.03400 | 1.7633 | 0.2938 | +1.18 | 0.0779 | 0.2459 |
| + DynamicRegimeSymbolicGate | 0.4640 | +13.8 | -0.0032 [-0.0105, +0.0022] | 0.03395 | 1.7605 | 0.2842 | +1.18 | 0.0736 | 0.2364 |
| + SpectralDiagnosticFilter | 0.4659 | +14.2 | -0.0013 [-0.0032, +0.0005] | 0.03395 | 1.7642 | 0.2894 | +1.18 | 0.0762 | 0.2410 |
| + UpstreamTransportSymbolicFilter | 0.4669 | +14.5 | -0.0004 [-0.0037, +0.0027] | 0.03394 | 1.7630 | 0.2942 | +1.18 | 0.0784 | 0.2461 |
| + PhysicalProjectionFilter | 0.4539 | +11.3 | -0.0133 [-0.0192, -0.0080] | 0.02683 | 0.1148 | 0.2817 | -0.25 | 0.0764 | 0.2566 |
| Symbolic-PhysCache (all 4) | 0.4475 | +9.7 | -0.0197 [-0.0288, -0.0120] | 0.02649 | 0.1151 | 0.2682 | -0.25 | 0.0712 | 0.2413 |

### Gains of each filter over vanilla PhysCache, in % of the vanilla value (negative = better)

| Budget | Filter | clean: RMSE | clean: E_grad | clean: E_pde | clean: spectral | noisy: RMSE | noisy: E_grad | noisy: E_pde | noisy: spectral |
|---|---|---|---|---|---|---|---|---|---|
| r = 0.25 | + DynamicRegimeSymbolicGate | -0.5 | -0.8 | -0.3 | -1.6 | -0.6 | -0.7 | -0.1 | -1.8 |
| r = 0.25 | + SpectralDiagnosticFilter | -0.6 | -0.5 | +0.6 | -1.6 | -0.7 | -0.7 | +0.2 | -1.7 |
| r = 0.25 | + UpstreamTransportSymbolicFilter | +0.0 | +0.1 | +0.1 | -0.1 | -0.2 | -0.3 | +0.0 | -0.1 |
| r = 0.25 | + PhysicalProjectionFilter | -2.4 | -16.7 | -86.4 | -3.6 | -4.4 | -25.2 | -93.4 | -6.6 |
| r = 0.25 | Symbolic-PhysCache (all 4) | -2.8 | -17.1 | -86.3 | -5.6 | -5.1 | -25.9 | -93.4 | -8.4 |
| r = 0.15 | + DynamicRegimeSymbolicGate | +0.5 | +0.4 | -0.3 | -0.3 | -0.2 | -0.1 | -0.0 | -1.4 |
| r = 0.15 | + SpectralDiagnosticFilter | -0.1 | -0.1 | +0.4 | +1.3 | -0.4 | -0.3 | +0.2 | -0.5 |
| r = 0.15 | + UpstreamTransportSymbolicFilter | -0.2 | -0.3 | +0.5 | -0.1 | -0.2 | -0.1 | +0.1 | -1.0 |
| r = 0.15 | + PhysicalProjectionFilter | -2.5 | -16.6 | -86.3 | -3.8 | -4.4 | -24.9 | -93.4 | -6.1 |
| r = 0.15 | Symbolic-PhysCache (all 4) | -1.8 | -15.7 | -86.1 | -3.4 | -4.4 | -24.8 | -93.4 | -6.8 |
| r = 0.1 | + DynamicRegimeSymbolicGate | -0.8 | -0.0 | +0.7 | -3.5 | -0.7 | -0.2 | -0.2 | -3.3 |
| r = 0.1 | + SpectralDiagnosticFilter | +0.6 | +0.9 | +0.3 | +0.1 | -0.3 | -0.1 | +0.1 | -1.5 |
| r = 0.1 | + UpstreamTransportSymbolicFilter | -0.6 | -0.7 | -0.2 | -0.2 | -0.1 | -0.2 | -0.0 | +0.2 |
| r = 0.1 | + PhysicalProjectionFilter | -1.1 | -12.5 | -85.6 | -2.7 | -2.8 | -21.1 | -93.5 | -4.1 |
| r = 0.1 | Symbolic-PhysCache (all 4) | -2.2 | -13.2 | -85.6 | -6.2 | -4.2 | -22.1 | -93.5 | -8.7 |

Projection applied to the full cache (no eviction), RMSE difference to the plain full cache: clean -0.0082 [-0.0150, -0.0019], noisy -0.0170 [-0.0241, -0.0105].

### Stress test of the SpectralDiagnosticFilter: diagnostic weights that include the PDE residual

RMSE (Delta_RMSE % vs. full cache of the same regime); the last two columns are the paired RMSE differences filtered - unfiltered [95 % CI] without and with noise (negative = the filter helps).

| Budget | Diagnostic weights | clean, raw | clean, filtered | noisy, raw | noisy, filtered | clean: filtered - raw | noisy: filtered - raw |
|---|---|---|---|---|---|---|---|
| r = 0.25 | `uniform` | 0.3963 (+0.8) | 0.3955 (+0.6) | 0.4141 (+1.5) | 0.4105 (+0.6) | -0.0008 [-0.0034, +0.0022] | -0.0036 [-0.0061, -0.0012] |
| r = 0.25 | `pde` | 0.3964 (+0.9) | 0.3993 (+1.6) | 0.4214 (+3.3) | 0.4144 (+1.6) | +0.0029 [-0.0051, +0.0118] | -0.0070 [-0.0133, -0.0015] |
| r = 0.15 | `uniform` | 0.4123 (+4.9) | 0.4099 (+4.3) | 0.4300 (+5.4) | 0.4239 (+3.9) | -0.0023 [-0.0087, +0.0029] | -0.0061 [-0.0115, -0.0017] |
| r = 0.15 | `pde` | 0.4218 (+7.3) | 0.4160 (+5.8) | 0.4474 (+9.7) | 0.4278 (+4.9) | -0.0058 [-0.0154, +0.0029] | -0.0196 [-0.0300, -0.0111] |
| r = 0.1 | `uniform` | 0.4587 (+16.7) | 0.4627 (+17.7) | 0.4768 (+16.9) | 0.4700 (+15.2) | +0.0041 [-0.0024, +0.0107] | -0.0068 [-0.0109, -0.0037] |
| r = 0.1 | `pde` | 0.4724 (+20.2) | 0.4681 (+19.1) | 0.5022 (+23.1) | 0.4779 (+17.1) | -0.0043 [-0.0117, +0.0025] | -0.0243 [-0.0333, -0.0164] |

### Robustness of the diagnostics to sigma = 0.03 input noise (observed context of the test set)

Spearman rank correlation between the diagnostic computed from noisy fields and from clean fields, and the mean normalised value assigned to truly quiescent tokens (clean -> noisy).

| Diagnostics | Spearman temp | spat | pde | p (calibrated weights) | p (uniform weights) | quiescent g_temp | quiescent g_spat | quiescent g_pde | tokens with saturated g_pde = 1 under noise |
|---|---|---|---|---|---|---|---|---|---|
| Eqs. 10-12 on raw fields | 0.806 | 0.965 | n/a | 0.923 | 0.920 | 0.011 -> 0.108 | 0.018 -> 0.043 | 0.009 -> 1.000 | 100.0 % |
| with SpectralDiagnosticFilter | 0.919 | 0.998 | 0.987 | 0.978 | 0.989 | 0.013 -> 0.029 | 0.020 -> 0.021 | 0.112 -> 0.128 | 3.8 % |

Quiescent tokens: unfiltered clean uniform-weight score below 0.05 (4892 of 9216 tokens). `n/a`: the noisy diagnostic is constant, so no rank correlation exists.

### Cache-management cost at r = 0.25 (single sequence, CPU)

| Variant | Median autoregressive step (ms) +/- std of per-run means | Step time relative to full cache |
|---|---|---|
| Full KV Cache | 4.50 +/- 0.61 | 1.00x |
| Matched Attention-Only (lam=0) | 4.76 +/- 0.48 | 1.06x |
| Vanilla PhysCache | 5.66 +/- 0.57 | 1.26x |
| + DynamicRegimeSymbolicGate | 6.44 +/- 0.58 | 1.43x |
| + SpectralDiagnosticFilter | 6.17 +/- 0.34 | 1.37x |
| + UpstreamTransportSymbolicFilter | 6.79 +/- 0.62 | 1.51x |
| + PhysicalProjectionFilter | 6.13 +/- 0.56 | 1.36x |
| Symbolic-PhysCache (all 4) | 7.66 +/- 0.84 | 1.70x |

