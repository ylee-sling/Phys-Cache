### Symbolic-filter settings (all calibrated without the test set)

| Filter | Symbolic calibration (training set) | Validation-selected knob(s) |
|---|---|---|
| DynamicRegimeSymbolicGate | Pe_ref = 0.857, Da_ref = 0.997, beta = 2 | {'delta': 0.3, 'lam_span': 0.15, 'tau_age': 4.0} |
| SpectralDiagnosticFilter | Butterworth order 4, cutoff k_c = 5.71 (Nyquist = 16) | {'energy': 0.99} |
| UpstreamTransportSymbolicFilter | r_diff = c sqrt(D_mean (t-s) dt) + L_patch, D_mean = 0.12, dt = 20.0 | {'c_diff': 1.0, 'floor': 0.75} |
| PhysicalProjectionFilter | Butterworth order 8, cutoff k_c = 8.21; bounds u in [0.222, 1.015], c in [-0.009, 0.464] | {'energy': 0.999} |

Vanilla PhysCache uses the clean validation calibration lambda = 0.75, weights = `spat`, rho = 0.5. Re-calibration on noisy validation data selects lambda = 0.75, weights = `spat`, rho = 0.0. Knob selection objective: mean over r in [0.25, 0.15, 0.1] of 0.5 * (clean validation RMSE + noisy validation RMSE, 2 noise seeds).

### r = 0.25 (B = 384), clean rollout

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

### r = 0.25 (B = 384), noisy rollout (sigma = 0.03, mean over 5 noise realisations)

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

### r = 0.15 (B = 230), clean rollout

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

### r = 0.15 (B = 230), noisy rollout (sigma = 0.03, mean over 5 noise realisations)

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

### r = 0.1 (B = 153), clean rollout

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

### r = 0.1 (B = 153), noisy rollout (sigma = 0.03, mean over 5 noise realisations)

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

### Gains of each filter over vanilla PhysCache, in % of the vanilla value (negative = better)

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

### Stress test of the SpectralDiagnosticFilter: diagnostic weights that include the PDE residual

RMSE (Delta_RMSE % vs. full cache of the same regime); the last two columns are the paired RMSE differences filtered - unfiltered [95 % CI] without and with noise (negative = the filter helps).

| Budget | Diagnostic weights | clean, raw | clean, filtered | noisy, raw | noisy, filtered | clean: filtered - raw | noisy: filtered - raw |
|---|---|---|---|---|---|---|---|
| r = 0.25 | `uniform` | 0.2999 (-0.8) | 0.3007 (-0.6) | 0.3175 (-0.5) | 0.3172 (-0.6) | +0.0008 [-0.0029, +0.0034] | -0.0004 [-0.0019, +0.0011] |
| r = 0.25 | `pde` | 0.3082 (+1.9) | 0.2992 (-1.0) | 0.3596 (+12.7) | 0.3153 (-1.2) | -0.0090 [-0.0180, -0.0014] | -0.0443 [-0.0674, -0.0246] |
| r = 0.15 | `uniform` | 0.3256 (+7.7) | 0.3212 (+6.2) | 0.3357 (+5.2) | 0.3337 (+4.6) | -0.0043 [-0.0112, +0.0031] | -0.0020 [-0.0069, +0.0027] |
| r = 0.15 | `pde` | 0.3674 (+21.5) | 0.3720 (+23.0) | 0.4611 (+44.5) | 0.3887 (+21.8) | +0.0046 [-0.0218, +0.0320] | -0.0725 [-0.1106, -0.0362] |
| r = 0.1 | `uniform` | 0.4647 (+53.7) | 0.4601 (+52.2) | 0.4157 (+30.2) | 0.4652 (+45.7) | -0.0045 [-0.0420, +0.0306] | +0.0495 [+0.0106, +0.0851] |
| r = 0.1 | `pde` | 0.5025 (+66.2) | 0.5528 (+82.8) | 0.5989 (+87.6) | 0.5621 (+76.1) | +0.0503 [+0.0191, +0.0845] | -0.0368 [-0.0709, -0.0041] |

### Robustness of the diagnostics to sigma = 0.03 input noise (observed context of the test set)

Spearman rank correlation between the diagnostic computed from noisy fields and from clean fields, and the mean normalised value assigned to truly quiescent tokens (clean -> noisy).

| Diagnostics | Spearman temp | spat | pde | p (calibrated weights) | p (uniform weights) | quiescent g_temp | quiescent g_spat | quiescent g_pde | tokens with saturated g_pde = 1 under noise |
|---|---|---|---|---|---|---|---|---|---|
| Eqs. 10-12 on raw fields | 0.857 | 0.972 | n/a | 0.972 | 0.935 | 0.013 -> 0.116 | 0.016 -> 0.041 | 0.009 -> 1.000 | 100.0 % |
| with SpectralDiagnosticFilter | 0.915 | 0.994 | 0.902 | 0.994 | 0.942 | 0.014 -> 0.043 | 0.017 -> 0.021 | 0.041 -> 0.171 | 6.2 % |

Quiescent tokens: unfiltered clean uniform-weight score below 0.05 (4488 of 9216 tokens). `n/a`: the noisy diagnostic is constant, so no rank correlation exists.

### Cache-management cost at r = 0.25 (single sequence, CPU)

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

