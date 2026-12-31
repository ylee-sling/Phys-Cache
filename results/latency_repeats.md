### Repeated latency measurement at r = 0.25 (single sequence, one CPU thread)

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
