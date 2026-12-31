"""Evaluation: forecast accuracy, physical consistency, KV memory, latency and
counterfactual oracle token importance (paper Sections 3.7-3.9, Eqs. 55-70).

All field errors are expressed in channel-normalised units (training-set std
of each channel), so the two species contribute comparably.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import stats

from . import pde_sim
from .cache_policies import CachePolicy, FullCache, RolloutEngine, forecast_wind, run_rollout
from .model import BlockCausalForecaster, Normalizer
from .pde_sim import PDEConfig

Tensor = torch.Tensor


# --------------------------------------------------------------------------- #
# Field metrics
# --------------------------------------------------------------------------- #
def radial_spectrum(x: Tensor) -> Tensor:
    """Radially averaged spectral energy of [..., H, W] fields -> [..., n_bins].

    Bin k collects all Fourier modes with round(|k|) == k (integer wavenumbers,
    k = 0 .. floor(min(H, W) / 2)); energies are summed within a bin.
    """
    H, W = x.shape[-2:]
    power = torch.fft.fft2(x).abs().pow(2) / float(H * W) ** 2
    ky = torch.fft.fftfreq(H, d=1.0 / H, device=x.device)
    kx = torch.fft.fftfreq(W, d=1.0 / W, device=x.device)
    kmag = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2).round().long()
    n_bins = min(H, W) // 2 + 1
    valid = (kmag < n_bins).flatten()
    idx = kmag.flatten()[valid]
    out = torch.zeros(*x.shape[:-2], n_bins, dtype=power.dtype, device=x.device)
    return out.index_add(-1, idx, power.flatten(-2)[..., valid])


def rollout_metrics(preds: Tensor, truth: Tensor, x_last: Tensor, vel_future: Tensor,
                    pde: PDEConfig, norm: Normalizer) -> Dict[str, Tensor]:
    """Per-trajectory metrics of a K-step rollout.

    preds, truth : [B, K, C, H, W] physical units
    x_last       : [B, C, H, W] last observed field (start of the residual chain, Eq. 28 / 67)
    vel_future   : [B, K, 2, h, w] true wind at the forecast times (offline evaluation only)

    Returns tensors of shape [B] (and ``mse_h`` of shape [B, K]):
        mse_h      normalised squared error per horizon step
        mae        mean absolute error
        e_grad     spatial-gradient error                         (Eq. 66)
        e_pde      governing-equation residual of the forecast    (Eq. 67)
        spec_err   relative radial spectral-energy error (k >= 1) - not used by any cache score
        spec_hf    |log10| ratio of forecast / true energy in the upper half of the resolved band
        spec_hf_signed  the same log10 ratio with its sign (> 0: excess small-scale energy, < 0: deficit)
        mass_drift error of the domain mean (reaction mass budget), in channel std
        var_drift  relative error of the spatial variance
    """
    std = norm.std.to(preds)
    zp, zt = norm.encode(preds), norm.encode(truth)
    err = zp - zt
    out: Dict[str, Tensor] = {
        "mse_h": err.pow(2).mean(dim=(2, 3, 4)),
        "mae": err.abs().mean(dim=(1, 2, 3, 4)),
        "e_grad": (pde_sim.grad(zp, pde.dx) - pde_sim.grad(zt, pde.dx)).pow(2).mean(dim=(1, 2, 3, 4, 5)),
    }
    x_prev = torch.cat([x_last.unsqueeze(1), preds[:, :-1]], dim=1)
    res = pde_sim.pde_residual(preds, x_prev, vel_future.to(preds), pde) * pde.dt_frame / std
    out["e_pde"] = res.pow(2).mean(dim=(1, 2, 3, 4))
    sp, st = radial_spectrum(zp), radial_spectrum(zt)                    # [B, K, C, bins]
    out["spec_err"] = ((sp - st).abs()[..., 1:].sum(-1) / st[..., 1:].sum(-1).clamp_min(1e-12)).mean(dim=(1, 2))
    hb = sp.shape[-1] // 2
    hf_p, hf_t = sp[..., hb:].sum(-1), st[..., hb:].sum(-1)
    log_ratio = torch.log10(hf_p.clamp_min(1e-12)) - torch.log10(hf_t.clamp_min(1e-12))
    out["spec_hf"] = log_ratio.abs().mean(dim=(1, 2))
    out["spec_hf_signed"] = log_ratio.mean(dim=(1, 2))
    out["mass_drift"] = (zp.mean(dim=(-1, -2)) - zt.mean(dim=(-1, -2))).abs().mean(dim=(1, 2))
    vp, vt = zp.var(dim=(-1, -2)), zt.var(dim=(-1, -2))
    out["var_drift"] = ((vp - vt).abs() / vt.clamp_min(1e-12)).mean(dim=(1, 2))
    return out


def truth_residual(truth: Tensor, x_last: Tensor, vel_future: Tensor, pde: PDEConfig, norm: Normalizer) -> float:
    """E_pde of the ground truth itself (frame-interval truncation error), for reference."""
    x_prev = torch.cat([x_last.unsqueeze(1), truth[:, :-1]], dim=1)
    res = pde_sim.pde_residual(truth, x_prev, vel_future, pde) * pde.dt_frame / norm.std.to(truth)
    return float(res.pow(2).mean())


def pooled_rmse(mse: Tensor) -> float:
    """RMSE pooled over trajectories (and horizons): sqrt(mean of squared errors)."""
    return float(mse.mean().sqrt())


def relative_degradation(rmse_method: float, rmse_full: float) -> float:
    """Eq. 65: Delta RMSE in percent."""
    return 100.0 * (rmse_method - rmse_full) / rmse_full


def memory_reduction(bytes_method: float, bytes_full: float) -> float:
    """Eq. 68: eta_mem in percent."""
    return 100.0 * (1.0 - bytes_method / bytes_full)


def paired_bootstrap(a: Tensor, b: Tensor, n_boot: int = 2000, seed: int = 0,
                     stat: str = "rmse") -> Dict[str, float]:
    """Paired bootstrap over trajectories for a - b.

    a, b : per-trajectory values [n] (``stat="mean"``) or per-trajectory MSE
           [n] / [n, K] (``stat="rmse"``; the pooled RMSE is recomputed per resample).
    Returns the point estimate, a 95 % percentile interval, and the fraction of
    resamples in which a < b.
    """
    a, b = a.double(), b.double()
    n = a.shape[0]
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, n, (n_boot, n), generator=gen)

    def f(x: Tensor) -> Tensor:                        # x: [n_boot, n, ...]
        m = x.flatten(1).mean(dim=1)
        return m.sqrt() if stat == "rmse" else m

    diff = f(a[idx]) - f(b[idx])
    point = float(f(a.unsqueeze(0)) - f(b.unsqueeze(0)))
    lo, hi = torch.quantile(diff, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    return {"diff": point, "lo": lo, "hi": hi, "frac_a_lt_b": float((diff < 0).double().mean())}


# --------------------------------------------------------------------------- #
# Policy evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_policy(model: BlockCausalForecaster, norm: Normalizer, policy: CachePolicy,
                    data: Dict[str, Tensor], pde: PDEConfig, L: int, K: int,
                    budget: Optional[int], w: int = 2, noise_sigma: float = 0.0,
                    noise_seed: int = 0) -> Dict[str, object]:
    """Roll out one cache policy on a data split and compute all metrics."""
    fields, vel = data["fields"], data["vel"]
    res = run_rollout(model, norm, policy, fields[:, :L], vel[:, :L], K, budget, w,
                      wind_period=pde.period_frames, noise_sigma=noise_sigma, noise_seed=noise_seed)
    met = rollout_metrics(res.preds, fields[:, L:L + K], fields[:, L - 1], vel[:, L:L + K], pde, norm)
    return {
        "per_traj": met,
        "rmse": pooled_rmse(met["mse_h"]),
        "rmse_h": met["mse_h"].mean(dim=0).sqrt().tolist(),
        **{k: float(v.mean()) for k, v in met.items() if k != "mse_h"},
        "kv_bytes_peak": int(max(res.kv_bytes)),
        "kv_bytes_mean": float(np.mean(res.kv_bytes)),
        "tokens_final": int(res.occupancy[-1]),
        "tokens_max_transient": int(max(res.candidates)),
    }


@torch.no_grad()
def measure_latencies(model: BlockCausalForecaster, norm: Normalizer,
                      policies: Dict[str, Tuple[CachePolicy, Optional[int]]], data: Dict[str, Tensor],
                      pde: PDEConfig, L: int, K: int, w: int = 2, repeats: int = 15,
                      warmup: int = 2) -> Dict[str, Dict[str, float]]:
    """Wall-clock latency of several (policy, budget) pairs for a single forecasting sequence.

    Batch size 1, one CPU thread.  The policies are timed round-robin - every
    repeat runs each policy once - so slow drifts of the machine speed affect
    all of them alike, and medians over the repeats are reported (milliseconds).
    The timed region covers everything a policy needs: physical diagnostics,
    attention-score aggregation, utility estimation, ranking and cache
    reorganisation (Section 3.9).
    """
    x, v = data["fields"][:1, :L], data["vel"][:1, :L]
    rec = {name: {"ctx": [], "roll": [], "per": [], "total": []} for name in policies}
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for r in range(warmup + repeats):
            for name, (policy, budget) in policies.items():
                res = run_rollout(model, norm, policy, x, v, K, budget, w, wind_period=pde.period_frames)
                if r >= warmup:
                    rec[name]["ctx"].append(sum(res.latency_ctx))
                    rec[name]["roll"].extend(res.latency_roll)
                    rec[name]["per"].append(float(np.mean(res.latency_roll)))
                    rec[name]["total"].append(sum(res.latency_ctx) + sum(res.latency_roll))
    finally:
        torch.set_num_threads(threads)
    return {name: {
        "context_ms": 1e3 * float(np.median(d["ctx"])),
        "step_ms": 1e3 * float(np.median(d["roll"])),
        "step_ms_std": 1e3 * float(np.std(d["per"])),
        "rollout_ms": 1e3 * float(np.median(d["total"])),
        "throughput_fields_per_s": K / float(np.median(d["total"])),          # Eq. 70
    } for name, d in rec.items()}


def measure_latency(model: BlockCausalForecaster, norm: Normalizer, policy: CachePolicy,
                    data: Dict[str, Tensor], pde: PDEConfig, L: int, K: int, budget: Optional[int],
                    w: int = 2, repeats: int = 15, warmup: int = 2) -> Dict[str, float]:
    """Latency of a single policy; see `measure_latencies`."""
    return measure_latencies(model, norm, {"policy": (policy, budget)}, data, pde, L, K, w, repeats, warmup)["policy"]


# --------------------------------------------------------------------------- #
# Counterfactual oracle token importance (Section 3.7)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def decision_state(model: BlockCausalForecaster, norm: Normalizer, score_policy: CachePolicy,
                   x_ctx: Tensor, vel_ctx: Tensor) -> Tuple[RolloutEngine, Tensor]:
    """Process the observed context with the *full* cache and return the engine at
    decision time t = L together with the first forecast X_hat_{L+1}.

    ``engine.meta`` then holds p_i and a_i(L) for every historical token, i.e. the
    scores a policy would rank at that step (Eq. 57)."""
    score_policy.reset()
    engine = RolloutEngine(model, norm, score_policy, budget=None)
    pred = None
    for t in range(1, x_ctx.shape[1] + 1):
        pred = engine.feed(x_ctx[:, t - 1], vel_ctx[:, t - 1])
    return engine, pred


@torch.no_grad()
def counterfactual_losses(model: BlockCausalForecaster, norm: Normalizer, ref: RolloutEngine,
                          first_pred: Tensor, truth: Tensor, removal_sets: Sequence[Sequence[int]],
                          vel_ctx: Tensor, wind_period: Optional[int], chunk: int = 128) -> Tensor:
    """L_{t,h}(C_t \\ S) for every removal set S (Eqs. 55-56 / 64).

    ref         : batch-1 engine at decision time t = L holding the reference cache C_t
    first_pred  : X_hat_{L+1}, identical for every counterfactual (it was produced before removal)
    truth       : [K, C, H, W] future ground truth - used for *offline* analysis only
    removal_sets: token-id lists (id = (s - 1) * N + p); an empty list is the reference itself
    Returns the normalised squared error per horizon step, [n_sets, K].  The removed
    keys / values are masked consistently in every layer and head; the subsequent
    cache update rule (retain everything else) is identical for all rollouts.
    """
    K = truth.shape[0]
    L = ref.t
    dtype = model.pos_space.dtype
    zt = norm.encode(truth.to(dtype))
    m_max = max(1, max(len(s) for s in removal_sets))
    out = []
    for c0 in range(0, len(removal_sets), chunk):
        sets = removal_sets[c0:c0 + chunk]
        m = len(sets)
        eng = RolloutEngine(model, norm, FullCache(), budget=None, w=ref.w)
        eng.t, eng.cache, eng.x_prev, eng.vel_prev = ref.t, ref.cache, ref.x_prev, ref.vel_prev
        eng.meta = {k: ref.meta[k] for k in ("time", "patch", "attn", "attn_cum")}
        eng.expand(m)
        removed = torch.full((m, m_max), -1, dtype=torch.long)
        for j, s in enumerate(sets):
            if len(s):
                removed[j, : len(s)] = torch.as_tensor(list(s), dtype=torch.long)
        eng.removed = removed
        pred = first_pred.to(dtype).expand(m, *first_pred.shape[1:])
        errs = [(norm.encode(pred) - zt[0]).pow(2).mean(dim=(1, 2, 3))]
        for j in range(1, K):
            pred = eng.feed(pred, forecast_wind(vel_ctx, L + j, wind_period).expand(m, -1, -1, -1), True)
            errs.append((norm.encode(pred) - zt[j]).pow(2).mean(dim=(1, 2, 3)))
        out.append(torch.stack(errs, dim=1))
    return torch.cat(out, dim=0)


def oracle_from_losses(losses: Tensor, ref_losses: Tensor, horizons: Sequence[int]) -> Dict[int, Tensor]:
    """I^oracle(t, h) = L_{t,h}(C_t \\ S) - L_{t,h}(C_t) with L_{t,h} the mean over k = 1..h."""
    return {h: (losses[:, :h].mean(dim=1) - ref_losses[:h].mean()) for h in horizons}


def rank_agreement(score: np.ndarray, oracle: np.ndarray, top_frac: float = 0.1) -> Dict[str, float]:
    """Spearman / Kendall rank correlation and top-k retrieval P@k (Eqs. 58-60)."""
    score, oracle = np.asarray(score, dtype=np.float64), np.asarray(oracle, dtype=np.float64)
    n = len(score)
    if n < 3 or np.ptp(score) == 0 or np.ptp(oracle) == 0:
        return {"spearman": float("nan"), "kendall": float("nan"), "p_at_k": float("nan"), "k": 0}
    k = max(1, int(round(top_frac * n)))
    top_s = set(np.argsort(-score, kind="stable")[:k].tolist())
    top_o = set(np.argsort(-oracle, kind="stable")[:k].tolist())
    return {
        "spearman": float(stats.spearmanr(score, oracle).statistic),
        "kendall": float(stats.kendalltau(score, oracle).statistic),
        "p_at_k": len(top_s & top_o) / k,
        "k": k,
    }


def stratified_token_sample(time: Tensor, p: Tensor, a: Tensor, eligible: Tensor, tau_p: float,
                            tau_a: float, n_per_cell: Optional[int], gen: torch.Generator) -> List[int]:
    """Stratified sample of historical token positions (Section 3.7.1).

    Strata are (temporal block) x (p >= tau_p) x (a >= tau_a); up to
    ``n_per_cell`` tokens are drawn without replacement from each stratum
    (all eligible tokens if ``n_per_cell`` is None).  Inputs are 1-D [n].
    """
    idx_all = torch.nonzero(eligible).flatten()
    if n_per_cell is None:
        return idx_all.tolist()
    chosen: List[int] = []
    for s in torch.unique(time[idx_all]).tolist():
        for hp in (False, True):
            for ha in (False, True):
                cell = idx_all[(time[idx_all] == s) & ((p[idx_all] >= tau_p) == hp) & ((a[idx_all] >= tau_a) == ha)]
                if len(cell) > n_per_cell:
                    cell = cell[torch.randperm(len(cell), generator=gen)[:n_per_cell]]
                chosen.extend(cell.tolist())
    return sorted(chosen)


def group_labels(tau_p: float, tau_a: float, p: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Eq. 61: 'HH', 'HL', 'LH', 'LL' = (physics high / low, attention high / low)."""
    hp, ha = p >= tau_p, a >= tau_a
    return np.where(hp & ha, "HH", np.where(hp & ~ha, "HL", np.where(~hp & ha, "LH", "LL")))


def double_model(model: BlockCausalForecaster) -> BlockCausalForecaster:
    """Float64 copy of the frozen backbone: single-token effects are far below float32 resolution."""
    return copy.deepcopy(model).double().eval()
