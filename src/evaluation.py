"""Evaluation: forecast accuracy, physical consistency, KV memory, latency and
counterfactual oracle token importance (paper Sections 3.7-3.9, Eqs. 55-70).

All field errors are expressed in channel-normalised units (training-set std
of each channel), so the channels contribute comparably.  Two families of
field metrics are provided:

* ``rollout_metrics``         doubly periodic Cartesian box (simulated benchmark)
* ``latlon_rollout_metrics``  global latitude-longitude fields, every spatial
                              average weighted by the cell area (ERA5)

Devices.  Rollouts run on the device of the backbone; the field metrics are
computed there as well and only the per-trajectory results (a few numbers per
forecast) are moved to the host.  Latency is measured with
``runtime.RolloutProfiler`` - ``torch.cuda.Event`` stamps on CUDA,
``time.perf_counter`` on the CPU - and accelerator memory with
``runtime.MemoryTracker``.  Float64 is used only by the offline counterfactual
oracle analysis (``double_model``).
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import stats

from . import pde_sim
from .cache_policies import CachePolicy, FullCache, RolloutEngine, forecast_wind, run_rollout
from .diagnostics import AtmosphericPhysics, LatLonGrid
from .model import BlockCausalForecaster, Normalizer
from .pde_sim import PDEConfig
from .runtime import MemoryTracker, RolloutProfiler, host_peak_rss_mb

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
    std = norm.stats(preds)[1]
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
    res = pde_sim.pde_residual(truth, x_prev, vel_future.to(truth), pde) * pde.dt_frame / norm.stats(truth)[1]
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
                     stat: str = "rmse", block: int = 1) -> Dict[str, float]:
    """Paired bootstrap over trajectories for a - b.

    a, b : per-trajectory values [n] (``stat="mean"``) or per-trajectory MSE
           [n] / [n, K] (``stat="rmse"``; the pooled RMSE is recomputed per resample).
    block: 1 resamples trajectories independently.  ``block > 1`` is a circular
           moving-block bootstrap that resamples runs of ``block`` consecutive
           trajectories - for forecasts initialised a few days apart, whose
           errors are serially correlated (the trajectories must be in
           chronological order).
    Returns the point estimate, a 95 % percentile interval, and the fraction of
    resamples in which a < b.
    """
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    n = a.shape[0]
    gen = torch.Generator().manual_seed(seed)
    if block <= 1:
        idx = torch.randint(0, n, (n_boot, n), generator=gen)
    else:
        n_blocks = math.ceil(n / block)
        starts = torch.randint(0, n, (n_boot, n_blocks), generator=gen)
        idx = ((starts.unsqueeze(-1) + torch.arange(block)) % n).reshape(n_boot, -1)[:, :n]

    def f(x: Tensor) -> Tensor:                        # x: [n_boot, n, ...]
        m = x.flatten(1).mean(dim=1)
        return m.sqrt() if stat == "rmse" else m

    diff = f(a[idx]) - f(b[idx])
    point = float(f(a.unsqueeze(0)) - f(b.unsqueeze(0)))
    lo, hi = torch.quantile(diff, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    return {"diff": point, "lo": lo, "hi": hi, "frac_a_lt_b": float((diff < 0).double().mean())}


# --------------------------------------------------------------------------- #
# Latitude-longitude field metrics (global atmospheric fields)
# --------------------------------------------------------------------------- #
def zonal_spectrum(x: Tensor, grid: LatLonGrid) -> Tensor:
    """Area-weighted zonal power spectrum of [..., H, W] fields -> [..., W // 2 + 1].

    Entry m is the energy of zonal wavenumber m (m waves around a latitude
    circle), averaged over latitude with the cell-area weights.  The spectrum is
    one-sided, so its sum equals the area-weighted mean of x^2 (Parseval).
    """
    W = x.shape[-1]
    power = torch.fft.rfft(x, dim=-1).abs().pow(2) / float(W) ** 2          # [..., H, W // 2 + 1]
    fold = torch.full((power.shape[-1],), 2.0, dtype=power.dtype, device=power.device)
    fold[0] = 1.0
    if W % 2 == 0:
        fold[-1] = 1.0
    return (power * fold * grid.weights(power)).mean(dim=-2)


def latlon_rollout_metrics(preds: Tensor, truth: Tensor, x_last: Tensor, physics: AtmosphericPhysics,
                           norm: Normalizer, clim: Optional[Tensor] = None) -> Dict[str, Tensor]:
    """Per-forecast metrics of a K-step rollout on a latitude-longitude grid.

    preds, truth : [B, K, C, H, W] physical units
    x_last       : [B, C, H, W] last observed field (start of the residual chain)
    clim         : optional climatological fields [B, K, C, H, W] for the anomaly correlation

    Every spatial mean is weighted by the cell area (proportional to cos(lat),
    exact band areas, mean weight one), so the many small cells near the poles
    of an equiangular grid do not dominate.  Returned tensors have shape [B]
    unless noted:
        mse_h        [B, K]     normalised squared error per lead time (mean over channels)
        mse_ch       [B, K, C]  squared error per channel in physical units (K^2, m^2 s^-2)
        mae                     mean absolute error (normalised units)
        mae_ch       [B, C]     mean absolute error per channel in physical units
        e_grad                  error of the spherical gradient, per grid spacing        (Eq. 66)
        e_pde                   Eq. 13 residual of the forecast chain, R dt / sigma_T    (Eq. 67)
        e_pde_match             squared difference between that residual and the residual of
                                the true chain (the unknown forcing Q is common to both)
        spec_err                relative zonal spectral-energy error (m >= 1)
        spec_hf / spec_hf_signed  log10 ratio of forecast / true energy in the upper half of
                                the zonal wavenumbers (absolute value / signed)
        mass_drift              error of the global mean, in channel std
        var_drift               relative error of the global spatial variance
        acc_h        [B, K]     anomaly correlation coefficient (only with ``clim``)
    For atmospheric fields ``e_pde`` is a diagnostic of unexplained temperature
    change, not a conservation error: the true atmosphere does not satisfy the
    unforced Eq. 13 either (see ``latlon_truth_residual``).
    """
    grid = physics.grid
    w = grid.weights(preds)                                               # [H, 1]
    std = norm.stats(preds)[1].flatten()                                  # [C]
    zp, zt = norm.encode(preds), norm.encode(truth)
    err = zp - zt
    se = (err.pow(2) * w).mean(dim=(-2, -1))                              # [B, K, C]
    ae = (err.abs() * w).mean(dim=(-2, -1))
    out: Dict[str, Tensor] = {
        "mse_h": se.mean(dim=-1),
        "mse_ch": se * std.pow(2),
        "mae": ae.mean(dim=(1, 2)),
        "mae_ch": ae.mean(dim=1) * std,
        "e_grad": (w * (grid.grad(zp) - grid.grad(zt)).pow(2)).mean(dim=(1, 2, 3, 4, 5)),
    }
    if physics.cfg.use_residual:
        std_t = std[physics.cfg.temp_channel]
        res_p = physics.residual(preds, torch.cat([x_last.unsqueeze(1), preds[:, :-1]], dim=1)) / std_t
        res_t = physics.residual(truth, torch.cat([x_last.unsqueeze(1), truth[:, :-1]], dim=1)) / std_t
        out["e_pde"] = (w * res_p.pow(2)).mean(dim=(1, 2, 3))
        out["e_pde_match"] = (w * (res_p - res_t).pow(2)).mean(dim=(1, 2, 3))
    sp, st = zonal_spectrum(zp, grid), zonal_spectrum(zt, grid)           # [B, K, C, bins]
    out["spec_err"] = ((sp - st).abs()[..., 1:].sum(-1) / st[..., 1:].sum(-1).clamp_min(1e-12)).mean(dim=(1, 2))
    hb = sp.shape[-1] // 2
    log_ratio = (torch.log10(sp[..., hb:].sum(-1).clamp_min(1e-12))
                 - torch.log10(st[..., hb:].sum(-1).clamp_min(1e-12)))
    out["spec_hf"] = log_ratio.abs().mean(dim=(1, 2))
    out["spec_hf_signed"] = log_ratio.mean(dim=(1, 2))
    mp, mt = grid.area_mean(zp), grid.area_mean(zt)                       # [B, K, C]
    out["mass_drift"] = (mp - mt).abs().mean(dim=(1, 2))
    vp = grid.area_mean((zp - mp[..., None, None]).pow(2))
    vt = grid.area_mean((zt - mt[..., None, None]).pow(2))
    out["var_drift"] = ((vp - vt).abs() / vt.clamp_min(1e-12)).mean(dim=(1, 2))
    if clim is not None:
        zc = norm.encode(clim.to(preds))
        ap, at = zp - zc, zt - zc
        num = (w * ap * at).mean(dim=(-2, -1))
        den = ((w * ap.pow(2)).mean(dim=(-2, -1)) * (w * at.pow(2)).mean(dim=(-2, -1))).sqrt().clamp_min(1e-12)
        out["acc_h"] = (num / den).mean(dim=-1)
    return out


def latlon_truth_residual(truth: Tensor, x_last: Tensor, physics: AtmosphericPhysics, norm: Normalizer) -> float:
    """Area-weighted mean square of the Eq. 13 residual of the ground truth (R dt / sigma_T), for reference."""
    std_t = norm.stats(truth)[1].flatten()[physics.cfg.temp_channel]
    res = physics.residual(truth, torch.cat([x_last.unsqueeze(1), truth[:, :-1]], dim=1)) / std_t
    return float((physics.grid.weights(res) * res.pow(2)).mean())


def lead_rmse(mse_ch: Tensor, horizons: Sequence[int]) -> Dict[int, List[float]]:
    """Area-weighted RMSE per channel (physical units) at the given lead times (1-indexed steps)."""
    mean = mse_ch.mean(dim=0)                                             # [K, C]
    return {int(h): mean[h - 1].sqrt().tolist() for h in horizons if 1 <= h <= mean.shape[0]}


# --------------------------------------------------------------------------- #
# Policy evaluation
# --------------------------------------------------------------------------- #
def _host(metrics: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """Per-trajectory results to the host: the only transfer of an evaluation."""
    return {k: v.detach().cpu() for k, v in metrics.items()}


def _summarise(met: Dict[str, Tensor], res) -> Dict[str, object]:
    return {
        "per_traj": met,
        "rmse": pooled_rmse(met["mse_h"]),
        "rmse_h": met["mse_h"].mean(dim=0).sqrt().tolist(),
        **{k: float(v.mean()) for k, v in met.items() if k not in ("mse_h", "mse_ch", "mae_ch", "acc_h")},
        "kv_bytes_peak": int(max(res.kv_bytes)),
        "kv_bytes_mean": float(np.mean(res.kv_bytes)),
        "tokens_final": int(res.occupancy[-1]),
        "tokens_max_transient": int(max(res.candidates)),
    }


@torch.no_grad()
def evaluate_policy(model: BlockCausalForecaster, norm: Normalizer, policy: CachePolicy,
                    data: Dict[str, Tensor], pde: PDEConfig, L: int, K: int,
                    budget: Optional[int], w: int = 2, noise_sigma: float = 0.0,
                    noise_seed: int = 0) -> Dict[str, object]:
    """Roll out one cache policy on a split of the simulated benchmark and compute all metrics.

    ``data`` may live on the host or already on the device of the backbone
    (``data.split_to_device``); the per-trajectory results are returned on the host.
    """
    device = model.device
    fields = data["fields"].to(device, non_blocking=True)
    vel = data["vel"].to(device, non_blocking=True)
    res = run_rollout(model, norm, policy, fields[:, :L], vel[:, :L], K, budget, w,
                      wind_period=pde.period_frames, noise_sigma=noise_sigma, noise_seed=noise_seed)
    met = _host(rollout_metrics(res.preds, fields[:, L:L + K], fields[:, L - 1], vel[:, L:L + K], pde, norm))
    return _summarise(met, res)


@torch.no_grad()
def evaluate_policy_latlon(model: BlockCausalForecaster, norm: Normalizer, policy: CachePolicy,
                           loader: Iterable[Dict[str, Tensor]], physics: AtmosphericPhysics, K: int,
                           budget: Optional[int], w: int = 2, horizons: Sequence[int] = (),
                           noise_sigma: float = 0.0, noise_seed: int = 0,
                           max_batches: Optional[int] = None) -> Dict[str, object]:
    """Roll out one cache policy on forecast windows of a latitude-longitude dataset.

    ``loader`` yields batches ``{"ctx": [B, L, C, H, W], "target": [B, >= K, C, H, W]}``
    (optionally ``"clim"`` with the climatology of the target dates) in physical
    units, e.g. a ``DataLoader`` over ``era5_data.WindowDataset``.  Each batch is
    moved to the device of the backbone with a non-blocking copy, rolled out and
    scored there; only the per-forecast metrics come back to the host.  The wind
    is part of the state, so no external velocity is passed to the policies.
    """
    device = model.device
    parts: Dict[str, List[Tensor]] = {}
    res = None
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        ctx = batch["ctx"].to(device, non_blocking=True)
        target = batch["target"][:, :K].to(device, non_blocking=True)
        clim = batch["clim"][:, :K].to(device, non_blocking=True) if batch.get("clim") is not None else None
        res = run_rollout(model, norm, policy, ctx, None, K, budget, w, wind_period=None,
                          noise_sigma=noise_sigma, noise_seed=noise_seed + i)
        for k, v in _host(latlon_rollout_metrics(res.preds, target, ctx[:, -1], physics, norm, clim)).items():
            parts.setdefault(k, []).append(v)
    if res is None:
        raise ValueError("the loader produced no batch")
    met = {k: torch.cat(v, dim=0) for k, v in parts.items()}
    out = _summarise(met, res)
    out["n_forecasts"] = int(met["mse_h"].shape[0])
    out["rmse_lead"] = lead_rmse(met["mse_ch"], horizons)
    out["mae_ch"] = met["mae_ch"].mean(dim=0).tolist()
    if "acc_h" in met:
        acc = met["acc_h"].mean(dim=0)
        out["acc_lead"] = {int(h): float(acc[h - 1]) for h in horizons if 1 <= h <= acc.shape[0]}
    return out


@torch.no_grad()
def evaluate_reference_latlon(loader: Iterable[Dict[str, Tensor]], physics: AtmosphericPhysics, norm: Normalizer,
                              K: int, kind: str = "persistence", horizons: Sequence[int] = (),
                              device: Optional[torch.device] = None,
                              max_batches: Optional[int] = None) -> Dict[str, object]:
    """Model-free reference forecasts on the same windows: ``persistence`` (the last
    observed field is held) or ``climatology`` (needs ``"clim"`` in the batches)."""
    if kind not in ("persistence", "climatology"):
        raise ValueError("kind must be 'persistence' or 'climatology'")
    device = torch.device("cpu") if device is None else device
    parts: Dict[str, List[Tensor]] = {}
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        last = batch["ctx"][:, -1].to(device, non_blocking=True)
        target = batch["target"][:, :K].to(device, non_blocking=True)
        clim = batch["clim"][:, :K].to(device, non_blocking=True) if batch.get("clim") is not None else None
        if kind == "climatology":
            if clim is None:
                raise ValueError("the climatology reference needs 'clim' in every batch")
            preds = clim
        else:
            preds = last.unsqueeze(1).expand_as(target)
        for k, v in _host(latlon_rollout_metrics(preds, target, last, physics, norm, clim)).items():
            parts.setdefault(k, []).append(v)
    if not parts:
        raise ValueError("the loader produced no batch")
    met = {k: torch.cat(v, dim=0) for k, v in parts.items()}
    out: Dict[str, object] = {"rmse": pooled_rmse(met["mse_h"]), "rmse_h": met["mse_h"].mean(dim=0).sqrt().tolist(),
                              "rmse_lead": lead_rmse(met["mse_ch"], horizons), "n_forecasts": int(met["mse_h"].shape[0]),
                              **{k: float(v.mean()) for k, v in met.items()
                                 if k not in ("mse_h", "mse_ch", "mae_ch", "acc_h")}}
    if "acc_h" in met:
        acc = met["acc_h"].mean(dim=0)
        out["acc_lead"] = {int(h): float(acc[h - 1]) for h in horizons if 1 <= h <= acc.shape[0]}
    return out


# --------------------------------------------------------------------------- #
# Latency, throughput and accelerator memory (Sections 3.8 - 3.9)
# --------------------------------------------------------------------------- #
def _stats(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan"), "min": float("nan"),
                "max": float("nan"), "n": 0}
    return {"mean": float(arr.mean()), "median": float(np.median(arr)), "std": float(arr.std()),
            "min": float(arr.min()), "max": float(arr.max()), "n": int(arr.size)}


@torch.no_grad()
def measure_latencies(model: BlockCausalForecaster, norm: Normalizer,
                      policies: Dict[str, Tuple[CachePolicy, Optional[int]]], data: Dict[str, Tensor],
                      pde: PDEConfig, L: int, K: int, w: int = 2, repeats: int = 15,
                      warmup: int = 2) -> Dict[str, Dict[str, float]]:
    """Latency of several (policy, budget) pairs for a single forecasting sequence.

    Batch size 1 (and one thread on the CPU).  The policies are timed
    round-robin - every repeat runs each policy once - so slow drifts of the
    machine speed affect all of them alike, and medians over the repeats are
    reported (milliseconds).  The timed region covers everything a policy
    needs: physical diagnostics, attention-score aggregation, utility
    estimation, ranking and cache reorganisation (Section 3.9).  Time stamps
    come from ``RolloutProfiler``: CUDA events on a GPU (resolved after one
    synchronisation per rollout), the host clock on the CPU.
    """
    device = model.device
    x = data["fields"][:1, :L].to(device)
    v = data["vel"][:1, :L].to(device)
    rec = {name: {"ctx": [], "roll": [], "per": [], "total": []} for name in policies}
    threads = torch.get_num_threads()
    if device.type == "cpu":
        torch.set_num_threads(1)
    try:
        for r in range(warmup + repeats):
            for name, (policy, budget) in policies.items():
                prof = RolloutProfiler(device)
                run_rollout(model, norm, policy, x, v, K, budget, w, wind_period=pde.period_frames, profiler=prof)
                summ = prof.summary()
                if r >= warmup:
                    rec[name]["ctx"].append(summ["context_ms"])
                    rec[name]["roll"].extend(summ["rollout_step_ms"])
                    rec[name]["per"].append(float(np.mean(summ["rollout_step_ms"])))
                    rec[name]["total"].append(summ["total_ms"])
    finally:
        torch.set_num_threads(threads)
    return {name: {
        "context_ms": float(np.median(d["ctx"])),
        "step_ms": float(np.median(d["roll"])),
        "step_ms_std": float(np.std(d["per"])),
        "rollout_ms": float(np.median(d["total"])),
        "throughput_fields_per_s": 1e3 * K / float(np.median(d["total"])),         # Eq. 70
    } for name, d in rec.items()}


def measure_latency(model: BlockCausalForecaster, norm: Normalizer, policy: CachePolicy,
                    data: Dict[str, Tensor], pde: PDEConfig, L: int, K: int, budget: Optional[int],
                    w: int = 2, repeats: int = 15, warmup: int = 2) -> Dict[str, float]:
    """Latency of a single policy; see `measure_latencies`."""
    return measure_latencies(model, norm, {"policy": (policy, budget)}, data, pde, L, K, w, repeats, warmup)["policy"]


def model_bytes(model: torch.nn.Module) -> int:
    """Bytes of the parameters and buffers of the backbone as stored on its device."""
    tensors = list(model.parameters()) + list(model.buffers())
    return int(sum(t.numel() * t.element_size() for t in tensors))


@torch.no_grad()
def profile_policy(model: BlockCausalForecaster, norm: Normalizer, policy: CachePolicy, x_ctx: Tensor,
                   vel_ctx: Optional[Tensor], K: int, budget: Optional[int] = None, w: int = 2,
                   wind_period: Optional[int] = None, warmup: int = 2, repeats: int = 5,
                   track_memory: bool = True, event_factory: Optional[Callable[[], Any]] = None,
                   memory_backend: Any = None) -> Dict[str, Any]:
    """Memory and latency profile of one cache policy on one batch of contexts.

    x_ctx : [B, L, C, H, W] observed fields; they are moved to the device of the
            backbone once, before anything is measured, so the host-to-device
            copy of the inputs is not part of any reported time.

    Latency (``warmup`` unrecorded rollouts, then ``repeats`` recorded ones; CUDA
    events on a GPU, host clock on the CPU):
        prefill_ms   processing of the L observed blocks (the last one yields forecast 1)
        step_ms      one autoregressive step; mean / median over all K - 1 steps of all repeats
        ar_ms        the K - 1 autoregressive steps together
        e2e_ms       prefill + autoregressive steps (tau of Eq. 69)
        wall_e2e_ms  the same interval on the host clock, bracketed by synchronisations (cross-check)
        phases_ms_per_step   exclusive time per phase and step: model, diagnostics, attention,
                     topk, gather, filters, other - separately for context and rollout steps
    Throughput (Eq. 70) for the whole batch: predicted fields and spatial tokens per second,
    end to end and for the autoregressive phase alone.

    Memory.  ``kv_bytes_*`` are the exact bytes of the retained key / value
    tensors (persistent KV storage, Eq. 68), ``kv_allocated_bytes`` the size of
    the preallocated buffers, ``meta_bytes`` the per-token cache metadata and
    ``model_bytes`` the weights.  The ``*_peak_*_mb`` values are the accelerator
    peaks reported by ``torch.cuda.max_memory_allocated`` / ``max_memory_reserved``
    and additionally contain activations and attention matrices: one
    uninterrupted run gives the overall peak, a second run resets the counters
    after the context has been set up and isolates the peak of the rollout.
    They are ``None`` on the CPU.
    """
    device = model.device
    x_ctx = x_ctx.to(device)
    vel_ctx = None if vel_ctx is None else vel_ctx.to(device)
    B, L = x_ctx.shape[:2]
    N = model.N

    def rollout(profiler=None, memory=None):
        return run_rollout(model, norm, policy, x_ctx, vel_ctx, K, budget, w, wind_period=wind_period,
                           profiler=profiler, memory=memory)

    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    for _ in range(max(0, warmup)):
        rollout()
    sync()
    runs: List[Dict[str, Any]] = []
    wall: List[float] = []
    res = None
    for _ in range(max(1, repeats)):
        prof = RolloutProfiler(device, event_factory)
        sync()
        tic = time.perf_counter()
        res = rollout(profiler=prof)
        sync()
        wall.append(1e3 * (time.perf_counter() - tic))
        runs.append(prof.summary())

    steps = [ms for r in runs for ms in r["rollout_step_ms"]]
    e2e = _stats([r["total_ms"] for r in runs])
    ar = _stats([r["rollout_ms"] for r in runs])
    phases: Dict[str, Dict[str, float]] = {}
    for kind, n_steps in (("context", L), ("rollout", max(1, K - 1))):
        names = runs[0]["phases_ms"][kind].keys()
        phases[kind] = {name: float(np.mean([r["phases_ms"][kind][name] for r in runs])) / n_steps for name in names}
    overhead = {kind: sum(v for k, v in phases[kind].items() if k not in ("model", "other")) for kind in phases}
    latency = {"prefill_ms": _stats([r["context_ms"] for r in runs]), "step_ms": _stats(steps), "ar_ms": ar,
               "e2e_ms": e2e, "wall_e2e_ms": _stats(wall), "phases_ms_per_step": phases,
               "cache_overhead_ms_per_step": overhead}
    throughput = {"fields_per_s": 1e3 * B * K / e2e["mean"], "tokens_per_s": 1e3 * B * K * N / e2e["mean"]}
    if K > 1 and ar["mean"] > 0:
        throughput.update({"ar_fields_per_s": 1e3 * B * (K - 1) / ar["mean"],
                           "ar_tokens_per_s": 1e3 * B * (K - 1) * N / ar["mean"]})

    engine = res.engine
    memory: Dict[str, Any] = {
        "kv_bytes_peak": int(max(res.kv_bytes)) * B, "kv_bytes_final": int(res.kv_bytes[-1]) * B,
        "kv_bytes_peak_per_sequence": int(max(res.kv_bytes)),
        "kv_allocated_bytes": int(getattr(engine.cache, "allocated_bytes", engine.cache.nbytes)) * B,
        "kv_dtype": str(engine.cache.k.dtype).replace("torch.", ""),
        "meta_bytes": int(engine.meta_bytes()) * B, "model_bytes": model_bytes(model),
        "tokens_final": int(res.occupancy[-1]), "tokens_max_transient": int(max(res.candidates)),
        "host_peak_rss_mb": host_peak_rss_mb(),
    }
    if track_memory:
        del res, engine
        for split in (False, True):
            tracker = MemoryTracker(device, split_phases=split, backend=memory_backend)
            rollout(memory=tracker)
            memory.update(tracker.report())
    return {"policy": policy.name, "budget": budget, "batch": B, "L": L, "K": K, "N": N,
            "needs_attention": bool(policy.needs_attention), "warmup": warmup, "repeats": max(1, repeats),
            "latency": latency, "throughput": throughput, "memory": memory}


def relative_efficiency(profile: Dict[str, Any], reference: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Efficiency of ``profile`` relative to the full-cache ``reference`` (both from ``profile_policy``).

    speedup_e2e / speedup_step : S_latency = tau_full / tau_method (Eq. 69), end to end and per
                                 autoregressive step (medians)
    eta_mem_pct                : persistent KV memory reduction (Eq. 68), from exact tensor bytes
    peak_*_reduction_pct       : reduction of the accelerator peaks (``None`` without a GPU)
    """
    def reduction(key: str) -> Optional[float]:
        a, b = profile["memory"].get(key), reference["memory"].get(key)
        return None if a is None or b is None or b == 0 else 100.0 * (1.0 - a / b)

    lat, ref = profile["latency"], reference["latency"]
    step = (ref["step_ms"]["median"] / lat["step_ms"]["median"]
            if lat["step_ms"]["n"] and ref["step_ms"]["n"] and lat["step_ms"]["median"] > 0 else None)
    return {"speedup_e2e": ref["e2e_ms"]["mean"] / lat["e2e_ms"]["mean"], "speedup_step": step,
            "speedup_prefill": ref["prefill_ms"]["mean"] / lat["prefill_ms"]["mean"],
            "eta_mem_pct": memory_reduction(profile["memory"]["kv_bytes_peak"], reference["memory"]["kv_bytes_peak"]),
            "kv_allocated_reduction_pct": reduction("kv_allocated_bytes"),
            "peak_allocated_reduction_pct": reduction("overall_peak_allocated_mb"),
            "peak_reserved_reduction_pct": reduction("overall_peak_reserved_mb"),
            "rollout_peak_allocated_reduction_pct": reduction("rollout_peak_allocated_mb")}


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
    device = model.device
    x_ctx = x_ctx.to(device)
    vel_ctx = None if vel_ctx is None else vel_ctx.to(device)
    score_policy.reset()
    engine = RolloutEngine(model, norm, score_policy, budget=None)
    pred = None
    for t in range(1, x_ctx.shape[1] + 1):
        pred = engine.feed(x_ctx[:, t - 1], None if vel_ctx is None else vel_ctx[:, t - 1])
    return engine, pred


@torch.no_grad()
def counterfactual_losses(model: BlockCausalForecaster, norm: Normalizer, ref: RolloutEngine,
                          first_pred: Tensor, truth: Tensor, removal_sets: Sequence[Sequence[int]],
                          vel_ctx: Optional[Tensor], wind_period: Optional[int], chunk: int = 128) -> Tensor:
    """L_{t,h}(C_t \\ S) for every removal set S (Eqs. 55-56 / 64).

    ref         : batch-1 engine at decision time t = L holding the reference cache C_t
    first_pred  : X_hat_{L+1}, identical for every counterfactual (it was produced before removal)
    truth       : [K, C, H, W] future ground truth - used for *offline* analysis only
    removal_sets: token-id lists (id = (s - 1) * N + p); an empty list is the reference itself
    Returns the normalised squared error per horizon step, [n_sets, K], on the host.
    The removed keys / values are masked consistently in every layer and head; the
    subsequent cache update rule (retain everything else) is identical for all
    rollouts.  Everything is computed on the device and in the dtype of ``model``
    (float64 for the copy made by ``double_model``).
    """
    K = truth.shape[0]
    L = ref.t
    device, dtype = model.device, model.pos_space.dtype
    zt = norm.encode(truth.to(device=device, dtype=dtype))
    vel_ctx = None if vel_ctx is None else vel_ctx.to(device)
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
        eng.removed = removed.to(device)                    # one transfer per chunk of counterfactuals
        pred = first_pred.to(device=device, dtype=dtype).expand(m, *first_pred.shape[1:])
        errs = [(norm.encode(pred) - zt[0]).pow(2).mean(dim=(1, 2, 3))]
        for j in range(1, K):
            wind = forecast_wind(vel_ctx, L + j, wind_period)
            pred = eng.feed(pred, None if wind is None else wind.expand(m, -1, -1, -1), True)
            errs.append((norm.encode(pred) - zt[j]).pow(2).mean(dim=(1, 2, 3)))
        out.append(torch.stack(errs, dim=1))
    return torch.cat(out, dim=0).cpu()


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
    """Float64 copy of the frozen backbone: single-token effects are far below float32 resolution.

    Mixed precision is switched off on the copy (it stays on the same device);
    this is the only place where float64 is used.
    """
    m64 = copy.deepcopy(model).double().eval()
    m64.set_amp(None)
    return m64
