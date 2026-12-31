#!/usr/bin/env python
"""GPU memory and inference-latency benchmark of the cache policies (paper Sections 3.8 - 3.9).

For every configuration of a scale sweep - spatial resolution, context length L,
rollout horizon K, batch size and numerical precision - each cache policy is
profiled on the same backbone and the same input fields:

    memory    exact bytes of the retained key / value tensors (persistent KV storage, eta_mem),
              size of the preallocated KV buffers, cache metadata and model weights, and the
              accelerator peaks ``torch.cuda.max_memory_allocated`` / ``max_memory_reserved``:
              overall (context + rollout) and for the autoregressive rollout alone - the
              counters are reset with ``torch.cuda.empty_cache()`` +
              ``torch.cuda.reset_peak_memory_stats()`` after the context has been set up
    latency   ``torch.cuda.Event(enable_timing=True)`` stamps resolved after
              ``torch.cuda.synchronize()`` (``time.perf_counter`` on the CPU), after warm-up
              runs: context prefill, mean / median autoregressive step, end-to-end rollout,
              S_latency = tau_full / tau_method (Eq. 69), fields / s and tokens / s (Eq. 70)
    overhead  per-step time of the cache management: physical diagnostics, attention
              aggregation, Top-K selection, gather / compaction, filters

"Full KV Cache" uses the fused scaled-dot-product attention kernel; "Full KV Cache
(explicit attention)" builds the attention matrix that every attention-based policy
needs, which separates the cost of materialising attention from the cost of the
policies themselves (controlled vs. deployment comparison, Section 3.9).

Latency and memory do not depend on the values of the weights, so the sweep uses a
randomly initialised backbone of the requested size and a synthetic latitude-longitude
series - nothing has to be downloaded or trained.  ``--checkpoint`` profiles a frozen
backbone written by ``run_era5_experiments.py`` instead.  Forecast accuracy is not
measured here.

    # NVIDIA L4: both paper resolutions, bf16 vs. fp32, batch 1 and 8
    python scripts/benchmark_gpu.py --device cuda --resolutions 32x64 121x240 \\
        --context-lengths 90 --horizons 30 --batch-sizes 1 8 --precisions bf16 fp32

    # quick functional check on any machine (CPU fallback)
    python scripts/benchmark_gpu.py --smoke-test
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from run_era5_experiments import STENCIL_LAGS, WEIGHT_SETS, build_symbolic, fmt_opt, log   # noqa: E402
from src import era5_data as E                                             # noqa: E402
from src import evaluation as ev                                           # noqa: E402
from src.cache_policies import (H2O, CachePolicy, FullCache, PhysCache, SlidingWindow,  # noqa: E402
                                budget_from_ratio)
from src.diagnostics import AtmosConfig, AtmosphericDiagnostics, AtmosphericPhysics   # noqa: E402
from src.model import BlockCausalForecaster, ModelConfig, Normalizer, freeze          # noqa: E402
from src.runtime import AMP_MODES, make_runtime                                       # noqa: E402

PHASES = ("model", "diagnostics", "attention", "topk", "gather", "filters", "other")
OOM_ERROR = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke-test", action="store_true", help="one tiny configuration (16x32, L=8, K=4), one timed run")
    ap.add_argument("--device", default="auto", help="auto (CUDA if available, else CPU), cuda, cuda:N or cpu")
    ap.add_argument("--resolutions", nargs="+", default=["32x64"], help="latitudes x longitudes, e.g. 32x64 121x240")
    ap.add_argument("--context-lengths", type=int, nargs="+", default=[90], help="L (frames)")
    ap.add_argument("--horizons", type=int, nargs="+", default=[30], help="K (frames)")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    ap.add_argument("--precisions", nargs="+", default=["bf16", "fp32"], choices=AMP_MODES)
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.25], help="retention ratios r of the compressed caches")
    ap.add_argument("--w", type=int, default=2, help="protected recent temporal blocks")
    ap.add_argument("--patch", type=int, default=None, help="patch size (default 4 up to 64 rows, else 8)")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--halo", type=int, default=2)
    ap.add_argument("--checkpoint", default=None,
                    help="frozen backbone from run_era5_experiments.py (fixes the grid and the model size)")
    ap.add_argument("--no-symbolic", action="store_true", help="skip the Symbolic-PhysCache variant")
    ap.add_argument("--warmup", type=int, default=2, help="unrecorded warm-up rollouts per policy")
    ap.add_argument("--repeats", type=int, default=5, help="timed rollouts per policy")
    ap.add_argument("--no-tf32", action="store_true", help="disable TF32 tensor-core math on CUDA")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (CPU runs only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output directory (default results/, or results/smoke for --smoke-test)")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    args = ap.parse_args(argv)
    if args.smoke_test:
        args.resolutions, args.context_lengths, args.horizons = ["16x32"], [8], [4]
        args.batch_sizes, args.d_model, args.layers = [1], 32, 2
        args.warmup, args.repeats = 1, 1
        args.precisions = ["fp32"] if not torch.cuda.is_available() or args.device == "cpu" else args.precisions[:1]
    if args.out is None:
        args.out = os.path.join(ROOT, "results", "smoke") if args.smoke_test else os.path.join(ROOT, "results")
    return args


def build_case(res: Tuple[int, int], L: int, K: int, batch: int, precision: str, args) -> Dict[str, Any]:
    """Backbone, inputs and calibrated diagnostics of one configuration, on the benchmark device."""
    rt = make_runtime(args.device, precision, tf32=not args.no_tf32)
    series = E.synthetic_series(n_frames=L + batch + 4, H=res[0], W=res[1], seed=args.seed)
    ck = torch.load(args.checkpoint, map_location="cpu") if args.checkpoint else None
    patch = args.patch or (ck["info"]["model_config"]["patch"] if ck else (4 if res[0] <= 64 else 8))
    crop = "none" if series.H % patch == 0 else "drop-south"
    series = series.crop_lat(crop)
    if series.H % patch or series.W % patch:
        raise SystemExit(f"grid {series.H} x {series.W} is not divisible by the patch size {patch}")
    frames = series.tensor(0, series.T)                                       # [T, C, H, W]
    if ck:
        mcfg = ModelConfig(**{k: (tuple(map(tuple, v)) if k == "stencil_lags" else v)
                              for k, v in ck["info"]["model_config"].items()})
        if (mcfg.H, mcfg.W) != (series.H, series.W):
            raise SystemExit(f"the checkpoint expects a {mcfg.H} x {mcfg.W} grid, the benchmark grid is "
                             f"{series.H} x {series.W}")
        if L + K > mcfg.max_T:
            raise SystemExit(f"L + K = {L + K} exceeds max_T = {mcfg.max_T} of the checkpoint")
        norm = Normalizer(torch.tensor(ck["info"]["norm_mean"]), torch.tensor(ck["info"]["norm_std"]))
    else:
        lags = tuple(tuple(STENCIL_LAGS[l % len(STENCIL_LAGS)][h % 4] for h in range(args.heads))
                     for l in range(args.layers))
        mcfg = ModelConfig(C=series.C, H=series.H, W=series.W, patch=patch, d_model=args.d_model,
                           n_heads=args.heads, n_layers=args.layers, max_T=L + K, halo=args.halo, bc="latlon",
                           stencil_lags=lags)
        norm = Normalizer(frames.mean(dim=(0, 2, 3)), frames.std(dim=(0, 2, 3)))
    torch.manual_seed(args.seed)
    model = BlockCausalForecaster(mcfg)
    if ck:
        model.load_state_dict(ck["state_dict"])
    model = freeze(rt.prepare_model(model))
    physics = AtmosphericPhysics(series.grid(), AtmosConfig(dt_seconds=series.dt_seconds))
    diag = AtmosphericDiagnostics(physics, patch, norm.std.flatten()).calibrate(frames, device=rt.device)
    x_ctx = torch.stack([frames[b:b + L] for b in range(batch)]).to(rt.device)   # [B, L, C, H, W]
    stats = {"min": frames.amin(dim=(0, 2, 3)), "max": frames.amax(dim=(0, 2, 3))}
    return {"rt": rt, "series": series, "model": model, "norm": norm, "physics": physics, "diag": diag,
            "frames": frames, "x_ctx": x_ctx, "stats": stats, "patch": patch, "crop": crop, "mcfg": mcfg,
            "weights": "checkpoint" if ck else "random initialisation"}


def policy_table(case: Dict[str, Any], L: int, K: int, args) -> Dict[str, Tuple[CachePolicy, Optional[float]]]:
    """Policies to profile: name -> (policy, retention ratio or None for the full cache)."""
    diag, physics = case["diag"], case["physics"]
    w = WEIGHT_SETS["uniform"]
    out: Dict[str, Tuple[CachePolicy, Optional[float]]] = {
        "Full KV Cache": (FullCache(), None),
        "Full KV Cache (explicit attention)": (FullCache(materialize_attention=True), None),
    }
    variants = None
    if not args.no_symbolic:
        cal = {"best": {"lam": 0.5, "rho": 0.5, "weights": "uniform"}}
        ns = SimpleNamespace(patch=case["patch"], L=L, tune_filters=False)
        frames = case["frames"].numpy()
        variants, _ = build_symbolic(physics, case["norm"], case["stats"], frames, diag,
                                     lambda pre_filter=None: AtmosphericDiagnostics(
                                         physics, case["patch"], case["norm"].std.flatten(),
                                         pre_filter=pre_filter).calibrate(case["frames"], device=case["rt"].device),
                                     cal, WEIGHT_SETS, ns, None, case["series"])
    for r in args.ratios:
        tag = f" r={r:.2f}"
        out["Sliding Window" + tag] = (SlidingWindow(), r)
        out["H2O" + tag] = (H2O(), r)
        out["Attention-Only" + tag] = (PhysCache(diag, 0.0, w, 0.5, name="Attention-Only"), r)
        out["Physics-Only" + tag] = (PhysCache(diag, 1.0, w, 0.5, name="Physics-Only"), r)
        out["PhysCache" + tag] = (PhysCache(diag, 0.5, w, 0.5), r)
        if variants is not None:
            out["Symbolic-PhysCache (all 4)" + tag] = (variants["Symbolic-PhysCache (all 4)"], r)
    return out


def run_case(res: Tuple[int, int], L: int, K: int, batch: int, precision: str, args) -> Dict[str, Any]:
    case = build_case(res, L, K, batch, precision, args)
    rt, model = case["rt"], case["model"]
    N = model.N
    n_full = (L + K - 1) * N
    info: Dict[str, Any] = {
        "resolution": f"{res[0]}x{res[1]}", "grid": [case["series"].H, case["series"].W], "lat_crop": case["crop"],
        "patch": case["patch"], "N": N, "L": L, "K": K, "N_full": n_full, "batch": batch,
        "precision_requested": precision, "precision": rt.amp, "tf32": rt.tf32, "weights": case["weights"],
        "model": {"d_model": case["mcfg"].d_model, "layers": case["mcfg"].n_layers, "heads": case["mcfg"].n_heads,
                  "n_params": sum(p.numel() for p in model.parameters())},
        "policies": {},
    }
    log(f"\n[case] {info['resolution']} -> {info['grid'][0]}x{info['grid'][1]}, patch {info['patch']}, N = {N}, "
        f"L = {L}, K = {K}, N_full = {n_full}, batch {batch}, {rt.amp} on {rt.device}")
    ref = None
    for name, (policy, ratio) in policy_table(case, L, K, args).items():
        budget = None
        if ratio is not None:
            try:
                budget = budget_from_ratio(ratio, n_full, args.w, N)
            except ValueError as err:
                log(f"  {name:40s} skipped: {err}")
                continue
        try:
            prof = ev.profile_policy(model, case["norm"], policy, case["x_ctx"], None, K, budget, args.w,
                                     warmup=args.warmup, repeats=args.repeats)
        except OOM_ERROR as err:                                 # keep sweeping: record the failure
            torch.cuda.empty_cache()
            info["policies"][name] = {"oom": True, "error": str(err).splitlines()[0][:200], "ratio": ratio}
            log(f"  {name:40s} out of memory")
            continue
        prof["ratio"] = ratio
        if name == "Full KV Cache":
            ref = prof
        prof["relative"] = ev.relative_efficiency(prof, ref) if ref is not None else None
        info["policies"][name] = prof
        la, m = prof["latency"], prof["memory"]
        rel = prof["relative"] or {}
        log(f"  {name:40s} prefill {la['prefill_ms']['mean']:8.1f} ms  step {la['step_ms']['mean']:7.2f} / "
            f"{la['step_ms']['median']:7.2f} ms  e2e {la['e2e_ms']['mean']:9.1f} ms  S {fmt_opt(rel.get('speedup_e2e'), '.2f', 'x')}"
            f"  KV {m['kv_bytes_peak'] / 2 ** 20:8.2f} MiB  eta {fmt_opt(rel.get('eta_mem_pct'))} %  "
            f"peak {fmt_opt(m.get('overall_peak_allocated_mb'), '.0f', ' MiB')}")
    del case
    if rt.is_cuda:
        torch.cuda.empty_cache()
    return info


def build_tables(R: Dict) -> str:
    out: List[str] = []
    A = out.append
    rt = R["runtime"]
    where = rt["device"] if rt["device"] == "cpu" else f"{rt.get('gpu', rt['device'])} ({rt.get('vram_gb')} GiB, CC {rt.get('compute_capability')})"
    A(f"## Cache-policy memory and latency benchmark on {where}\n")
    A(f"torch {rt['torch']}; {R['repeats']} timed rollouts per policy after {R['warmup']} warm-up rollouts; "
      f"timing by {'torch.cuda.Event' if rt['device'] != 'cpu' else 'time.perf_counter (CPU run: no accelerator memory counters)'}.\n")
    for cfg in R["configs"]:
        A(f"### {cfg['grid'][0]} x {cfg['grid'][1]} (from {cfg['resolution']}), patch {cfg['patch']}, N = {cfg['N']}, "
          f"L = {cfg['L']}, K = {cfg['K']}, batch {cfg['batch']}, {cfg['precision']}"
          + (", TF32" if cfg["tf32"] else "") + f" - {cfg['model']['n_params']:,} parameters ({cfg['weights']})\n")
        A("| Policy | r | Tokens kept | KV storage (MiB) | eta_mem % | KV buffers (MiB) | Metadata (MiB) | Peak allocated (MiB) | "
          "Peak reserved (MiB) | Rollout-phase peak alloc. / reserved (MiB) | Prefill (ms) | AR step mean / median (ms) | "
          "End-to-end (ms) +/- std | S_latency | Step speed-up | Fields/s | Tokens/s |")
        A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for name, p in cfg["policies"].items():
            if p.get("oom"):
                A(f"| {name} | {fmt_opt(p.get('ratio'), '.2f')} | out of memory |" + " |" * 14)
                continue
            m, la, rel, th = p["memory"], p["latency"], p["relative"] or {}, p["throughput"]
            A(f"| {name.split(' r=')[0]} | {fmt_opt(p.get('ratio'), '.2f')} | {m['tokens_final']} | "
              f"{m['kv_bytes_peak'] / 2 ** 20:.2f} | {fmt_opt(rel.get('eta_mem_pct'))} | {m['kv_allocated_bytes'] / 2 ** 20:.2f} | "
              f"{m['meta_bytes'] / 2 ** 20:.3f} | {fmt_opt(m.get('overall_peak_allocated_mb'))} | "
              f"{fmt_opt(m.get('overall_peak_reserved_mb'))} | {fmt_opt(m.get('rollout_peak_allocated_mb'))} / "
              f"{fmt_opt(m.get('rollout_peak_reserved_mb'))} | {la['prefill_ms']['mean']:.1f} | "
              f"{la['step_ms']['mean']:.2f} / {la['step_ms']['median']:.2f} | {la['e2e_ms']['mean']:.1f} +/- "
              f"{la['e2e_ms']['std']:.1f} | {fmt_opt(rel.get('speedup_e2e'), '.2f', 'x')} | "
              f"{fmt_opt(rel.get('speedup_step'), '.2f', 'x')} | {th['fields_per_s']:.1f} | {th['tokens_per_s']:.0f} |")
        first = next((p for p in cfg["policies"].values() if not p.get("oom")), None)
        if first is not None:
            A(f"\nModel weights: {first['memory']['model_bytes'] / 2 ** 20:.2f} MiB; baseline allocated before the "
              f"rollout (weights + inputs): {fmt_opt(first['memory'].get('baseline_allocated_mb'))} MiB; "
              f"KV dtype {first['memory']['kv_dtype']}.\n")
        A("Autoregressive step breakdown (ms per step; share of the step in parentheses):\n")
        A("| Policy | r | " + " | ".join(("backbone" if ph == "model" else "attention aggregation" if ph == "attention"
                                          else "Top-K selection" if ph == "topk" else "gather / compaction"
                                          if ph == "gather" else ph) for ph in PHASES) + " | cache-management total |")
        A("|---|---|" + "---|" * (len(PHASES) + 1))
        for name, p in cfg["policies"].items():
            if p.get("oom"):
                continue
            ph = p["latency"]["phases_ms_per_step"]["rollout"]
            total = max(1e-12, sum(ph.values()))
            A(f"| {name.split(' r=')[0]} | {fmt_opt(p.get('ratio'), '.2f')} | "
              + " | ".join(f"{ph[k]:.3f} ({100 * ph[k] / total:.0f} %)" for k in PHASES)
              + f" | {p['latency']['cache_overhead_ms_per_step']['rollout']:.3f} |")
        A("")
    A("Notes.  Prefill is the processing of the L observed blocks (the last of them yields the first forecast); the "
      "K - 1 autoregressive steps follow.  KV storage is the exact size of the retained key / value tensors (per batch) and KV buffers the "
      "preallocated capacity (retained tokens plus one entering block).  The accelerator peaks additionally contain "
      "the weights, input fields, activations, attention matrices and cache metadata; the rollout-phase peak is "
      "measured after `torch.cuda.empty_cache()` and `torch.cuda.reset_peak_memory_stats()` once the context has "
      "been set up.  S_latency = tau_full / tau_method on the end-to-end time (Eq. 69); throughput is for the whole "
      "batch (Eq. 70).  Explicit attention is needed by every policy that ranks tokens by attention.")
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> Dict:
    args = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    rt0 = make_runtime(args.device, args.precisions[0], tf32=not args.no_tf32)
    log(f"[runtime] {rt0.describe()}")
    os.makedirs(args.out, exist_ok=True)
    tic = time.time()
    R: Dict[str, Any] = {"runtime": rt0.describe(), "warmup": args.warmup, "repeats": args.repeats,
                         "ratios": args.ratios, "threads": torch.get_num_threads(), "configs": []}
    seen = set()
    for res_txt, L, K, batch, precision in itertools.product(args.resolutions, args.context_lengths, args.horizons,
                                                             args.batch_sizes, args.precisions):
        effective = make_runtime(args.device, precision, tf32=not args.no_tf32).amp
        key = (res_txt, L, K, batch, effective)
        if key in seen:                                   # e.g. bf16 and fp32 both resolve to fp32 on a CPU
            continue
        seen.add(key)
        R["configs"].append(run_case(E.parse_resolution(res_txt), L, K, batch, precision, args))
    R["wall_clock_seconds"] = time.time() - tic
    R = json.loads(json.dumps(R))
    name = "benchmark_gpu" + ("_smoke" if args.smoke_test else "") + args.tag
    with open(os.path.join(args.out, name + ".json"), "w") as fh:
        json.dump(R, fh, indent=1)
    tables = build_tables(R)
    with open(os.path.join(args.out, name + ".md"), "w") as fh:
        fh.write(tables + "\n")
    log("\n" + tables)
    log(f"\ndone in {R['wall_clock_seconds']:.0f}s -> {os.path.join(args.out, name + '.json')}")
    return R


if __name__ == "__main__":
    main()
