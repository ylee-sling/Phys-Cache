#!/usr/bin/env python
"""PhysCache on real-world global weather data: ERA5 / WeatherBench 2 (paper Sections 3.2 - 3.9).

State X_t = [T_2m, U_10m, V_10m] (+ optional pressure-level variables).  Unlike
the simulated benchmark, the wind is observed as part of the state and the
dynamics are active over the whole globe, so no cache policy can profit from a
quiescent background or from information that exists only in moving patches.

Pipeline
    1. data          WeatherBench 2 Zarr (``--download``), local NetCDF / Zarr / NumPy
                     (``--data-path``) or a small synthetic series (``--smoke-test``);
                     daily means (default) or 6-hourly frames
    2. splits        train 1979-2017, validation 2018-2019, test 2020-2023 (chronological);
                     normalisation statistics, climatology and diagnostic percentiles
                     from the training period only
    3. backbones     data-driven and physics-informed objectives, then FROZEN (Eq. 29)
    4. calibration   (lambda, w_m, rho) of the cache policies on validation forecasts
    5. evaluation    on test forecasts for every retention ratio r:
                     Full Cache, Sliding Window, Random Eviction, H2O, StreamingLLM,
                     Attention-Only (matched rho and independently tuned rho), Physics-Only,
                     Shuffled Physics, PhysCache and the four Symbolic Filter extensions
    6. report        results/era5_<tag>.json and results/era5_<tag>_tables.md

Examples
    # end-to-end check on a synthetic latitude-longitude tensor (no download, about a minute on a CPU)
    python scripts/run_era5_experiments.py --smoke-test

    # NVIDIA L4, 32 x 64 daily means, context L = 90 days, rollout K = 30 days
    python scripts/prepare_era5.py --resolution 32x64 --frequency daily
    python scripts/run_era5_experiments.py --resolution 32x64 --device cuda --amp bf16 --num-workers 4

    # 121 x 240 (the south-pole row is dropped -> 120 x 240, patch 8 -> N = 450 tokens per day)
    python scripts/run_era5_experiments.py --resolution 121x240 --patch 8 --batch-size 2 --eval-batch-size 4 \\
        --max-eval-windows 48 --calib-windows 8 --calib-search coordinate --device cuda --amp bf16 --num-workers 4

All lengths (``--L``, ``--K``, ``--horizons``, ``--eval-stride``) are in frames:
days for ``--frequency daily``, 6-hour steps for ``--frequency 6h``.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import era5_data as E                                             # noqa: E402
from src import evaluation as ev                                           # noqa: E402
from src.cache_policies import (H2O, CachePolicy, FullCache, PhysCache, RandomEviction, SlidingWindow,  # noqa: E402
                                StreamingLLM, budget_from_ratio)
from src.data import make_loader                                           # noqa: E402
from src.diagnostics import AtmosConfig, AtmosphericDiagnostics, AtmosphericPhysics   # noqa: E402
from src.model import (BlockCausalForecaster, ModelConfig, Normalizer, TrainConfig, freeze,  # noqa: E402
                       train_backbone)
from src.runtime import Runtime, add_runtime_args, runtime_from_args      # noqa: E402
from src.symbolic_filters import (AtmosphericRegimeGate, SphericalProjectionFilter,  # noqa: E402
                                  SphericalSpectralDiagnosticFilter, SphericalTransportFilter)

# --------------------------------------------------------------------------- #
# Protocol defaults: the paper's ERA5 protocol and a miniature of it for --smoke-test
# --------------------------------------------------------------------------- #
FULL_DEFAULTS: Dict[str, Any] = dict(
    L=90, K=30, horizons=[1, 5, 10, 15, 30], ratios=[0.10, 0.25, 0.50, 0.75, 1.00], main_ratio=0.25,
    d_model=128, layers=4, heads=4, tf_steps=3000, ro_steps=1000, batch_size=8, lr=1e-3,
    train_K=8, grad_frames=8, eval_stride=7, eval_batch_size=16, calib_windows=32, calib_ratios=[0.25, 0.50],
    calib_search="grid", n_boot=2000, profile_repeats=3, log_every=100, num_workers=4)
SMOKE_DEFAULTS: Dict[str, Any] = dict(
    L=12, K=6, horizons=[1, 3, 6], ratios=[0.25, 0.50, 1.00], main_ratio=0.25,
    d_model=32, layers=2, heads=4, tf_steps=60, ro_steps=30, batch_size=4, lr=2e-3,
    train_K=4, grad_frames=4, eval_stride=6, eval_batch_size=8, calib_windows=8, calib_ratios=[0.25, 0.50],
    calib_search="coordinate", n_boot=200, profile_repeats=1, log_every=30, num_workers=0)
BACKBONES = {"data": dict(beta_s=0.0, beta_r=0.0), "physics": dict(beta_s=1.0, beta_r=0.05)}
WEIGHT_SETS: Dict[str, Tuple[float, float, float]] = {       # (w_temp, w_spat, w_pde)
    "uniform": (1 / 3, 1 / 3, 1 / 3),
    "temp": (1.0, 0.0, 0.0),
    "spat": (0.0, 1.0, 0.0),
    "pde": (0.0, 0.0, 1.0),
    "temp+spat": (0.5, 0.5, 0.0),
}
LAMBDAS = (0.25, 0.50, 0.75)
RHOS = (0.0, 0.5, 0.9)
STENCIL_LAGS = ((0, 1, 2, 3), (0, 1, 2, 4), (1, 2, 3, 6), (0, 1, 4, 8))
GATE_GRID = [dict(delta=0.3, lam_span=0.25), dict(delta=0.15, lam_span=0.25), dict(delta=0.3, lam_span=0.15)]
SPECTRAL_GRID = [dict(energy=0.99), dict(energy=0.95)]
TRANSPORT_GRID = [dict(c_diff=1.0, floor=0.25), dict(c_diff=1.0, floor=0.5), dict(c_diff=0.5, floor=0.25)]
PROJECTION_GRID = [dict(energy=0.999), dict(energy=0.99)]
SCALARS = ("mae", "e_grad", "e_pde", "e_pde_match", "spec_err", "spec_hf", "spec_hf_signed", "mass_drift", "var_drift")


def log(msg: str) -> None:
    print(msg, flush=True)


def rkey(r: float) -> str:
    return f"{r:.2f}"


def strip(e: Dict) -> Dict:
    """Drop per-forecast tensors before JSON serialisation."""
    return {k: v for k, v in e.items() if k != "per_traj"}


def param_fingerprint(model: torch.nn.Module) -> float:
    return float(sum(p.detach().double().abs().sum() for p in model.parameters()))


# --------------------------------------------------------------------------- #
# Arguments
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("data")
    g.add_argument("--smoke-test", action="store_true",
                   help="run the whole pipeline on a small synthetic lat-lon series (no download; CI / unit tests)")
    g.add_argument("--data-path", default=None,
                   help="prepared cache directory, .npz / .npy file, NetCDF file(s) / glob, or Zarr store (local or gs://)")
    g.add_argument("--data-root", default=os.path.join(ROOT, "data", "era5"), help="where prepared caches live")
    g.add_argument("--download", action="store_true",
                   help="build the cache from the WeatherBench 2 bucket if it does not exist yet")
    g.add_argument("--source", default=None, help="Zarr store to download from (default: the WeatherBench 2 store "
                                                  "of the requested resolution)")
    g.add_argument("--resolution", default="32x64", help="latitudes x longitudes: 32x64 or 121x240")
    g.add_argument("--frequency", default="daily", choices=list(E.FREQUENCIES), help="daily means or 6-hourly frames")
    g.add_argument("--variables", nargs="+", default=list(E.SURFACE_VARIABLES),
                   help="channels; the first three must be T, U, V; extras such as temperature@850 are optional")
    g.add_argument("--years", type=int, nargs=2, default=[1979, 2023], help="years put into a newly built cache")
    g.add_argument("--train-years", type=int, nargs=2, default=list(E.DEFAULT_SPLITS["train"]))
    g.add_argument("--val-years", type=int, nargs=2, default=list(E.DEFAULT_SPLITS["val"]))
    g.add_argument("--test-years", type=int, nargs=2, default=list(E.DEFAULT_SPLITS["test"]))
    g.add_argument("--lat-crop", default="auto", choices=("auto", "none", "drop-south", "drop-north"),
                   help="auto drops the south-pole row when the row count is not divisible by the patch size (121 -> 120)")
    g.add_argument("--in-memory", action="store_true", help="load the cache into RAM instead of memory-mapping it")

    g = ap.add_argument_group("protocol (lengths in frames)")
    g.add_argument("--L", type=int, default=None, help="observed context length (default 90)")
    g.add_argument("--K", type=int, default=None, help="autoregressive rollout horizon (default 30)")
    g.add_argument("--horizons", type=int, nargs="+", default=None, help="lead times reported (default 1 5 10 15 30)")
    g.add_argument("--ratios", type=float, nargs="+", default=None, help="retention ratios r (default 0.10 0.25 0.50 0.75 1.00)")
    g.add_argument("--main-ratio", type=float, default=None, help="ratio of the detailed tables (default 0.25)")
    g.add_argument("--w", type=int, default=2, help="protected recent temporal blocks")
    g.add_argument("--eval-stride", type=int, default=None, help="frames between forecast initialisations (default 7)")
    g.add_argument("--max-eval-windows", type=int, default=None, help="cap on the number of test forecasts")
    g.add_argument("--eval-batch-size", type=int, default=None)
    g.add_argument("--calib-windows", type=int, default=None, help="validation forecasts used for calibration (default 32)")
    g.add_argument("--calib-ratios", type=float, nargs="+", default=None)
    g.add_argument("--calib-search", choices=("grid", "coordinate"), default=None,
                   help="full grid over (lambda, weights, rho) or a cheaper coordinate search")
    g.add_argument("--tune-filters", action="store_true", help="select the symbolic-filter knobs on validation "
                                                               "(default: fixed a-priori settings)")
    g.add_argument("--noise-sigma", type=float, default=0.0,
                   help="> 0 adds a noisy regime for the symbolic filters (std of input noise in channel std)")
    g.add_argument("--noise-seeds", type=int, default=2)
    g.add_argument("--n-boot", type=int, default=None)
    g.add_argument("--no-profile", action="store_true", help="skip the memory / latency table")
    g.add_argument("--profile-repeats", type=int, default=None)

    g = ap.add_argument_group("model")
    g.add_argument("--patch", type=int, default=None, help="patch size (default 4 up to 64 rows, else 8)")
    g.add_argument("--d-model", type=int, default=None)
    g.add_argument("--layers", type=int, default=None)
    g.add_argument("--heads", type=int, default=None)
    g.add_argument("--halo", type=int, default=2)
    g.add_argument("--max-T", type=int, default=None,
                   help="number of time embeddings of a newly trained backbone (default L + K); a larger value "
                        "leaves room for evaluating longer contexts or horizons later")
    g.add_argument("--no-stencil-init", action="store_true", help="plain random initialisation of the attention heads")

    g = ap.add_argument_group("training")
    g.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=list(BACKBONES),
                   help="training objectives; 'data' is always required")
    g.add_argument("--tf-steps", type=int, default=None, help="teacher-forced steps (default 3000)")
    g.add_argument("--ro-steps", type=int, default=None, help="rollout-objective steps (default 1000)")
    g.add_argument("--batch-size", type=int, default=None)
    g.add_argument("--lr", type=float, default=None)
    g.add_argument("--train-K", type=int, default=None, help="rollout length of the training objective (default 8)")
    g.add_argument("--train-context", type=int, default=None, help="context length during training (default: L)")
    g.add_argument("--grad-frames", type=int, default=None,
                   help="observed frames that carry gradients; the earlier history enters through keys / values "
                        "computed without gradients (default 8; 0 = backpropagate through the whole context)")
    g.add_argument("--prefix-chunk", type=int, default=8)
    g.add_argument("--kappa", type=float, default=1.0e6, help="effective horizontal diffusivity of Eq. 13 [m^2/s]")
    g.add_argument("--no-residual", action="store_true", help="temporal + spatial diagnostics only (no Eq. 13 term)")
    g.add_argument("--pde-loss", choices=("match", "absolute"), default="match")
    g.add_argument("--retrain", action="store_true", help="ignore cached statistics and checkpoints")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--log-every", type=int, default=None)

    g = ap.add_argument_group("output")
    g.add_argument("--stage", choices=("train", "evaluate", "all"), default="all",
                   help="train: data + statistics + frozen checkpoints only; evaluate: needs the checkpoints")
    g.add_argument("--artifacts", default=os.path.join(ROOT, "artifacts"))
    g.add_argument("--out", default=None, help="results directory (default results/, or results/smoke for --smoke-test)")
    g.add_argument("--tag", default="", help="suffix of the artifact directory and of the output files "
                                             "(a separately trained set of backbones)")
    g.add_argument("--out-tag", default="", help="extra suffix of the output files only, e.g. _K5 when the frozen "
                                                 "backbones are re-evaluated with another --K")
    add_runtime_args(ap, num_workers=None)                 # default: 4 workers (0 for --smoke-test)
    args = ap.parse_args(argv)
    for key, value in (SMOKE_DEFAULTS if args.smoke_test else FULL_DEFAULTS).items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if "data" not in args.backbones:
        ap.error("--backbones must include 'data'")
    args.horizons = sorted({h for h in args.horizons if 1 <= h <= args.K} | {args.K})
    args.ratios = sorted(set(args.ratios))
    if args.out is None:
        args.out = os.path.join(ROOT, "results", "smoke") if args.smoke_test else os.path.join(ROOT, "results")
    return args


# --------------------------------------------------------------------------- #
# Data, statistics, physics
# --------------------------------------------------------------------------- #
def prepare_series(args) -> Tuple[E.LatLonSeries, Dict[str, Tuple[int, int]], str]:
    """The series, its chronological splits (frame-index ranges) and a tag for artifact names."""
    if args.smoke_test:
        series = E.synthetic_series(n_frames=420, H=16, W=32, frame_hours=E.FREQUENCIES[args.frequency], seed=args.seed)
        splits = {"train": (0, 252), "val": (252, 336), "test": (336, 420)}
        tag = "smoke"
    else:
        res = E.parse_resolution(args.resolution)
        series = E.resolve_series(args.data_path, res, args.frequency, args.variables, tuple(args.years),
                                  args.data_root, args.download, args.source, in_memory=args.in_memory, log=log)
        splits = series.splits({"train": tuple(args.train_years), "val": tuple(args.val_years),
                                "test": tuple(args.test_years)})
        tag = f"{series.H}x{series.W}_{args.frequency}"
    if args.patch is None:
        args.patch = 4 if series.H <= 64 else 8
    crop = args.lat_crop
    if crop == "auto":
        crop = "none" if series.H % args.patch == 0 else "drop-south"
    series = series.crop_lat(crop)
    if series.H % args.patch or series.W % args.patch:
        raise SystemExit(f"grid {series.H} x {series.W} is not divisible by the patch size {args.patch} "
                         f"(try another --patch or --lat-crop)")
    args.lat_crop_used = crop
    return series, splits, tag + (args.tag or "")


def prepare_statistics(series: E.LatLonSeries, splits, art_dir: str, args) -> Tuple[Dict[str, Any], np.ndarray]:
    """Training-period channel statistics and climatology (cached in the artifact directory)."""
    key = {"train": list(splits["train"]), "shape": [series.T, series.C, series.H, series.W],
           "variables": series.variables, "frame_hours": series.frame_hours, "source": series.source or series.path}
    f_stats, f_clim = os.path.join(art_dir, "stats.pt"), os.path.join(art_dir, "climatology.npy")
    if os.path.exists(f_stats) and os.path.exists(f_clim) and not args.retrain:
        stats = torch.load(f_stats, map_location="cpu")
        if stats.get("key") == key:
            log(f"[stats] loaded {f_stats}")
            return stats, np.load(f_clim, mmap_mode="r")
    tic = time.time()
    stats = E.channel_statistics(series, *splits["train"])
    stats["key"] = key
    clim = E.climatology(series, *splits["train"])
    torch.save(stats, f_stats)
    np.save(f_clim, clim)
    log(f"[stats] training-period statistics and climatology in {time.time() - tic:.1f}s: "
        + ", ".join(f"{v}: mean {m:.2f} std {s:.2f}" for v, m, s in
                    zip(series.variables, stats["mean"].tolist(), stats["std"].tolist())))
    return stats, clim


def make_physics(series: E.LatLonSeries, args) -> AtmosphericPhysics:
    cfg = AtmosConfig(dt_seconds=series.dt_seconds, kappa=args.kappa, temp_channel=0, wind_channels=(1, 2),
                      use_residual=not args.no_residual, pde_loss=args.pde_loss)
    return AtmosphericPhysics(series.grid(), cfg)


def model_config(series: E.LatLonSeries, args) -> ModelConfig:
    lags: Tuple[Tuple[int, ...], ...] = ()
    if not args.no_stencil_init:
        lags = tuple(tuple(STENCIL_LAGS[l % len(STENCIL_LAGS)][h % 4] for h in range(args.heads))
                     for l in range(args.layers))
    return ModelConfig(C=series.C, H=series.H, W=series.W, patch=args.patch, d_model=args.d_model,
                       n_heads=args.heads, n_layers=args.layers, max_T=max(args.max_T or 0, args.L + args.K),
                       halo=args.halo, bc="latlon", stencil_lags=lags)


def prepare_backbone(name: str, series: E.LatLonSeries, splits, norm: Normalizer, physics: AtmosphericPhysics,
                     art_dir: str, args, rt: Runtime) -> Tuple[BlockCausalForecaster, Dict]:
    """Train (or load) one backbone and freeze it: Theta_PhysCache = Theta_Full = Theta*  (Eq. 29)."""
    mcfg = model_config(series, args)
    ctx = args.train_context or args.L
    tcfg = TrainConfig(tf_steps=args.tf_steps, ro_steps=args.ro_steps, batch=args.batch_size, lr=args.lr,
                       L=ctx, K=args.train_K, tf_min_len=min(8, ctx + args.train_K), augment=False, seed=args.seed,
                       random_t0=True, grad_frames=args.grad_frames, prefix_chunk=args.prefix_chunk, **BACKBONES[name])
    path = os.path.join(art_dir, f"backbone_{name}_seed{args.seed}.pt")
    torch.manual_seed(args.seed)
    if os.path.exists(path) and not args.retrain:
        ck = torch.load(path, map_location="cpu")
        info = ck["info"]
        saved = ModelConfig(**info["model_config"])                  # the checkpoint defines the architecture
        if (saved.C, saved.H, saved.W, saved.patch) != (mcfg.C, mcfg.H, mcfg.W, mcfg.patch):
            raise SystemExit(f"{path} was trained for {saved.C} channels on a {saved.H} x {saved.W} grid with patch "
                             f"{saved.patch}, the data are {mcfg.C} channels on {mcfg.H} x {mcfg.W} with patch "
                             f"{mcfg.patch} - use --retrain or another --tag")
        if args.L + args.K > saved.max_T:
            raise SystemExit(f"L + K = {args.L + args.K} exceeds the {saved.max_T} time embeddings of {path} "
                             f"(train with a larger --max-T, or reduce --L / --K)")
        if (saved.d_model, saved.n_layers, saved.n_heads) != (mcfg.d_model, mcfg.n_layers, mcfg.n_heads):
            log(f"[backbone:{name}] note: using the architecture stored in the checkpoint (d_model={saved.d_model}, "
                f"layers={saved.n_layers}, heads={saved.n_heads})")
        model = BlockCausalForecaster(saved)
        model.load_state_dict(ck["state_dict"])
        log(f"[backbone:{name}] loaded {path}")
    elif args.stage == "evaluate":
        raise SystemExit(f"{path} not found - run with --stage train (or all) first")
    else:
        model = BlockCausalForecaster(mcfg)
        n_frames = ctx + args.train_K
        if n_frames > mcfg.max_T:
            raise SystemExit(f"training windows of {n_frames} frames exceed the {mcfg.max_T} time embeddings (see --max-T)")
        loader = make_loader(E.TrainWindows(series, *splits["train"], n_frames), batch_size=tcfg.batch, shuffle=True,
                             drop_last=True, num_workers=rt.num_workers, device=rt.device, seed=args.seed)
        log(f"[backbone:{name}] training {tcfg.tf_steps} teacher-forced + {tcfg.ro_steps} rollout steps on "
            f"{rt.device} [{rt.amp}]: windows of {n_frames} frames, gradients through the last "
            f"{tcfg.grad_frames or n_frames} context frames, beta_s={tcfg.beta_s}, beta_r={tcfg.beta_r}")
        tic = time.time()
        rt.prepare_model(model)
        history = train_backbone(model, norm, physics, loader, tcfg, log=log, log_every=args.log_every, runtime=rt)
        info = {"train_seconds": time.time() - tic, "history": history, "train_config": tcfg.to_dict(),
                "model_config": mcfg.to_dict(), "n_params": sum(p.numel() for p in model.parameters()),
                "variables": series.variables, "grid": series.grid().to_dict(), "atmos": physics.cfg.to_dict(),
                "norm_mean": norm.mean.flatten().tolist(), "norm_std": norm.std.flatten().tolist(),
                "runtime": rt.describe()}
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "info": info}, path)
        log(f"[backbone:{name}] trained in {info['train_seconds']:.0f}s -> {path}")
    return freeze(rt.prepare_model(model)), info


# --------------------------------------------------------------------------- #
# Cache-policy calibration on validation forecasts
# --------------------------------------------------------------------------- #
def weight_sets(physics: AtmosphericPhysics) -> Dict[str, Tuple[float, float, float]]:
    if physics.cfg.use_residual:
        return dict(WEIGHT_SETS)
    return {k: v for k, v in WEIGHT_SETS.items() if v[2] == 0.0}


def calibrate_physcache(score: Callable[[CachePolicy], float], diag, wsets, search: str) -> Dict:
    """(lambda, w_m, rho) minimising the validation objective; the backbone stays frozen.

    grid        every combination (|lambda| x |rho| x |weights| evaluations)
    coordinate  weights at (lambda, rho) = (0.5, 0.5), then lambda, then rho
    The attention-only policy (lambda = 0) receives its own tuned rho.
    """
    table: List[Dict] = []

    def run(lam: float, rho: float, wname: str) -> Dict:
        for row in table:
            if (row["lam"], row["rho"], row["weights"]) == (lam, rho, wname):
                return row
        row = {"lam": lam, "rho": rho, "weights": wname, "val_rmse": score(PhysCache(diag, lam, wsets[wname], rho))}
        table.append(row)
        return row

    if search == "grid":
        for lam, rho, wname in itertools.product(LAMBDAS, RHOS, wsets):
            run(lam, rho, wname)
        best = min(table, key=lambda d: d["val_rmse"])
    else:
        best = min((run(0.5, 0.5, wname) for wname in wsets), key=lambda d: d["val_rmse"])
        best = min((run(lam, 0.5, best["weights"]) for lam in LAMBDAS), key=lambda d: d["val_rmse"])
        best = min((run(best["lam"], rho, best["weights"]) for rho in RHOS), key=lambda d: d["val_rmse"])
    attn = [{"rho": rho, "val_rmse": score(PhysCache(diag, 0.0, rho=rho))} for rho in RHOS]
    return {"best": best, "attn_only": attn, "best_attn_rho": min(attn, key=lambda d: d["val_rmse"])["rho"],
            "grid": table, "search": search}


def policy_suite(diag, cal: Dict, wsets) -> Dict[str, CachePolicy]:
    """Compressed-cache policies of Section 3.4 with validation-calibrated settings."""
    b = cal["best"]
    lam, rho, w = b["lam"], b["rho"], wsets[b["weights"]]
    return {
        "Sliding Window": SlidingWindow(),
        "Random Eviction": RandomEviction(seed=0),
        "H2O": H2O(),
        "StreamingLLM": StreamingLLM(),
        "Attention-Only (matched rho)": PhysCache(diag, 0.0, w, rho, name="Attention-Only (matched rho)"),
        "Attention-Only (tuned rho)": PhysCache(diag, 0.0, w, cal["best_attn_rho"], name="Attention-Only (tuned rho)"),
        "Physics-Only": PhysCache(diag, 1.0, w, rho, name="Physics-Only"),
        "Shuffled Physics": PhysCache(diag, lam, w, rho, shuffle=True, seed=0),
        "PhysCache": PhysCache(diag, lam, w, rho),
    }


# --------------------------------------------------------------------------- #
# Symbolic filter extensions on the sphere
# --------------------------------------------------------------------------- #
class FullCacheProjected(FullCache):
    """Full cache whose predictions are projected before being fed back (reference only)."""
    name = "Full KV Cache + projection"

    def __init__(self, projection):
        super().__init__()
        self.projection = projection

    def project(self, x):
        return self.projection(x)


def build_symbolic(physics, norm, stats, calib_frames, diag, make_diag: Callable, cal: Dict, wsets, args,
                   score: Optional[Callable[[CachePolicy], float]], series: E.LatLonSeries) -> Tuple[Dict, Dict]:
    """The four filters (training-period calibration; knobs fixed a priori or selected on validation).

    The filters are calibrated on up to 256 training fields spread evenly over
    the training period (each with its preceding field for the regime gate).
    """
    b = cal["best"]
    lam, rho, w = b["lam"], b["rho"], wsets[b["weights"]]
    std, mean = norm.std.flatten(), norm.mean.flatten()
    vec = E.vector_channels(series.variables)
    n_train = len(calib_frames)
    idx = np.unique(np.linspace(0, n_train - 2, min(256, n_train - 1)).round().astype(int))
    sample = torch.from_numpy(np.array(calib_frames[idx + 1], dtype=np.float32))
    sample_prev = torch.from_numpy(np.array(calib_frames[idx], dtype=np.float32))
    tau_age = max(2.0, 0.4 * args.L)

    def make_gate(g):
        return AtmosphericRegimeGate(physics, args.patch, std, tau_age=tau_age, **g).calibrate(sample, sample_prev)

    def make_sdiag(g):
        spec = SphericalSpectralDiagnosticFilter(physics.grid, vector_channels=vec, **g).calibrate(sample, mean, std)
        return make_diag(pre_filter=spec), spec

    def make_proj(g):
        return SphericalProjectionFilter(physics.grid, vector_channels=vec, **g).calibrate(
            sample, mean, std, bounds=(stats["min"], stats["max"]))

    def make_transport(g):
        return SphericalTransportFilter(physics, args.patch, **g)

    chosen = {"gate": GATE_GRID[0], "spectral": SPECTRAL_GRID[0], "transport": TRANSPORT_GRID[0],
              "projection": PROJECTION_GRID[0]}
    tables: Dict[str, List[Dict]] = {}
    if args.tune_filters and score is not None:
        builders = {
            "gate": (GATE_GRID, lambda g: PhysCache(diag, lam, w, rho, regime_gate=make_gate(g))),
            "spectral": (SPECTRAL_GRID, lambda g: PhysCache(make_sdiag(g)[0], lam, w, rho)),
            "transport": (TRANSPORT_GRID, lambda g: PhysCache(diag, lam, w, rho, transport=make_transport(g))),
            "projection": (PROJECTION_GRID, lambda g: PhysCache(diag, lam, w, rho, projection=make_proj(g))),
        }
        for name, (grid, build) in builders.items():
            tables[name] = [{"params": g, "val_rmse": score(build(g))} for g in grid]
            chosen[name] = min(tables[name], key=lambda d: d["val_rmse"])["params"]
            log(f"  [select] {name:10s} " + "  ".join(f"{d['params']}: {d['val_rmse']:.4f}" for d in tables[name])
                + f"  -> {chosen[name]}")
    gate = make_gate(chosen["gate"])
    sdiag, spec = make_sdiag(chosen["spectral"])
    transport = make_transport(chosen["transport"])
    proj = make_proj(chosen["projection"])
    variants: Dict[str, CachePolicy] = {
        "Vanilla PhysCache": PhysCache(diag, lam, w, rho),
        "+ AtmosphericRegimeGate": PhysCache(diag, lam, w, rho, regime_gate=gate),
        "+ SphericalSpectralDiagnosticFilter": PhysCache(sdiag, lam, w, rho),
        "+ SphericalTransportFilter": PhysCache(diag, lam, w, rho, transport=transport),
        "+ SphericalProjectionFilter": PhysCache(diag, lam, w, rho, projection=proj),
        "Symbolic-PhysCache (all 4)": PhysCache(sdiag, lam, w, rho, regime_gate=gate, transport=transport,
                                               projection=proj),
        "Full KV Cache + projection": FullCacheProjected(proj),
    }
    settings = {"selected": chosen, "tuned_on_validation": bool(args.tune_filters), "tables": tables,
                "gate": {"pe_ref": gate.pe_ref, "st_ref": gate.da_ref, "tau_age": tau_age, "beta": gate.beta},
                "spectral": {"k_c": spec.k_c, "order": spec.order},
                "transport": {"kappa": physics.cfg.kappa, "dt_seconds": physics.cfg.dt_seconds},
                "projection": {"k_c": proj.k_c, "order": proj.order, "lo": proj.lo.flatten().tolist(),
                               "hi": proj.hi.flatten().tolist()},
                "vector_channels": list(vec), "calibration_sample_frames": int(sample.shape[0])}
    return variants, settings


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def finish(e: Dict, full: Dict, horizons: Sequence[int]) -> Dict:
    """Add the quantities defined relative to the full cache (Eqs. 65 and 68)."""
    e["delta_rmse_pct"] = ev.relative_degradation(e["rmse"], full["rmse"])
    e["delta_rmse_lead_pct"] = {int(h): ev.relative_degradation(e["rmse_h"][h - 1], full["rmse_h"][h - 1])
                                for h in horizons}
    e["eta_mem_pct"] = ev.memory_reduction(e["kv_bytes_peak"], full["kv_bytes_peak"])
    e["eta_mem_mean_pct"] = ev.memory_reduction(e["kv_bytes_mean"], full["kv_bytes_mean"])
    return e


def evaluate_noisy(evaluate: Callable, policy: CachePolicy, budget, sigma: float, seeds: Sequence[int]) -> Dict:
    """Metrics averaged over noise realisations."""
    runs = [evaluate(policy, budget, noise_sigma=sigma, noise_seed=100 * s) for s in seeds]
    out = dict(runs[0])
    mse = torch.stack([r["per_traj"]["mse_h"] for r in runs]).mean(dim=0)
    out["per_traj"] = {"mse_h": mse}
    out["rmse"] = ev.pooled_rmse(mse)
    out["rmse_h"] = mse.mean(dim=0).sqrt().tolist()
    for k in SCALARS:
        if k in runs[0]:
            out[k] = float(np.mean([r[k] for r in runs]))
    return out


@torch.no_grad()
def score_distribution(diag, weights, loader, device, patch: int, grid) -> Dict:
    """Distribution of the physical importance p_i over the tokens of observed validation contexts."""
    batch = next(iter(loader))
    x = batch["ctx"].to(device)
    parts: Dict[str, List[torch.Tensor]] = {}
    for t in range(1, x.shape[1]):
        nd = diag.normalize(diag.raw(x[:, t], x[:, t - 1]))
        for m, v in nd.items():
            parts.setdefault(m, []).append(v)
        parts.setdefault("p", []).append(diag.combine(nd, weights))
    qs = torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95])
    out: Dict[str, Any] = {"n_tokens": int(torch.stack(parts["p"]).numel()), "quantile_levels": qs.tolist()}
    for m, vals in parts.items():
        v = torch.stack(vals).float().flatten().cpu()
        if v.numel() > 2_000_000:
            v = v[torch.randperm(v.numel(), generator=torch.Generator().manual_seed(0))[:2_000_000]]
        out[m] = {"quantiles": torch.quantile(v, qs).tolist(), "mean": float(v.mean()),
                  "frac_below_0.05": float((v < 0.05).float().mean()), "frac_above_0.50": float((v > 0.5).float().mean())}
    p = torch.stack(parts["p"]).float()                                   # [L - 1, B, N]
    gy, gx = grid.H // patch, grid.W // patch
    rows = p.view(-1, gy, gx).mean(dim=(0, 2)).cpu().tolist()
    lat = torch.tensor(grid.lat_deg, dtype=torch.float32).view(gy, patch).mean(dim=1).tolist()
    out["p_by_patch_latitude"] = [[float(a), float(b)] for a, b in zip(lat, rows)]
    return out


# --------------------------------------------------------------------------- #
# Markdown report
# --------------------------------------------------------------------------- #
def fmt_pair(d: Dict, prec: int = 4) -> str:
    return f"{d['diff']:+.{prec}f} [{d['lo']:+.{prec}f}, {d['hi']:+.{prec}f}]"


def fmt_opt(x: Optional[float], spec: str = ".1f", unit: str = "") -> str:
    return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{x:{spec}}{unit}"


def build_tables(R: Dict) -> str:
    out: List[str] = []
    A = out.append
    c, d = R["config"], R["data"]
    ratios = [rkey(r) for r in c["ratios_used"]]
    main = rkey(c["main_ratio"])
    hz = [str(h) for h in c["horizons"]]
    unit = "day" if d["frame_hours"] == 24 else f"{d['frame_hours']} h"
    names = d["variables"]
    synthetic = "synthetic" in str(d.get("source", ""))
    A(f"## PhysCache on {'a SYNTHETIC latitude-longitude series (smoke test - not ERA5)' if synthetic else 'ERA5'}\n")
    A(f"Data: {d['source'] or d['path']}; {d['frames']} frames every {d['frame_hours']} h, {d['first']} .. {d['last']}; "
      f"grid {d['H']} x {d['W']} (latitude crop: {c['lat_crop']}); channels {names}.  ")
    A("Splits (frames): " + ", ".join(f"{k} {v[1] - v[0]}" for k, v in R["splits"].items())
      + f".  Test forecasts: {R['n_test_forecasts']} (initialised every {c['eval_stride']} frames); "
        f"validation forecasts used for calibration: {R['n_val_forecasts']}.  ")
    A(f"Protocol: L = {c['L']}, K = {c['K']} ({unit} frames), w = {c['w']}, N = {c['N']} tokens per frame, "
      f"N_full = {c['N_full']}; device {R['runtime']['device']}"
      + (f" ({R['runtime'].get('gpu')})" if R["runtime"].get("gpu") else "") + f", precision {R['runtime']['amp']}.\n")

    A("### Backbone quality with the full KV cache (test period; latitude-weighted RMSE in physical units)\n")
    A("| Forecast | Params | Train time (s) | " + " | ".join(f"{n} @ {h}" for h in hz for n in names)
      + " | normalised RMSE (all leads) |")
    A("|---|---|---|" + "---|" * (len(hz) * len(names) + 1))
    for name, b in R["backbones"].items():
        f = b["full"]
        A(f"| {name} backbone | {b['n_params']:,} | {b['train_seconds']:.0f} | "
          + " | ".join(f"{f['rmse_lead'][h][i]:.3f}" for h in hz for i in range(len(names))) + f" | {f['rmse']:.4f} |")
    for kind, f in R["references"].items():
        A(f"| {kind} | - | - | " + " | ".join(f"{f['rmse_lead'][h][i]:.3f}" for h in hz for i in range(len(names)))
          + f" | {f['rmse']:.4f} |")
    A("")
    if "acc_lead" in R["backbones"]["data"]["full"]:
        A("Anomaly correlation (mean over channels) of the data-driven backbone: "
          + ", ".join(f"lead {h}: {R['backbones']['data']['full']['acc_lead'][h]:.3f}" for h in hz)
          + "; persistence: " + ", ".join(f"{R['references']['persistence']['acc_lead'][h]:.3f}" for h in hz) + ".\n")

    cal = R["calibration"]["data"]
    A("### Validation calibration (data-driven backbone)\n")
    A(f"Selected lambda = {cal['best']['lam']}, weights = `{cal['best']['weights']}`, rho = {cal['best']['rho']} "
      f"(validation RMSE {cal['best']['val_rmse']:.4f}; {cal['search']} search, {len(cal['grid'])} settings; objective: "
      f"{cal['objective']}).  Attention-only (lambda = 0) by rho: "
      + ", ".join(f"rho={a['rho']}: {a['val_rmse']:.4f}" for a in cal["attn_only"]) + ".\n")

    S = R["main"]
    pol = list(S["policies"].keys())
    A("### Relative RMSE degradation vs. full cache, Delta_RMSE % (Eq. 65), test period\n")
    A("| Policy | " + " | ".join(f"r={r} (B={R['budgets'][r]})" for r in ratios) + " |")
    A("|---|" + "---|" * len(ratios))
    for n in pol:
        A(f"| {n} | " + " | ".join(f"{S['policies'][n][r]['delta_rmse_pct']:+.2f}" for r in ratios) + " |")
    A(f"\nFull KV cache: normalised RMSE {S['full']['rmse']:.4f}, persistent KV storage "
      f"{S['full']['kv_bytes_peak'] / 2 ** 20:.2f} MiB per sequence.\n")

    A(f"### Delta_RMSE % by lead time at r = {main}\n")
    A("| Policy | " + " | ".join(f"lead {h}" for h in hz) + " |")
    A("|---|" + "---|" * len(hz))
    for n in pol:
        A(f"| {n} | " + " | ".join(f"{S['policies'][n][main]['delta_rmse_lead_pct'][h]:+.2f}" for h in hz) + " |")
    A("")

    A(f"### Physical consistency and memory at r = {main}\n")
    has_pde = "e_pde" in S["full"]
    A("| Policy | RMSE | Delta_RMSE % | E_grad | " + ("E_pde | E_pde (vs. truth residual) | " if has_pde else "")
      + "Zonal spectral err. | HF energy log10 ratio | Global-mean drift | Var. drift | eta_mem % (peak) |")
    A("|---|---|---|---|" + ("---|---|" if has_pde else "") + "---|---|---|---|---|")
    rows = [("Full KV Cache (r=1)", S["full"])] + [(n, S["policies"][n][main]) for n in pol]
    for n, e in rows:
        A(f"| {n} | {e['rmse']:.4f} | {e.get('delta_rmse_pct', 0.0):+.2f} | {e['e_grad']:.5f} | "
          + (f"{e['e_pde']:.4f} | {e['e_pde_match']:.4f} | " if has_pde else "")
          + f"{e['spec_err']:.4f} | {e['spec_hf_signed']:+.3f} | {e['mass_drift']:.4f} | {e['var_drift']:.4f} | "
          + f"{e.get('eta_mem_pct', 0.0):.1f} |")
    if has_pde:
        A(f"\nEq. 13 residual of the ground truth itself: {R['truth_e_pde']:.4f} (the forcing Q is not observed, so "
          "E_pde is a diagnostic of unexplained temperature change, not a conservation error).")
    A("")

    A("### Paired block bootstrap, PhysCache minus other policy (normalised RMSE, 95 % CI; negative = PhysCache better)\n")
    A("| Compared with | " + " | ".join(f"r={r}" for r in ratios if r in S["paired"]) + " |")
    A("|---|" + "---|" * len(S["paired"]))
    for n in [p for p in pol if p != "PhysCache"] + ["Full KV Cache"]:
        A(f"| {n} | " + " | ".join(fmt_pair(S["paired"][r][n]) for r in ratios if r in S["paired"]) + " |")
    A(f"\nBlock length {S['bootstrap_block']} forecasts (consecutive forecasts share most of their context and targets).\n")

    Y = R.get("symbolic")
    if Y:
        st = Y["settings"]
        A("### Symbolic Filter extensions\n")
        A(f"Settings ({'selected on validation' if st['tuned_on_validation'] else 'fixed a priori'}): {st['selected']}; "
          f"gate Pe_ref = {st['gate']['pe_ref']:.3g}, St_ref = {st['gate']['st_ref']:.3g}, tau_age = {st['gate']['tau_age']:.1f}; "
          f"spectral cutoff k_c = {st['spectral']['k_c']:.2f}; projection cutoff k_c = {st['projection']['k_c']:.2f}.\n")
        for regime in [k for k in ("clean", "noisy") if k in Y]:
            title = "clean inputs" if regime == "clean" else f"noisy inputs (sigma = {c['noise_sigma']} channel std)"
            A(f"**{title}: Delta_RMSE % vs. the full cache of the same regime**\n")
            rs = [r for r in ratios if r in Y[regime]]
            A("| Variant | " + " | ".join(f"r={r}" for r in rs) + f" | E_grad (r={main}) | Spectral err. (r={main}) |")
            A("|---|" + "---|" * (len(rs) + 2))
            for n in Y[regime][rs[0]].keys():
                e = Y[regime].get(main, Y[regime][rs[0]])[n]
                A(f"| {n} | " + " | ".join(f"{Y[regime][r][n]['delta_rmse_pct']:+.2f}" for r in rs)
                  + f" | {e['e_grad']:.5f} | {e['spec_err']:.4f} |")
            A("")
            A(f"Paired difference to vanilla PhysCache at r = {main} (negative = the filter helps): "
              + "; ".join(f"{n}: {fmt_pair(e['vs_vanilla'])}" for n, e in Y[regime].get(main, Y[regime][rs[0]]).items()
                          if "vs_vanilla" in e) + ".\n")

    if "physics_backbone" in R:
        P = R["physics_backbone"]
        A(f"### Physics-informed backbone at r = {main}\n")
        A(f"Calibration: lambda = {P['calibration']['lam']}, weights = `{P['calibration']['weights']}`, "
          f"rho = {P['calibration']['rho']}; full-cache RMSE {P['full']['rmse']:.4f}.\n")
        A("| Policy | RMSE | Delta_RMSE % | PhysCache - policy [95 % CI] |")
        A("|---|---|---|---|")
        for n, e in P["policies"].items():
            pair = fmt_pair(P["paired"][n]) if n in P["paired"] else "-"
            A(f"| {n} | {e['rmse']:.4f} | {e['delta_rmse_pct']:+.2f} | {pair} |")
        A("")

    D = R["score_distribution"]
    A("### Distribution of the physical importance over observed tokens (validation contexts)\n")
    A("| Quantity | 5 % | 25 % | 50 % | 75 % | 95 % | mean | share < 0.05 | share > 0.5 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for m in [k for k in ("temp", "spat", "pde", "p") if k in D]:
        q = D[m]["quantiles"]
        label = "p_i (calibrated weights)" if m == "p" else f"g_{m} (normalised)"
        A(f"| {label} | " + " | ".join(f"{v:.3f}" for v in q) + f" | {D[m]['mean']:.3f} | "
          f"{100 * D[m]['frac_below_0.05']:.1f} % | {100 * D[m]['frac_above_0.50']:.1f} % |")
    A("\nMean p_i by patch latitude: " + ", ".join(f"{a:+.0f}: {b:.2f}" for a, b in D["p_by_patch_latitude"]) + ".\n")

    if "efficiency" in R:
        F = R["efficiency"]
        gpu = R["runtime"]["device"] != "cpu"
        A(f"### Memory and latency at r = {main} (one test sequence, batch 1, {F['repeats']} timed runs after "
          f"{F['warmup']} warm-up runs)\n")
        A("| Policy | KV bytes (MiB) | eta_mem % | Peak allocated (MiB) | Peak reserved (MiB) | Rollout-phase peak (MiB) "
          "| Prefill (ms) | AR step mean / median (ms) | End-to-end (ms) | S_latency | Fields/s | Tokens/s | Cache overhead per step (ms) |")
        A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for n, p in F["policies"].items():
            m, la, rel = p["memory"], p["latency"], p["relative"]
            A(f"| {n} | {m['kv_bytes_peak'] / 2 ** 20:.2f} | {rel['eta_mem_pct']:.1f} | "
              f"{fmt_opt(m.get('overall_peak_allocated_mb'))} | {fmt_opt(m.get('overall_peak_reserved_mb'))} | "
              f"{fmt_opt(m.get('rollout_peak_allocated_mb'))} | {la['prefill_ms']['mean']:.1f} | "
              f"{la['step_ms']['mean']:.2f} / {la['step_ms']['median']:.2f} | {la['e2e_ms']['mean']:.1f} | "
              f"{rel['speedup_e2e']:.2f}x | {p['throughput']['fields_per_s']:.1f} | {p['throughput']['tokens_per_s']:.0f} | "
              f"{la['cache_overhead_ms_per_step']['rollout']:.2f} |")
        A("\nKV bytes are the exact sizes of the retained key / value tensors; the accelerator peaks also contain the "
          "weights, the input fields, activations, attention matrices and cache metadata"
          + ("." if gpu else " and are not available on a CPU (n/a).") + "\n")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> Dict:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    t_start = time.time()
    rt = runtime_from_args(args)
    log(f"[runtime] {rt.describe()}")
    series, splits, tag = prepare_series(args)
    log(f"[data] {series!r}")
    log("[data] splits (frames): " + ", ".join(f"{k}: {v[1] - v[0]}" for k, v in splits.items()))
    art_dir = os.path.join(args.artifacts, f"era5_{tag}")
    os.makedirs(art_dir, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    L, K, W_PROTECT = args.L, args.K, args.w

    stats, clim = prepare_statistics(series, splits, art_dir, args)
    norm = Normalizer(stats["mean"], stats["std"])
    physics = make_physics(series, args)
    grid = physics.grid
    models: Dict[str, BlockCausalForecaster] = {}
    infos: Dict[str, Dict] = {}
    for name in args.backbones:
        models[name], infos[name] = prepare_backbone(name, series, splits, norm, physics, art_dir, args, rt)
    if args.stage == "train":
        log(f"[done] frozen checkpoints in {art_dir}")
        return {"artifacts": art_dir}
    fingerprints = {n: param_fingerprint(m) for n, m in models.items()}
    model = models["data"]
    N = model.N
    n_full = (L + K - 1) * N

    budgets: Dict[float, int] = {}
    for r in args.ratios:
        try:
            budgets[r] = budget_from_ratio(r, n_full, W_PROTECT, N)
        except ValueError as err:
            log(f"[budget] r = {r} skipped: {err}")
    ratios = sorted(budgets)
    if not ratios:
        raise SystemExit("no retention ratio satisfies B >= w N")
    r_main = min(ratios, key=lambda r: abs(r - args.main_ratio))
    compressed = [r for r in ratios if budgets[r] < n_full]
    # budgets of the calibration objective: independent of the ratios that are evaluated
    calib_budgets: Dict[float, int] = {}
    for r in args.calib_ratios:
        try:
            if budget_from_ratio(r, n_full, W_PROTECT, N) < n_full:
                calib_budgets[r] = budget_from_ratio(r, n_full, W_PROTECT, N)
        except ValueError:
            pass
    if not calib_budgets:
        calib_budgets = {r: budgets[r] for r in compressed[:2]}
    if not calib_budgets:
        raise SystemExit("calibration needs at least one retention ratio below 1 (see --calib-ratios)")
    calib_ratios = sorted(calib_budgets)

    # ---- loaders: forecasts never cross a split boundary -------------------------------------------------
    val_set = E.ForecastWindows(series, *splits["val"], L, K, stride=max(1, args.eval_stride), clim=clim,
                                max_windows=args.calib_windows)
    test_set = E.ForecastWindows(series, *splits["test"], L, K, stride=max(1, args.eval_stride), clim=clim,
                                 max_windows=args.max_eval_windows)
    val_loader = make_loader(val_set, batch_size=args.eval_batch_size, num_workers=rt.num_workers, device=rt.device)
    test_loader = make_loader(test_set, batch_size=args.eval_batch_size, num_workers=rt.num_workers, device=rt.device)
    log(f"[eval] {len(test_set)} test forecasts, {len(val_set)} validation forecasts, N = {N} tokens per frame, "
        f"N_full = {n_full}, budgets {{{', '.join(f'{r}: {b}' for r, b in budgets.items())}}}")

    # ---- diagnostics: percentiles from the training period only -------------------------------------------
    calib_frames = series.frames(*splits["train"])

    def make_diag(pre_filter=None) -> AtmosphericDiagnostics:
        d = AtmosphericDiagnostics(physics, args.patch, norm.std.flatten(), pre_filter=pre_filter)
        return d.calibrate(calib_frames, device=rt.device)

    tic = time.time()
    diag = make_diag()
    log(f"[diagnostics] training-period percentiles in {time.time() - tic:.1f}s: q05 {diag.q05}, q95 {diag.q95}")
    wsets = weight_sets(physics)

    def evaluator(m: BlockCausalForecaster, loader) -> Callable:
        def run(policy: CachePolicy, budget: Optional[int], noise_sigma: float = 0.0, noise_seed: int = 0) -> Dict:
            return ev.evaluate_policy_latlon(m, norm, policy, loader, physics, K, budget, W_PROTECT, args.horizons,
                                             noise_sigma=noise_sigma, noise_seed=noise_seed)
        return run

    def val_objective(m: BlockCausalForecaster) -> Callable[[CachePolicy], float]:
        run = evaluator(m, val_loader)
        return lambda policy: float(np.mean([run(policy, calib_budgets[r])["rmse"] for r in calib_ratios]))

    block = max(1, math.ceil(K / max(1, args.eval_stride)))

    def paired(a: Dict, b: Dict) -> Dict:
        return ev.paired_bootstrap(a["per_traj"]["mse_h"], b["per_traj"]["mse_h"], args.n_boot, 0, "rmse", block=block)

    R: Dict[str, Any] = {
        "config": {"L": L, "K": K, "w": W_PROTECT, "N": N, "N_full": n_full, "horizons": args.horizons,
                   "ratios_requested": args.ratios, "ratios_used": ratios, "main_ratio": r_main,
                   "calib_ratios": calib_ratios, "eval_stride": args.eval_stride, "lat_crop": args.lat_crop_used,
                   "patch": args.patch, "model": infos["data"]["model_config"],
                   "train": {n: infos[n]["train_config"] for n in infos}, "atmos": physics.cfg.to_dict(),
                   "noise_sigma": args.noise_sigma, "seed": args.seed, "smoke_test": bool(args.smoke_test),
                   "grid_search": {"lambda": list(LAMBDAS), "rho": list(RHOS), "weights": wsets},
                   "diag_q05": diag.q05, "diag_q95": diag.q95},
        "data": series.describe(), "grid": grid.to_dict(), "splits": {k: list(v) for k, v in splits.items()},
        "stats": {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in stats.items() if k != "key"},
        "budgets": {rkey(r): b for r, b in budgets.items()}, "runtime": rt.describe(),
        "n_test_forecasts": len(test_set), "n_val_forecasts": len(val_set),
    }

    # ---- [1] model-free references, backbone quality, calibration ------------------------------------------
    log("\n[1/6] reference forecasts, backbone quality (full cache) and validation calibration")
    R["references"] = {kind: ev.evaluate_reference_latlon(test_loader, physics, norm, K, kind, args.horizons, rt.device)
                       for kind in ("persistence", "climatology")}
    first = next(iter(test_loader))
    R["truth_e_pde"] = (ev.latlon_truth_residual(first["target"].to(rt.device), first["ctx"][:, -1].to(rt.device),
                                                 physics, norm) if physics.cfg.use_residual else None)
    R["backbones"], R["calibration"] = {}, {}
    fulls: Dict[str, Dict] = {}
    for name, m in models.items():
        fulls[name] = evaluator(m, test_loader)(FullCache(), None)
        R["backbones"][name] = {"n_params": infos[name]["n_params"], "train_seconds": infos[name]["train_seconds"],
                                "full": strip(fulls[name])}
        tic = time.time()
        cal = calibrate_physcache(val_objective(m), diag, wsets, args.calib_search)
        cal["objective"] = f"mean validation RMSE over r in {calib_ratios}"
        R["calibration"][name] = cal
        b = cal["best"]
        log(f"  {name:8s} full-cache RMSE {fulls[name]['rmse']:.4f} (persistence {R['references']['persistence']['rmse']:.4f}, "
            f"climatology {R['references']['climatology']['rmse']:.4f}) | lambda={b['lam']} weights={b['weights']} "
            f"rho={b['rho']} (val {b['val_rmse']:.4f}); attention-only rho={cal['best_attn_rho']} [{time.time() - tic:.0f}s]")

    # ---- [2] all policies across retention ratios -----------------------------------------------------------
    log("\n[2/6] cache policies on the test period (data-driven backbone)")
    cal, full = R["calibration"]["data"], fulls["data"]
    run_test = evaluator(model, test_loader)
    suite = policy_suite(diag, cal, wsets)
    keep: Dict[str, Dict[float, Dict]] = {n: {} for n in suite}
    S: Dict[str, Any] = {"full": strip(full), "policies": {n: {} for n in suite}, "paired": {}, "bootstrap_block": block}
    for name, pol in suite.items():
        for r in ratios:
            keep[name][r] = finish(run_test(pol, budgets[r]), full, args.horizons)
            S["policies"][name][rkey(r)] = strip(keep[name][r])
        log(f"  {name:30s} " + "  ".join(f"r={r:.2f}:{keep[name][r]['delta_rmse_pct']:+7.2f}%" for r in ratios))
    for r in compressed:
        S["paired"][rkey(r)] = {n: paired(keep["PhysCache"][r], keep[n][r]) for n in suite if n != "PhysCache"}
        S["paired"][rkey(r)]["Full KV Cache"] = paired(keep["PhysCache"][r], full)
    R["main"] = S

    # ---- [3] symbolic filter extensions ----------------------------------------------------------------------
    log("\n[3/6] Symbolic Filter extensions")
    variants, settings = build_symbolic(physics, norm, stats, calib_frames, diag, make_diag, cal, wsets, args,
                                        val_objective(model) if args.tune_filters else None, series)
    Y: Dict[str, Any] = {"settings": settings}
    regimes = [("clean", 0.0)] + ([("noisy", args.noise_sigma)] if args.noise_sigma > 0 else [])
    seeds = list(range(max(1, args.noise_seeds)))
    for regime, sigma in regimes:
        Y[regime] = {}
        if sigma > 0:
            ref = evaluate_noisy(run_test, FullCache(), None, sigma, seeds)
        else:
            ref = full
        for r in ratios:
            table: Dict[str, Dict] = {}
            res: Dict[str, Dict] = {}
            extra = {"Matched Attention-Only": suite["Attention-Only (matched rho)"]} if sigma > 0 else {}
            for name, pol in {**extra, **variants}.items():
                budget = None if isinstance(pol, FullCache) else budgets[r]
                if sigma > 0:
                    e = evaluate_noisy(run_test, pol, budget, sigma, seeds)
                elif name == "Vanilla PhysCache":
                    e = dict(keep["PhysCache"][r])
                else:
                    e = run_test(pol, budget)
                res[name] = finish(e, ref, args.horizons)
            for name, e in res.items():
                row = strip(e)
                if name not in ("Vanilla PhysCache",) and budgets[r] < n_full:
                    row["vs_vanilla"] = paired(e, res["Vanilla PhysCache"])
                table[name] = row
            Y[regime][rkey(r)] = table
            log(f"  [{regime} r={r:.2f}] " + "  ".join(f"{n.replace('Spherical', '').replace('Atmospheric', '')}: "
                                                      f"{e['delta_rmse_pct']:+.2f}%" for n, e in table.items()))
    R["symbolic"] = Y

    # ---- [4] physics-informed backbone -------------------------------------------------------------------------
    if "physics" in models:
        log("\n[4/6] physics-informed backbone")
        m2, cal2, full2 = models["physics"], R["calibration"]["physics"], fulls["physics"]
        run2 = evaluator(m2, test_loader)
        b2 = cal2["best"]
        pols = {
            "Sliding Window": SlidingWindow(), "H2O": H2O(),
            "Attention-Only (matched rho)": PhysCache(diag, 0.0, rho=b2["rho"]),
            "Attention-Only (tuned rho)": PhysCache(diag, 0.0, rho=cal2["best_attn_rho"]),
            "Shuffled Physics": PhysCache(diag, b2["lam"], wsets[b2["weights"]], b2["rho"], shuffle=True),
            "PhysCache (own calibration)": PhysCache(diag, b2["lam"], wsets[b2["weights"]], b2["rho"]),
            "PhysCache (calibration of the data-driven backbone)": PhysCache(
                diag, cal["best"]["lam"], wsets[cal["best"]["weights"]], cal["best"]["rho"]),
        }
        evals = {n: finish(run2(p, budgets[r_main]), full2, args.horizons) for n, p in pols.items()}
        R["physics_backbone"] = {
            "full": strip(full2), "calibration": b2, "best_attn_rho": cal2["best_attn_rho"],
            "policies": {n: strip(e) for n, e in evals.items()},
            "paired": {n: paired(evals["PhysCache (own calibration)"], e) for n, e in evals.items()
                       if n != "PhysCache (own calibration)"}}
        log("  " + " | ".join(f"{n}: {e['delta_rmse_pct']:+.2f}%" for n, e in evals.items()))
    else:
        log("\n[4/6] physics-informed backbone not requested - skipped")

    # ---- [5] where does the physical importance live? ------------------------------------------------------------
    log("\n[5/6] distribution of the physical importance")
    R["score_distribution"] = score_distribution(diag, wsets[cal["best"]["weights"]], val_loader, rt.device,
                                                 args.patch, grid)
    pq = R["score_distribution"]["p"]
    log(f"  p_i quantiles (5/25/50/75/95 %): {[round(v, 3) for v in pq['quantiles']]}; "
        f"share below 0.05: {100 * pq['frac_below_0.05']:.1f} %")

    # ---- [6] memory and latency ------------------------------------------------------------------------------------
    if not args.no_profile:
        log("\n[6/6] memory and latency at the main ratio (one sequence)")
        x1 = first["ctx"][:1]
        prof_pols: Dict[str, Tuple[CachePolicy, Optional[int]]] = {
            "Full KV Cache": (FullCache(), None),
            "Full KV Cache (explicit attention)": (FullCache(materialize_attention=True), None),
            "Sliding Window": (SlidingWindow(), budgets[r_main]),
            "H2O": (H2O(), budgets[r_main]),
            "Attention-Only (matched rho)": (suite["Attention-Only (matched rho)"], budgets[r_main]),
            "PhysCache": (suite["PhysCache"], budgets[r_main]),
            "Symbolic-PhysCache (all 4)": (variants["Symbolic-PhysCache (all 4)"], budgets[r_main]),
        }
        profiles = {n: ev.profile_policy(model, norm, p, x1, None, K, b, W_PROTECT, warmup=1,
                                         repeats=args.profile_repeats) for n, (p, b) in prof_pols.items()}
        for n, p in profiles.items():
            p["relative"] = ev.relative_efficiency(p, profiles["Full KV Cache"])
            log(f"  {n:36s} step {p['latency']['step_ms']['median']:8.2f} ms  e2e {p['latency']['e2e_ms']['mean']:9.1f} ms  "
                f"S = {p['relative']['speedup_e2e']:.2f}x  eta_mem {p['relative']['eta_mem_pct']:.1f} %  "
                f"peak {fmt_opt(p['memory'].get('overall_peak_allocated_mb'), '.0f', ' MiB')}")
        R["efficiency"] = {"policies": profiles, "ratio": r_main, "warmup": 1, "repeats": args.profile_repeats}
    else:
        log("\n[6/6] memory / latency profile skipped (--no-profile)")

    R["frozen_check"] = {n: {"before": fingerprints[n], "after": param_fingerprint(m),
                             "unchanged": fingerprints[n] == param_fingerprint(m),
                             "any_requires_grad": any(p.requires_grad for p in m.parameters())}
                         for n, m in models.items()}
    R["wall_clock_seconds"] = time.time() - t_start
    R = json.loads(json.dumps(R))
    f_json = os.path.join(args.out, f"era5_{tag}{args.out_tag}.json")
    with open(f_json, "w") as fh:
        json.dump(R, fh, indent=1)
    tables = build_tables(R)
    with open(os.path.join(args.out, f"era5_{tag}{args.out_tag}_tables.md"), "w") as fh:
        fh.write(tables + "\n")
    log("\n" + tables)
    log(f"frozen-parameter check: { {n: v['unchanged'] for n, v in R['frozen_check'].items()} }")
    log(f"done in {R['wall_clock_seconds']:.0f}s -> {f_json}")
    return R


if __name__ == "__main__":
    main()
