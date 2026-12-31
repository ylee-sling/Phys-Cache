#!/usr/bin/env python
"""Sandbox test of the PhysCache hypotheses (paper Sections 3.7 and 4).

Pipeline
    1. simulate independent train / val / test trajectories of the 2D ARD system
    2. train two backbones (data-driven, physics-informed) and FREEZE them (Eq. 29)
    3. calibrate diagnostics on the training set and (lambda, w_m, rho) on validation
    4. H4  accuracy / physical consistency / memory / latency across cache budgets
       H1  counterfactual oracle token importance and ranking agreement
       H2  physics-attention disagreement groups
       H3  shuffled-physics control
       H5  backbone generalisation
    5. write results/hypotheses.json and results/hypotheses_tables.md

Usage
    python scripts/run_sandbox_hypotheses.py                 # everything (re-uses cached artifacts)
    python scripts/run_sandbox_hypotheses.py --retrain       # ignore cached data / checkpoints
    python scripts/run_sandbox_hypotheses.py --stage prepare # only simulate + train + freeze
    python scripts/run_sandbox_hypotheses.py --device cuda --amp bf16 --num-workers 4    # NVIDIA GPU

Devices.  ``--device auto`` (default) uses CUDA when it is available and the CPU
otherwise.  The backbone, the validation / test splits, the cache policies and
all metrics then live on that device; training batches come from a DataLoader
(``--num-workers``).  On the CPU every run is float32 and reproduces the
numbers of RESULTS.md; the shipped checkpoints were trained on the CPU.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import evaluation as ev                                           # noqa: E402
from src.cache_policies import (H2O, CachePolicy, FullCache, PhysCache, RandomEviction, SlidingWindow,  # noqa: E402
                                StreamingLLM, budget_from_ratio)
from src.data import split_to_device                                         # noqa: E402
from src.diagnostics import PhysicalDiagnostics                              # noqa: E402
from src.model import (BlockCausalForecaster, ModelConfig, Normalizer, TrainConfig, freeze,  # noqa: E402
                       train_backbone)
from src.pde_sim import PDEConfig, channel_stats, make_splits                # noqa: E402
from src.runtime import Runtime, add_runtime_args, make_runtime, runtime_from_args   # noqa: E402

# --------------------------------------------------------------------------- #
# Experimental protocol (shared with run_symbolic_extensions.py)
# --------------------------------------------------------------------------- #
L, K, W_PROTECT = 10, 15, 2
RATIOS = (0.10, 0.15, 0.25, 0.50, 0.75, 1.00)
R_MAIN = 0.25
WEIGHT_SETS: Dict[str, Tuple[float, float, float]] = {       # (w_temp, w_spat, w_pde)
    "uniform": (1 / 3, 1 / 3, 1 / 3),
    "temp": (1.0, 0.0, 0.0),
    "spat": (0.0, 1.0, 0.0),
    "pde": (0.0, 0.0, 1.0),
    "temp+spat": (0.5, 0.5, 0.0),
    "temp+pde": (0.5, 0.0, 0.5),
    "spat+pde": (0.0, 0.5, 0.5),
}
LAMBDAS = (0.25, 0.50, 0.75)
RHOS = (0.0, 0.5, 0.9)
CALIB_RATIOS = (0.15, 0.25, 0.50)
SET_FRACS = (0.25, 0.50, 0.75)                    # fractions of eligible tokens evicted in the set-level oracle
BACKBONES = {                                   # training objectives of Section 2.8
    "data": dict(beta_s=0.0, beta_r=0.0),       # data-driven
    "physics": dict(beta_s=1.0, beta_r=0.05),   # physics-informed (Eqs. 25-28)
}


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Setup: data, frozen backbones, diagnostics
# --------------------------------------------------------------------------- #
def prepare_data(art_dir: str, seed: int, retrain: bool) -> Tuple[PDEConfig, Dict]:
    pde = PDEConfig(T=L + K)
    path = os.path.join(art_dir, f"data_seed{seed}.pt")
    if os.path.exists(path) and not retrain:
        data = torch.load(path, map_location="cpu")
        log(f"[data] loaded {path}")
    else:
        tic = time.time()
        data = make_splits(pde, n_train=64, n_val=16, n_test=16, seed=seed)
        torch.save(data, path)
        log(f"[data] simulated 64 / 16 / 16 trajectories in {time.time() - tic:.1f}s -> {path}")
    return pde, data


def prepare_backbone(name: str, pde: PDEConfig, data: Dict, art_dir: str, seed: int, retrain: bool,
                     tf_steps: int, ro_steps: int,
                     runtime: Optional[Runtime] = None) -> Tuple[BlockCausalForecaster, Normalizer, Dict]:
    """Train (or load) one backbone and freeze it: Theta_PhysCache = Theta_Full = Theta*.

    The backbone is returned on ``runtime.device`` with the mixed-precision mode
    of ``runtime`` switched on (CPU / float32 when ``runtime`` is omitted).
    Checkpoints are stored as CPU tensors, so they load on any machine.
    """
    runtime = runtime or make_runtime("cpu", "fp32")
    mean, std = channel_stats(data["train"]["fields"])
    norm = Normalizer(mean, std)
    mcfg = ModelConfig(C=2, H=pde.H, W=pde.W)
    tcfg = TrainConfig(tf_steps=tf_steps, ro_steps=ro_steps, L=L, K=K, seed=seed, **BACKBONES[name])
    path = os.path.join(art_dir, f"backbone_{name}_seed{seed}.pt")
    torch.manual_seed(seed)
    model = BlockCausalForecaster(mcfg)
    if os.path.exists(path) and not retrain:
        ck = torch.load(path, map_location="cpu")
        model.load_state_dict(ck["state_dict"])
        info = ck["info"]
        log(f"[backbone:{name}] loaded {path}")
    else:
        log(f"[backbone:{name}] training {tcfg.tf_steps} teacher-forced + {tcfg.ro_steps} rollout steps "
            f"(beta_s={tcfg.beta_s}, beta_r={tcfg.beta_r}) on {runtime.device} [{runtime.amp}]")
        tic = time.time()
        runtime.prepare_model(model)
        history = train_backbone(model, norm, pde, data["train"], tcfg, log=log, log_every=100, runtime=runtime)
        info = {"train_seconds": time.time() - tic, "history": history, "train_config": tcfg.to_dict(),
                "model_config": mcfg.to_dict(), "n_params": sum(p.numel() for p in model.parameters())}
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "info": info}, path)
        log(f"[backbone:{name}] trained in {info['train_seconds']:.0f}s -> {path}")
    return freeze(runtime.prepare_model(model)), norm, info


def make_diag(pde: PDEConfig, data: Dict, norm: Normalizer, patch: int = 4, pre_filter=None) -> PhysicalDiagnostics:
    """Diagnostics with channel scales and percentiles from the *training* split only."""
    diag = PhysicalDiagnostics(pde, patch, norm.std.flatten(), pre_filter=pre_filter)
    return diag.calibrate(data["train"]["fields"], data["train"]["vel"])


def budgets(n_tokens: int) -> Dict[float, int]:
    n_full = (L + K - 1) * n_tokens
    return {r: budget_from_ratio(r, n_full, W_PROTECT, n_tokens) for r in RATIOS}


def param_fingerprint(model: torch.nn.Module) -> float:
    return float(sum(p.detach().double().abs().sum() for p in model.parameters()))


def persistence_rmse(data: Dict, norm: Normalizer) -> List[float]:
    z = norm.encode(data["fields"])
    return (z[:, L - 1:L] - z[:, L:L + K]).pow(2).mean(dim=(0, 2, 3, 4)).sqrt().tolist()


def eval_splits(data: Dict, runtime: Runtime) -> Tuple[Dict, Dict]:
    """Validation and test splits on the device of the run, each loaded once through a DataLoader
    (pinned memory and non-blocking transfers on CUDA); every policy is then evaluated on the same
    device tensors."""
    return (split_to_device(data["val"], runtime.device, runtime.num_workers),
            split_to_device(data["test"], runtime.device, runtime.num_workers))


# --------------------------------------------------------------------------- #
# Validation calibration of the cache-policy hyper-parameters
# --------------------------------------------------------------------------- #
def calibrate_physcache(model, norm, diag, pde, val, bud: Dict[float, int], noise_sigma: float = 0.0,
                        noise_seeds: Sequence[int] = (0,), ratios: Sequence[float] = CALIB_RATIOS) -> Dict:
    """Grid search of (lambda, w_m, rho) on VALIDATION data; the backbone stays frozen.

    Objective: validation RMSE averaged over the compressed budgets `ratios`.
    Also returns the best rho for the attention-only policy (lambda = 0) so that
    the attention baseline receives its own tuned decay.
    """
    def score(policy: CachePolicy) -> float:
        vals = []
        for r in ratios:
            for s in noise_seeds:
                vals.append(ev.evaluate_policy(model, norm, policy, val, pde, L, K, bud[r], W_PROTECT,
                                               noise_sigma=noise_sigma, noise_seed=1000 + s)["rmse"])
        return float(np.mean(vals))

    table = []
    for lam, rho, (wname, w) in itertools.product(LAMBDAS, RHOS, WEIGHT_SETS.items()):
        table.append({"lam": lam, "rho": rho, "weights": wname, "val_rmse": score(PhysCache(diag, lam, w, rho))})
    best = min(table, key=lambda d: d["val_rmse"])
    attn = [{"rho": rho, "val_rmse": score(PhysCache(diag, 0.0, rho=rho))} for rho in RHOS]
    best_attn = min(attn, key=lambda d: d["val_rmse"])
    return {"best": best, "attn_only": attn, "best_attn_rho": best_attn["rho"], "grid": table,
            "objective": f"mean validation RMSE over r in {list(ratios)}"}


def policy_suite(diag: PhysicalDiagnostics, cal: Dict) -> Dict[str, CachePolicy]:
    """All compressed-cache policies of Section 3.4 with validation-calibrated settings."""
    b = cal["best"]
    lam, rho, w = b["lam"], b["rho"], WEIGHT_SETS[b["weights"]]
    suite = {
        "Sliding Window": SlidingWindow(),
        "Random Eviction": RandomEviction(seed=0),
        "H2O": H2O(),
        "StreamingLLM": StreamingLLM(),
        "Attention-Only (matched, lam=0)": PhysCache(diag, 0.0, w, rho, name="Attention-Only (matched)"),
        "Physics-Only (lam=1)": PhysCache(diag, 1.0, w, rho, name="Physics-Only"),
        "Shuffled Physics": PhysCache(diag, lam, w, rho, shuffle=True, seed=0),
        "PhysCache (ours)": PhysCache(diag, lam, w, rho),
    }
    if cal["best_attn_rho"] != rho:
        suite["Attention-Only (best rho)"] = PhysCache(diag, 0.0, w, cal["best_attn_rho"],
                                                       name="Attention-Only (best rho)")
    return suite


def strip(e: Dict) -> Dict:
    """Drop per-trajectory tensors before JSON serialisation."""
    return {k: v for k, v in e.items() if k != "per_traj"}


# --------------------------------------------------------------------------- #
# H4: budgets sweep
# --------------------------------------------------------------------------- #
def run_budget_sweep(model, norm, diag, pde, test, cal, bud, n_boot: int) -> Dict:
    suite = policy_suite(diag, cal)
    full = ev.evaluate_policy(model, norm, FullCache(), test, pde, L, K, None, W_PROTECT)
    out = {"full": strip(full), "policies": {}}
    out["truth_e_pde"] = ev.truth_residual(test["fields"][:, L:L + K], test["fields"][:, L - 1],
                                           test["vel"][:, L:L + K], pde, norm)
    keep: Dict[str, Dict[float, Dict]] = {}
    for name, pol in suite.items():
        keep[name] = {}
        out["policies"][name] = {}
        for r in RATIOS:
            e = ev.evaluate_policy(model, norm, pol, test, pde, L, K, bud[r], W_PROTECT)
            e["delta_rmse_pct"] = ev.relative_degradation(e["rmse"], full["rmse"])
            e["eta_mem_pct"] = ev.memory_reduction(e["kv_bytes_peak"], full["kv_bytes_peak"])
            e["eta_mem_mean_pct"] = ev.memory_reduction(e["kv_bytes_mean"], full["kv_bytes_mean"])
            keep[name][r] = e
            out["policies"][name][str(r)] = strip(e)
        log(f"  [H4] {name:34s} " + "  ".join(f"r={r:.2f}:{keep[name][r]['delta_rmse_pct']:+6.1f}%" for r in RATIOS))

    # latency at the main budget: all policies timed round-robin on one sequence
    lat = ev.measure_latencies(model, norm, {"full": (FullCache(), None),
                                             **{n: (p, bud[R_MAIN]) for n, p in suite.items()}},
                               test, pde, L, K, W_PROTECT)
    out["full"].update(lat["full"])
    for name in suite:
        lat[name]["speedup_vs_full"] = lat["full"]["step_ms"] / lat[name]["step_ms"]       # Eq. 69
        out["policies"][name][str(R_MAIN)].update(lat[name])

    # paired comparisons at the main budget (per-trajectory resampling)
    ours = keep["PhysCache (ours)"][R_MAIN]["per_traj"]
    out["paired_at_main"] = {}
    for name in suite:
        if name == "PhysCache (ours)":
            continue
        other = keep[name][R_MAIN]["per_traj"]
        comp = {"rmse": ev.paired_bootstrap(ours["mse_h"], other["mse_h"], n_boot, 0, "rmse")}
        for m in ("e_grad", "e_pde", "spec_err", "mass_drift"):
            comp[m] = ev.paired_bootstrap(ours[m], other[m], n_boot, 0, "mean")
        out["paired_at_main"][name] = comp
    out["paired_vs_full"] = ev.paired_bootstrap(ours["mse_h"], full["per_traj"]["mse_h"], n_boot, 0, "rmse")
    # PhysCache vs. the attention-only baselines at every budget
    out["paired_by_ratio"] = {}
    for name in suite:
        if not name.startswith("Attention-Only"):
            continue
        out["paired_by_ratio"][name] = {
            str(r): ev.paired_bootstrap(keep["PhysCache (ours)"][r]["per_traj"]["mse_h"], keep[name][r]["per_traj"]["mse_h"],
                                        n_boot, 0, "rmse") for r in RATIOS if r < 1.0}
    return out


def run_ablations(model, norm, diag, pde, test, cal, bud, full_rmse: float) -> Dict:
    """lambda sweep (Eq. 71) and single-diagnostic ablation (Section 3.10) at the main budget."""
    b = cal["best"]
    w, rho = WEIGHT_SETS[b["weights"]], b["rho"]
    out = {"lambda": {}, "diagnostics": {}, "rho": {}}
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        e = ev.evaluate_policy(model, norm, PhysCache(diag, lam, w, rho), test, pde, L, K, bud[R_MAIN], W_PROTECT)
        out["lambda"][str(lam)] = {"rmse": e["rmse"], "delta_rmse_pct": ev.relative_degradation(e["rmse"], full_rmse)}
    for wname, ws in WEIGHT_SETS.items():
        e = ev.evaluate_policy(model, norm, PhysCache(diag, b["lam"], ws, rho), test, pde, L, K, bud[R_MAIN], W_PROTECT)
        out["diagnostics"][wname] = {"rmse": e["rmse"], "delta_rmse_pct": ev.relative_degradation(e["rmse"], full_rmse)}
    for rh in RHOS:
        e = ev.evaluate_policy(model, norm, PhysCache(diag, b["lam"], w, rh), test, pde, L, K, bud[R_MAIN], W_PROTECT)
        out["rho"][str(rh)] = {"rmse": e["rmse"], "delta_rmse_pct": ev.relative_degradation(e["rmse"], full_rmse)}
    return out


# --------------------------------------------------------------------------- #
# H1 / H2 / H3 (ranking part): counterfactual oracle importance
# --------------------------------------------------------------------------- #
def _thresholds(model, norm, diag, cal, val) -> Tuple[float, float]:
    """tau_p, tau_a: medians over eligible historical tokens of the VALIDATION split (Eq. 61)."""
    b = cal["best"]
    pol = PhysCache(diag, b["lam"], WEIGHT_SETS[b["weights"]], b["rho"], always_score=True)
    eng, _ = ev.decision_state(model, norm, pol, val["fields"][:, :L], val["vel"][:, :L])
    elig = eng.meta["time"] <= L - W_PROTECT
    return float(eng.meta["phys"][elig].median()), float(eng.meta["attn"][elig].median())


def run_oracle(model, norm, diag, pde, val, test, cal, n_per_cell: Optional[int], n_boot: int,
               horizons=(5, 15), n_shuffle: int = 20, chunk: int = 64) -> Dict:
    """Counterfactual oracle importance (Section 3.7) on a stratified sample of historical tokens.

    For every test trajectory the context is processed with the full cache (reference C_t at
    t = L); each sampled token, each 2x2 spatial patch group and each whole temporal block is
    then removed in turn and the K-step rollout is repeated in float64.
    """
    b = cal["best"]
    lam, rho, w = b["lam"], b["rho"], WEIGHT_SETS[b["weights"]]
    tau_p, tau_a = _thresholds(model, norm, diag, cal, val)
    m64 = ev.double_model(model)
    N = model.N
    gen = torch.Generator().manual_seed(0)
    rng = np.random.default_rng(0)
    n_traj = test["fields"].shape[0]
    side = int(round(N ** 0.5))
    per_traj: List[Dict] = []
    rows: List[Dict] = []
    tic = time.time()
    for i in range(n_traj):
        x_ctx = test["fields"][i:i + 1, :L].double()
        v_ctx = test["vel"][i:i + 1, :L].double()
        truth = test["fields"][i, L:L + K].double()
        pol = PhysCache(diag, lam, w, rho, always_score=True)
        ref, first = ev.decision_state(m64, norm, pol, x_ctx, v_ctx)
        meta = {k: v[0].cpu() for k, v in ref.meta.items()}       # offline analysis of the scores on the host
        elig = meta["time"] <= L - W_PROTECT                       # outside M_L: tokens a policy may evict
        pos = ev.stratified_token_sample(meta["time"], meta["phys"], meta["attn"], elig, tau_p, tau_a,
                                         n_per_cell, gen)
        ids = ((meta["time"] - 1) * N + meta["patch"]).tolist()
        t_arr, p_arr = meta["time"].numpy(), meta["patch"].numpy()
        # removal sets: reference, single tokens, 2x2 spatial groups, whole temporal blocks
        sets: List[List[int]] = [[]] + [[ids[j]] for j in pos]
        groups, blocks = [], []
        for s in range(1, L - W_PROTECT + 1):
            members = np.nonzero(t_arr == s)[0]
            blocks.append(members.tolist())
            gid = (p_arr[members] // side // 2) * (side // 2) + (p_arr[members] % side) // 2
            for g in np.unique(gid):
                groups.append(members[gid == g].tolist())
        sets += [[ids[j] for j in g] for g in groups] + [[ids[j] for j in blk] for blk in blocks]
        losses = ev.counterfactual_losses(m64, norm, ref, first, truth, sets, v_ctx, pde.period_frames, chunk)
        ref_loss = losses[0]
        n_tok, n_grp = len(pos), len(groups)
        imp_tok = ev.oracle_from_losses(losses[1:1 + n_tok], ref_loss, horizons)
        imp_grp = ev.oracle_from_losses(losses[1 + n_tok:1 + n_tok + n_grp], ref_loss, horizons)
        imp_blk = ev.oracle_from_losses(losses[1 + n_tok + n_grp:], ref_loss, horizons)

        p = meta["phys"].numpy()
        a = meta["attn"].numpy()
        scores = {"attn": a, "phys": p, "joint": lam * p + (1 - lam) * a, "recency": t_arr.astype(float)}
        rec = {"n_tokens": n_tok, "token": {}, "token_abs": {}, "group2x2": {}, "block": {}}
        for h in horizons:
            o_tok = imp_tok[h].numpy()
            rec["token"][h] = {m: ev.rank_agreement(s[pos], o_tok) for m, s in scores.items()}
            shuf = []
            for _ in range(n_shuffle):                              # Eq. 77: permuted physics in the joint score
                perm = rng.permutation(n_tok)
                shuf.append(ev.rank_agreement(lam * p[pos][perm] + (1 - lam) * a[pos], o_tok))
            rec["token"][h]["shuffle"] = {k: float(np.nanmean([d[k] for d in shuf])) for k in ("spearman", "kendall", "p_at_k")}
            rec["token_abs"][h] = {m: ev.rank_agreement(s[pos], np.abs(o_tok)) for m, s in scores.items()}
            rec["group2x2"][h] = {m: ev.rank_agreement(np.array([s[g].mean() for g in groups]), imp_grp[h].numpy(), 0.1)
                                  for m, s in scores.items()}
            rec["block"][h] = {m: ev.rank_agreement(np.array([s[blk].mean() for blk in blocks]), imp_blk[h].numpy(), 0.25)
                               for m, s in scores.items()}
        # ---- set-level oracle with matched removal sizes (Eq. 64): evict a fraction of the eligible tokens.
        # "lif" = the tokens a score ranks lowest (what a cache policy would evict), "mif" = ranked highest.
        el = np.nonzero(elig.numpy())[0]
        tie = rng.random(len(el))
        set_scores = {"attn": a[el], "phys": p[el], "joint": lam * p[el] + (1 - lam) * a[el],
                      "shuffle": lam * p[el][rng.permutation(len(el))] + (1 - lam) * a[el],
                      "recency": t_arr[el] + 1e-3 * tie, "random": tie}
        extra, keys = [], []
        for m, sc in set_scores.items():
            order = np.argsort(sc, kind="stable")
            for frac in SET_FRACS:
                k = int(round(frac * len(el)))
                extra.append([ids[j] for j in el[order[:k]]])
                keys.append(f"{m}|lif|{frac}")
                extra.append([ids[j] for j in el[order[-k:]]])
                keys.append(f"{m}|mif|{frac}")
        # size- and age-matched removal of high-physics / low-attention vs low-physics / low-attention tokens
        lab = ev.group_labels(tau_p, tau_a, p[el], a[el])
        hl_set, ll_set = [], []
        for s_blk in np.unique(t_arr[el]):
            hl = el[(lab == "HL") & (t_arr[el] == s_blk)]
            ll = el[(lab == "LL") & (t_arr[el] == s_blk)]
            k = min(len(hl), len(ll))
            if k:
                hl_set += rng.permutation(hl)[:k].tolist()
                ll_set += rng.permutation(ll)[:k].tolist()
        if hl_set:
            extra += [[ids[j] for j in hl_set], [ids[j] for j in ll_set]]
        ex = ev.oracle_from_losses(ev.counterfactual_losses(m64, norm, ref, first, truth, extra, v_ctx,
                                                            pde.period_frames, chunk), ref_loss, horizons)
        rec["sets"] = {h: {key: float(ex[h][j]) for j, key in enumerate(keys)} for h in horizons}
        rec["hl_ll"] = ({h: (float(ex[h][-2]), float(ex[h][-1])) for h in horizons}, len(hl_set)) if hl_set else None
        rec["group_counts"] = {g: int((lab == g).sum()) for g in ("HH", "HL", "LH", "LL")}
        per_traj.append(rec)
        labels = ev.group_labels(tau_p, tau_a, p[pos], a[pos])
        for j, idx in enumerate(pos):
            rows.append({"traj": i, "time": int(t_arr[idx]), "phys": float(p[idx]), "attn": float(a[idx]),
                         "group": str(labels[j]), **{f"I{h}": float(imp_tok[h][j]) for h in horizons}})
        if i == 0:
            log(f"  [oracle] trajectory 0: {n_tok} tokens + {n_grp} groups + {len(blocks)} blocks "
                f"in {time.time() - tic:.1f}s")
    log(f"  [oracle] {len(rows)} single-token counterfactual rollouts on {n_traj} trajectories "
        f"in {time.time() - tic:.0f}s")

    def agg(level: str, h: int, method: str, key: str) -> np.ndarray:
        return np.array([r[level][h][method][key] for r in per_traj], dtype=float)

    def boot_mean(x: np.ndarray, seed: int = 0) -> Dict[str, float]:
        x = np.asarray(x, dtype=float)
        x = x[~np.isnan(x)]
        if len(x) == 0:
            return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "frac_pos": float("nan"), "n": 0}
        r = np.random.default_rng(seed)
        bs = r.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
        return {"mean": float(x.mean()), "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975)),
                "frac_pos": float((bs > 0).mean()), "n": int(len(x))}

    h1: Dict = {}
    for level, methods in (("token", ("attn", "phys", "joint", "shuffle", "recency")),
                           ("group2x2", ("attn", "phys", "joint", "recency")),
                           ("block", ("attn", "phys", "joint", "recency"))):
        h1[level] = {}
        for h in horizons:
            h1[level][h] = {m: {k: boot_mean(agg(level, h, m, k)) for k in ("spearman", "kendall", "p_at_k")}
                            for m in methods}
            for other in ("attn", "phys") + (("shuffle",) if level == "token" else ()):
                h1[level][h][f"joint_minus_{other}"] = {
                    k: boot_mean(agg(level, h, "joint", k) - agg(level, h, other, k))
                    for k in ("spearman", "kendall", "p_at_k")}

    h1["token_abs"] = {h: {m: {k: boot_mean(agg("token_abs", h, m, k)) for k in ("spearman", "kendall", "p_at_k")}
                           for m in ("attn", "phys", "joint", "recency")} for h in horizons}
    h1["sets"] = {}
    for h in horizons:
        h1["sets"][h] = {key: boot_mean(np.array([r["sets"][h][key] for r in per_traj])) for key in per_traj[0]["sets"][h]}
        for frac in SET_FRACS:
            for other in ("attn", "phys", "shuffle", "random", "recency"):
                for d in ("lif", "mif"):
                    diff = np.array([r["sets"][h][f"joint|{d}|{frac}"] - r["sets"][h][f"{other}|{d}|{frac}"] for r in per_traj])
                    h1["sets"][h][f"joint_minus_{other}|{d}|{frac}"] = boot_mean(diff)

    # H2: mean oracle importance by physics / attention group, plus an age-controlled contrast
    h2: Dict = {"tau_p": tau_p, "tau_a": tau_a, "groups": {}, "HL_minus_LL": {}, "partial": {}, "set_level": {},
                "census_counts": {g: int(sum(r["group_counts"][g] for r in per_traj)) for g in ("HH", "HL", "LH", "LL")}}
    matched = [r["hl_ll"] for r in per_traj if r["hl_ll"] is not None]
    for h in horizons:
        hl = np.array([m[0][h][0] for m in matched])
        ll = np.array([m[0][h][1] for m in matched])
        h2["set_level"][h] = {"HL": boot_mean(hl), "LL": boot_mean(ll), "HL_minus_LL": boot_mean(hl - ll),
                              "mean_set_size": float(np.mean([m[1] for m in matched])), "n_traj": len(matched)}
    arr = {k: np.array([r[k] for r in rows]) for k in ("traj", "time", "phys", "attn", "group")}
    for h in horizons:
        I = np.array([r[f"I{h}"] for r in rows])
        h2["groups"][h] = {}
        for g in ("HH", "HL", "LH", "LL"):
            m = arr["group"] == g
            per = np.array([I[m & (arr["traj"] == i)].mean() if (m & (arr["traj"] == i)).any() else np.nan
                            for i in range(n_traj)])
            per_abs = np.array([np.abs(I[m & (arr["traj"] == i)]).mean() if (m & (arr["traj"] == i)).any() else np.nan
                                for i in range(n_traj)])
            h2["groups"][h][g] = {**boot_mean(per), "abs": boot_mean(per_abs), "n_tokens": int(m.sum()),
                                  "frac_positive": float((I[m] > 0).mean()) if m.any() else float("nan"),
                                  "mean_age": float((L - arr["time"][m]).mean()) if m.any() else float("nan")}
        raw, ctrl = [], []
        for i in range(n_traj):
            ti = arr["traj"] == i
            hl, ll = ti & (arr["group"] == "HL"), ti & (arr["group"] == "LL")
            if hl.any() and ll.any():
                raw.append(I[hl].mean() - I[ll].mean())
            d = []
            for s in np.unique(arr["time"][ti]):                   # same age stratum (temporal block)
                a_hl, a_ll = hl & (arr["time"] == s), ll & (arr["time"] == s)
                if a_hl.any() and a_ll.any():
                    d.append(I[a_hl].mean() - I[a_ll].mean())
            if d:
                ctrl.append(np.mean(d))
        h2["HL_minus_LL"][h] = {"raw": boot_mean(np.array(raw)), "age_controlled": boot_mean(np.array(ctrl))}
        # partial rank association of physics with oracle importance given attention and age
        coefs = []
        for i in range(n_traj):
            ti = arr["traj"] == i
            if ti.sum() < 20:
                continue
            rk = lambda v: (np.argsort(np.argsort(v)) / max(1, len(v) - 1))            # noqa: E731
            X = np.column_stack([rk(arr["phys"][ti]), rk(arr["attn"][ti])]
                                + [(arr["time"][ti] == s).astype(float) for s in np.unique(arr["time"][ti])])
            beta = np.linalg.lstsq(X, rk(I[ti]), rcond=None)[0]
            coefs.append(beta[:2])
        coefs = np.array(coefs)
        h2["partial"][h] = {"phys_rank_coef": boot_mean(coefs[:, 0]), "attn_rank_coef": boot_mean(coefs[:, 1])}
    return {"config": {"n_per_cell": n_per_cell, "horizons": list(horizons), "top_frac": 0.1,
                       "reference_cache": "full cache at t = L", "eligible": f"blocks 1..{L - W_PROTECT}",
                       "n_single_token_rollouts": len(rows)},
            "H1": h1, "H2": h2}


def run_shuffle_control(model, norm, diag, pde, test, cal, bud, n_boot: int, seeds=(0, 1, 2, 3, 4)) -> Dict:
    """H3 (forecast part): PhysCache vs shuffled physics at the main budget, several permutations."""
    b = cal["best"]
    lam, rho, w = b["lam"], b["rho"], WEIGHT_SETS[b["weights"]]
    ours = ev.evaluate_policy(model, norm, PhysCache(diag, lam, w, rho), test, pde, L, K, bud[R_MAIN], W_PROTECT)
    shuf = [ev.evaluate_policy(model, norm, PhysCache(diag, lam, w, rho, shuffle=True, seed=s), test, pde, L, K,
                               bud[R_MAIN], W_PROTECT) for s in seeds]
    mse_shuf = torch.stack([s["per_traj"]["mse_h"] for s in shuf]).mean(dim=0)       # mean squared error over permutations
    return {"rmse_physcache": ours["rmse"], "rmse_shuffle_per_seed": [s["rmse"] for s in shuf],
            "rmse_shuffle_mean": float(np.mean([s["rmse"] for s in shuf])),
            "rmse_shuffle_std": float(np.std([s["rmse"] for s in shuf])),
            "paired": ev.paired_bootstrap(ours["per_traj"]["mse_h"], mse_shuf, n_boot, 0, "rmse")}


# --------------------------------------------------------------------------- #
# H5: backbone generalisation
# --------------------------------------------------------------------------- #
def run_backbone_comparison(models: Dict, norm, diag, pde, val, test, cals: Dict, bud, n_boot: int) -> Dict:
    out = {}
    for name, model in models.items():
        cal = cals[name]
        full = ev.evaluate_policy(model, norm, FullCache(), test, pde, L, K, None, W_PROTECT)
        b = cal["best"]
        pols = {
            "Sliding Window": SlidingWindow(),
            "H2O": H2O(),
            "Attention-Only (matched)": PhysCache(diag, 0.0, rho=b["rho"]),
            "Attention-Only (best rho)": PhysCache(diag, 0.0, rho=cal["best_attn_rho"]),
            "Shuffled Physics": PhysCache(diag, b["lam"], WEIGHT_SETS[b["weights"]], b["rho"], shuffle=True),
            "PhysCache (own calibration)": PhysCache(diag, b["lam"], WEIGHT_SETS[b["weights"]], b["rho"]),
        }
        if name != "data":                                   # transfer of the data-driven calibration (Sec. 3.11)
            bd = cals["data"]["best"]
            pols["PhysCache (calibration transferred from data-driven)"] = PhysCache(
                diag, bd["lam"], WEIGHT_SETS[bd["weights"]], bd["rho"])
        res = {"full": strip(full), "calibration": b, "best_attn_rho": cal["best_attn_rho"], "policies": {}}
        evals = {}
        for pname, pol in pols.items():
            e = ev.evaluate_policy(model, norm, pol, test, pde, L, K, bud[R_MAIN], W_PROTECT)
            e["delta_rmse_pct"] = ev.relative_degradation(e["rmse"], full["rmse"])
            evals[pname] = e
            res["policies"][pname] = strip(e)
        ours = evals["PhysCache (own calibration)"]["per_traj"]["mse_h"]
        res["paired"] = {p: ev.paired_bootstrap(ours, evals[p]["per_traj"]["mse_h"], n_boot, 0, "rmse")
                         for p in pols if p != "PhysCache (own calibration)"}
        out[name] = res
        log(f"  [H5] {name:8s} full RMSE {full['rmse']:.4f} | " + " | ".join(
            f"{p.split(' (')[0]}{'*' if 'transferred' in p else ''} {e['delta_rmse_pct']:+.1f}%" for p, e in evals.items()))
    return out


# --------------------------------------------------------------------------- #
# Markdown report
# --------------------------------------------------------------------------- #
def fmt_ci(d: Dict, scale: float = 1.0, prec: int = 3) -> str:
    return f"{d['mean'] * scale:.{prec}f} [{d['lo'] * scale:.{prec}f}, {d['hi'] * scale:.{prec}f}]"


def fmt_pair(d: Dict, prec: int = 4) -> str:
    return f"{d['diff']:+.{prec}f} [{d['lo']:+.{prec}f}, {d['hi']:+.{prec}f}]"


def device_note(R: Dict) -> str:
    """Empty for CPU runs (the reference tables); names the accelerator and precision otherwise."""
    rt = R.get("config", {}).get("runtime") or {}
    if rt.get("device", "cpu") == "cpu":
        return ""
    return f" (latency on {rt.get('gpu', rt['device'])}, {rt.get('amp', 'fp32')})"


def build_tables(R: Dict) -> str:
    out: List[str] = []
    A = out.append
    bb = R["backbones"]
    A("### Backbone quality (frozen, full KV cache)\n")
    A("| Backbone | Params | Train time (s) | Test RMSE h=1 | h=5 | h=10 | h=15 | mean over K=15 |")
    A("|---|---|---|---|---|---|---|---|")
    for name, b in bb.items():
        h = b["test_full_rmse_h"]
        A(f"| {name} | {b['n_params']:,} | {b['train_seconds']:.0f} | {h[0]:.3f} | {h[4]:.3f} | {h[9]:.3f} | {h[14]:.3f} | {b['test_full_rmse']:.4f} |")
    p = R["persistence_rmse_h"]
    A(f"| persistence (no model) | - | - | {p[0]:.3f} | {p[4]:.3f} | {p[9]:.3f} | {p[14]:.3f} | {R['persistence_rmse']:.4f} |")
    A("")

    cal = R["calibration"]["data"]
    A("### Validation calibration (data-driven backbone)\n")
    A(f"Selected: lambda = {cal['best']['lam']}, weights = `{cal['best']['weights']}` "
      f"{tuple(round(x, 3) for x in WEIGHT_SETS[cal['best']['weights']])} (w_temp, w_spat, w_pde), "
      f"rho = {cal['best']['rho']} (validation RMSE {cal['best']['val_rmse']:.4f}; objective: {cal['objective']}).  ")
    A("Attention-only (lambda = 0) validation RMSE by rho: "
      + ", ".join(f"rho={d['rho']}: {d['val_rmse']:.4f}" for d in cal["attn_only"]) + ".\n")

    S = R["H4"]
    names = list(S["policies"].keys())
    A("### H4a. Relative RMSE degradation vs. full cache, Delta_RMSE % (Eq. 65), test set\n")
    A("| Policy | " + " | ".join(f"r={r:.2f} (B={R['budgets'][str(r)]})" for r in RATIOS) + " |")
    A("|---|" + "---|" * len(RATIOS))
    for n in names:
        A(f"| {n} | " + " | ".join(f"{S['policies'][n][str(r)]['delta_rmse_pct']:+.1f}" for r in RATIOS) + " |")
    A(f"\nFull KV cache test RMSE = {S['full']['rmse']:.4f} (normalised units).\n")

    A("### H4b. Absolute RMSE (pooled over 16 test trajectories and K = 15 steps)\n")
    A("| Policy | " + " | ".join(f"r={r:.2f}" for r in RATIOS) + " |")
    A("|---|" + "---|" * len(RATIOS))
    for n in names:
        A(f"| {n} | " + " | ".join(f"{S['policies'][n][str(r)]['rmse']:.4f}" for r in RATIOS) + " |")
    A("")

    A(f"### H4c. Physical consistency, memory and latency at r = {R_MAIN}{device_note(R)}\n")
    A("| Policy | RMSE | Delta_RMSE % | E_grad (Eq. 66) | E_pde (Eq. 67) | Spectral err. | HF spectral |log10| | Mass drift | Var. drift | eta_mem % (peak) | eta_mem % (mean) | Step ms (median) | Speed-up |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    f = S["full"]
    A(f"| Full KV Cache (r=1) | {f['rmse']:.4f} | +0.0 | {f['e_grad']:.5f} | {f['e_pde']:.4f} | {f['spec_err']:.4f} | {f['spec_hf']:.4f} | {f['mass_drift']:.4f} | {f['var_drift']:.4f} | 0.0 | 0.0 | {f['step_ms']:.2f} | 1.00x |")
    for n in names:
        e = S["policies"][n][str(R_MAIN)]
        A(f"| {n} | {e['rmse']:.4f} | {e['delta_rmse_pct']:+.1f} | {e['e_grad']:.5f} | {e['e_pde']:.4f} | {e['spec_err']:.4f} | {e['spec_hf']:.4f} | {e['mass_drift']:.4f} | {e['var_drift']:.4f} | {e['eta_mem_pct']:.1f} | {e['eta_mem_mean_pct']:.1f} | {e['step_ms']:.2f} | {e['speedup_vs_full']:.2f}x |")
    A(f"\nE_pde of the ground truth itself (frame-interval truncation error): {S['truth_e_pde']:.4f}.  ")
    A(f"Persistent KV bytes per sequence: full cache {f['kv_bytes_peak']:,} B (peak); "
      f"r = {R_MAIN}: {S['policies']['PhysCache (ours)'][str(R_MAIN)]['kv_bytes_peak']:,} B.\n")

    A(f"### H4d. Paired bootstrap, PhysCache minus other policy at r = {R_MAIN} (95 % CI over test trajectories; negative = PhysCache better)\n")
    A("| Compared with | RMSE diff | E_grad diff | E_pde diff | Spectral err. diff | Mass drift diff |")
    A("|---|---|---|---|---|---|")
    for n, c in S["paired_at_main"].items():
        A(f"| {n} | {fmt_pair(c['rmse'])} | {fmt_pair(c['e_grad'], 5)} | {fmt_pair(c['e_pde'])} | {fmt_pair(c['spec_err'])} | {fmt_pair(c['mass_drift'])} |")
    A(f"| Full KV Cache | {fmt_pair(S['paired_vs_full'])} | | | | |\n")

    A("### H4e. PhysCache minus attention-only RMSE at every budget (paired bootstrap, 95 % CI; negative = PhysCache better)\n")
    A("| Compared with | " + " | ".join(f"r={r:.2f}" for r in RATIOS if r < 1.0) + " |")
    A("|---|" + "---|" * (len(RATIOS) - 1))
    for n, d in S["paired_by_ratio"].items():
        A(f"| {n} | " + " | ".join(fmt_pair(d[str(r)]) for r in RATIOS if r < 1.0) + " |")
    A("")

    ab = R["ablations"]
    A(f"### Ablations at r = {R_MAIN} (test set, Delta_RMSE % vs. full cache)\n")
    A("| lambda | " + " | ".join(ab["lambda"].keys()) + " |")
    A("|---|" + "---|" * len(ab["lambda"]))
    A("| Delta_RMSE % | " + " | ".join(f"{v['delta_rmse_pct']:+.1f}" for v in ab["lambda"].values()) + " |\n")
    A("| Diagnostic weights | " + " | ".join(ab["diagnostics"].keys()) + " |")
    A("|---|" + "---|" * len(ab["diagnostics"]))
    A("| Delta_RMSE % | " + " | ".join(f"{v['delta_rmse_pct']:+.1f}" for v in ab["diagnostics"].values()) + " |\n")
    A("| rho | " + " | ".join(ab["rho"].keys()) + " |")
    A("|---|" + "---|" * len(ab["rho"]))
    A("| Delta_RMSE % | " + " | ".join(f"{v['delta_rmse_pct']:+.1f}" for v in ab["rho"].values()) + " |\n")

    O = R["oracle"]
    A("### H1. Agreement with counterfactual oracle importance (mean over test trajectories [95 % bootstrap CI])\n")
    A(f"Reference cache: {O['config']['reference_cache']}; eligible tokens: {O['config']['eligible']}; "
      f"{O['config']['n_single_token_rollouts']} single-token counterfactual rollouts in float64; P@k with k = 10 % of tokens.\n")
    titles = {"token": "Single-token removal (Eq. 56)", "group2x2": "2x2 spatial patch-group removal (Eq. 64, 4 tokens)",
              "block": "Whole temporal-block removal (Eq. 64, 64 tokens; P@k with k = 25 %)"}
    for level in ("token", "group2x2", "block"):
        A(f"**{titles[level]}**\n")
        A("| Score | Spearman h=5 | Kendall h=5 | P@k h=5 | Spearman h=15 | Kendall h=15 | P@k h=15 |")
        A("|---|---|---|---|---|---|---|")
        for m in O["H1"][level]["5"].keys():
            c5, c15 = O["H1"][level]["5"][m], O["H1"][level]["15"][m]
            A(f"| {m} | {fmt_ci(c5['spearman'])} | {fmt_ci(c5['kendall'])} | {fmt_ci(c5['p_at_k'])} | "
              f"{fmt_ci(c15['spearman'])} | {fmt_ci(c15['kendall'])} | {fmt_ci(c15['p_at_k'])} |")
        A("")

    A("**Agreement with the magnitude |I_oracle| of single-token effects (sensitivity, sign ignored)**\n")
    A("| Score | Spearman h=5 | P@k h=5 | Spearman h=15 | P@k h=15 |")
    A("|---|---|---|---|---|")
    for m in O["H1"]["token_abs"]["5"].keys():
        c5, c15 = O["H1"]["token_abs"]["5"][m], O["H1"]["token_abs"]["15"][m]
        A(f"| {m} | {fmt_ci(c5['spearman'])} | {fmt_ci(c5['p_at_k'])} | {fmt_ci(c15['spearman'])} | {fmt_ci(c15['p_at_k'])} |")
    A("")
    A("**Set-level oracle with matched removal sizes (Eq. 64).** A fraction of the 512 eligible tokens is evicted at "
      "t = L and the rollout repeated; entries are the increase of the normalised MSE x1e3 (mean over trajectories "
      "[95 % CI]). *Least-important-first* evicts the tokens a score ranks lowest - what a cache policy does, so "
      "smaller is better; *most-important-first* evicts the tokens it ranks highest, so larger is better.\n")
    for h in ("15", "5"):
        A(f"Horizon h = {h}:\n")
        A("| Score | evict lowest 25 % | lowest 50 % | lowest 75 % | evict highest 25 % | highest 50 % | highest 75 % |")
        A("|---|---|---|---|---|---|---|")
        for m in ("attn", "phys", "joint", "shuffle", "recency", "random"):
            A(f"| {m} | " + " | ".join(fmt_ci(O["H1"]["sets"][h][f"{m}|{d}|{frac}"], 1e3, 2)
                                       for d in ("lif", "mif") for frac in SET_FRACS) + " |")
        for other in ("attn", "shuffle"):
            A(f"| joint - {other} (paired) | " + " | ".join(fmt_ci(O["H1"]["sets"][h][f"joint_minus_{other}|{d}|{frac}"], 1e3, 2)
                                                           for d in ("lif", "mif") for frac in SET_FRACS) + " |")
        A("")

    H2 = O["H2"]
    A("### H2. Physics-attention disagreement (Eq. 61-62)\n")
    A(f"Thresholds from validation medians: tau_p = {H2['tau_p']:.4f}, tau_a = {H2['tau_a']:.4f}.  "
      "Importance values are mean increases of the normalised MSE, multiplied by 1e6.\n")
    A("| Group (physics, attention) | # sampled tokens | mean age (blocks) | I_oracle h=5 (x1e6) | I_oracle h=15 (x1e6) | mean abs. I h=15 (x1e6) | frac. I>0 (h=15) |")
    A("|---|---|---|---|---|---|---|")
    for g in ("HH", "HL", "LH", "LL"):
        g5, g15 = H2["groups"]["5"][g], H2["groups"]["15"][g]
        A(f"| G_{g} | {g15['n_tokens']} | {g15['mean_age']:.2f} | {fmt_ci(g5, 1e6, 2)} | {fmt_ci(g15, 1e6, 2)} | {fmt_ci(g15['abs'], 1e6, 2)} | {g15['frac_positive']:.2f} |")
    cc = H2["census_counts"]
    A(f"\nCensus of all eligible tokens: " + ", ".join(f"G_{g} = {cc[g]}" for g in ("HH", "HL", "LH", "LL")) + ".\n")
    A("| Contrast | h=5 (x1e6) | P(>0) | h=15 (x1e6) | P(>0) |")
    A("|---|---|---|---|---|")
    for key, title in (("raw", "mean(I_HL) - mean(I_LL)"), ("age_controlled", "same, within identical age (temporal block)")):
        d5, d15 = H2["HL_minus_LL"]["5"][key], H2["HL_minus_LL"]["15"][key]
        A(f"| {title} | {fmt_ci(d5, 1e6, 2)} | {d5['frac_pos']:.3f} | {fmt_ci(d15, 1e6, 2)} | {d15['frac_pos']:.3f} |")
    A("")
    sl = H2["set_level"]
    A(f"Set-level version with matched sizes and ages: within every temporal block the same number of G_HL and G_LL "
      f"tokens is evicted together (mean set size {sl['15']['mean_set_size']:.0f} tokens, {sl['15']['n_traj']} trajectories); "
      "entries are the increase of the normalised MSE x1e3.\n")
    A("| Evicted set | h=5 (x1e3) | h=15 (x1e3) |")
    A("|---|---|---|")
    for key, title in (("HL", "all matched G_HL tokens"), ("LL", "all matched G_LL tokens"), ("HL_minus_LL", "difference HL - LL (paired)")):
        A(f"| {title} | {fmt_ci(sl['5'][key], 1e3, 3)} | {fmt_ci(sl['15'][key], 1e3, 3)} |")
    A(f"\nP(HL - LL > 0) under the bootstrap: h=5: {sl['5']['HL_minus_LL']['frac_pos']:.3f}, h=15: {sl['15']['HL_minus_LL']['frac_pos']:.3f}.\n")
    A("Partial rank regression of oracle importance on physics rank and attention rank with age fixed effects "
      "(per-trajectory coefficients, mean [95 % CI]):\n")
    A("| Horizon | physics-rank coefficient | attention-rank coefficient |")
    A("|---|---|---|")
    for h in ("5", "15"):
        A(f"| h={h} | {fmt_ci(H2['partial'][h]['phys_rank_coef'])} | {fmt_ci(H2['partial'][h]['attn_rank_coef'])} |")
    A("")

    H3 = R["H3"]
    A(f"### H3. Shuffled-physics control at r = {R_MAIN}\n")
    A("| Quantity | PhysCache | Shuffled physics | Difference (PhysCache - shuffled) [95 % CI] |")
    A("|---|---|---|---|")
    A(f"| Test RMSE (Eq. 76) | {H3['rmse_physcache']:.4f} | {H3['rmse_shuffle_mean']:.4f} +/- {H3['rmse_shuffle_std']:.4f} "
      f"({len(H3['rmse_shuffle_per_seed'])} permutations) | {fmt_pair(H3['paired'])} |")
    for h in ("5", "15"):
        j, s, d = (O["H1"]["token"][h]["joint"]["spearman"], O["H1"]["token"][h]["shuffle"]["spearman"],
                   O["H1"]["token"][h]["joint_minus_shuffle"]["spearman"])
        A(f"| Spearman rho_rank vs. oracle, h={h} (Eq. 77) | {j['mean']:.3f} | {s['mean']:.3f} | {fmt_ci(d)} |")
    A("")

    A(f"### H5. Backbone generalisation at r = {R_MAIN} (test set)\n")
    A("| Backbone | Full-cache RMSE | Full-cache E_pde | Calibration (lambda, weights, rho) | Policy | RMSE | Delta_RMSE % | PhysCache - policy RMSE [95 % CI] |")
    A("|---|---|---|---|---|---|---|---|")
    for name, res in R["H5"].items():
        c = res["calibration"]
        for pname, e in res["policies"].items():
            pair = fmt_pair(res["paired"][pname]) if pname in res["paired"] else "-"
            A(f"| {name} | {res['full']['rmse']:.4f} | {res['full']['e_pde']:.4f} | ({c['lam']}, {c['weights']}, {c['rho']}) | {pname} | {e['rmse']:.4f} | {e['delta_rmse_pct']:+.1f} | {pair} |")
    A("")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage", choices=("prepare", "all"), default="all")
    ap.add_argument("--retrain", action="store_true", help="ignore cached data and checkpoints")
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=list(BACKBONES),
                    help="training objectives to run; 'data' is always required")
    ap.add_argument("--tf-steps", type=int, default=900)
    ap.add_argument("--ro-steps", type=int, default=300)
    ap.add_argument("--oracle-per-cell", type=int, default=8,
                    help="tokens per (temporal block, physics, attention) stratum; 0 = all eligible tokens")
    ap.add_argument("--oracle-trajs", type=int, default=16, help="test trajectories used for the oracle analysis")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--artifacts", default=os.path.join(ROOT, "artifacts"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--tag", default="", help="suffix for output files (e.g. for extra training seeds)")
    add_runtime_args(ap)
    args = ap.parse_args()
    os.makedirs(args.artifacts, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    t_start = time.time()
    rt = runtime_from_args(args)
    log(f"[runtime] {rt.describe()}")

    pde, data = prepare_data(args.artifacts, args.seed, args.retrain)
    models, infos = {}, {}
    norm = None
    if "data" not in args.backbones:
        ap.error("--backbones must include 'data'")
    for name in args.backbones:
        models[name], norm, infos[name] = prepare_backbone(name, pde, data, args.artifacts, args.seed, args.retrain,
                                                           args.tf_steps, args.ro_steps, rt)
    if args.stage == "prepare":
        return
    fingerprints = {n: param_fingerprint(m) for n, m in models.items()}
    val, test = eval_splits(data, rt)
    diag = make_diag(pde, data, norm)
    N = models["data"].N
    bud = budgets(N)
    R: Dict = {
        "config": {"L": L, "K": K, "w": W_PROTECT, "N": N, "N_full": (L + K - 1) * N, "ratios": list(RATIOS),
                   "pde": pde.to_dict(), "dt_frame": pde.dt_frame, "seed": args.seed,
                   "n_train": int(data["train"]["fields"].shape[0]), "n_val": int(val["fields"].shape[0]),
                   "n_test": int(test["fields"].shape[0]), "model": infos["data"]["model_config"],
                   "train": {n: infos[n]["train_config"] for n in infos},
                   "diag_q05": diag.q05, "diag_q95": diag.q95,
                   "grid": {"lambda": list(LAMBDAS), "rho": list(RHOS), "weights": WEIGHT_SETS,
                            "calibration_ratios": list(CALIB_RATIOS)},
                   "torch": torch.__version__, "threads": torch.get_num_threads(), "runtime": rt.describe()},
        "budgets": {str(r): b for r, b in bud.items()},
        "persistence_rmse_h": persistence_rmse(test, norm),
    }
    R["persistence_rmse"] = float(np.sqrt(np.mean(np.square(R["persistence_rmse_h"]))))

    log("\n[1/6] backbone quality (full cache) and validation calibration")
    R["backbones"], R["calibration"] = {}, {}
    for name, model in models.items():
        full = ev.evaluate_policy(model, norm, FullCache(), test, pde, L, K, None, W_PROTECT)
        R["backbones"][name] = {"n_params": infos[name]["n_params"], "train_seconds": infos[name]["train_seconds"],
                                "test_full_rmse": full["rmse"], "test_full_rmse_h": full["rmse_h"],
                                "test_full_e_pde": full["e_pde"], "test_full_e_grad": full["e_grad"]}
        tic = time.time()
        R["calibration"][name] = calibrate_physcache(model, norm, diag, pde, val, bud)
        b = R["calibration"][name]["best"]
        log(f"  {name:8s} test full-cache RMSE {full['rmse']:.4f} | calibrated lambda={b['lam']} weights={b['weights']} "
            f"rho={b['rho']} (val RMSE {b['val_rmse']:.4f}); best attention-only rho={R['calibration'][name]['best_attn_rho']} "
            f"[{time.time() - tic:.0f}s]")

    model, cal = models["data"], R["calibration"]["data"]
    log("\n[2/6] H4: budget sweep on the test set (data-driven backbone)")
    R["H4"] = run_budget_sweep(model, norm, diag, pde, test, cal, bud, args.n_boot)
    log("\n[3/6] ablations")
    R["ablations"] = run_ablations(model, norm, diag, pde, test, cal, bud, R["H4"]["full"]["rmse"])
    log("\n[4/6] H1 / H2: counterfactual oracle token importance")
    oracle_split = {k: v[: args.oracle_trajs] for k, v in test.items()}
    R["oracle"] = run_oracle(model, norm, diag, pde, val, oracle_split, cal, args.oracle_per_cell or None, args.n_boot)
    log("\n[5/6] H3: shuffled-physics control")
    R["H3"] = run_shuffle_control(model, norm, diag, pde, test, cal, bud, args.n_boot)
    log(f"  RMSE PhysCache {R['H3']['rmse_physcache']:.4f} vs shuffled {R['H3']['rmse_shuffle_mean']:.4f}")
    log("\n[6/6] H5: backbone generalisation")
    R["H5"] = run_backbone_comparison(models, norm, diag, pde, val, test, R["calibration"], bud, args.n_boot)

    # Eq. 29: the frozen parameters were never modified by any cache policy or calibration
    R["frozen_check"] = {n: {"before": fingerprints[n], "after": param_fingerprint(m),
                             "unchanged": fingerprints[n] == param_fingerprint(m),
                             "any_requires_grad": any(p.requires_grad for p in m.parameters())}
                         for n, m in models.items()}
    R["wall_clock_seconds"] = time.time() - t_start

    R = json.loads(json.dumps(R))                                 # normalise keys to strings
    with open(os.path.join(args.out, f"hypotheses{args.tag}.json"), "w") as fh:
        json.dump(R, fh, indent=1)
    tables = build_tables(R)
    with open(os.path.join(args.out, f"hypotheses_tables{args.tag}.md"), "w") as fh:
        fh.write(tables + "\n")
    log("\n" + tables)
    log(f"\nfrozen-parameter check: {R['frozen_check']}")
    log(f"done in {R['wall_clock_seconds']:.0f}s -> {args.out}/hypotheses{args.tag}.json")


if __name__ == "__main__":
    main()
