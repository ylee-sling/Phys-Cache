#!/usr/bin/env python
"""Ablation benchmark of the four symbolic-filter extensions of PhysCache.

All variants run on the same frozen data-driven backbone under two regimes:

    clean  : noise-free observations and rollouts
    noisy  : white Gaussian noise (sigma = 0.03 channel std) added to every field
             that enters the model - observed context and fed-back predictions -
             to stress-test the physical diagnostics (paper Sections 2.5 and 5)

The main budget is r = 0.25; because vanilla PhysCache already matches the full
cache there, the same tables are also produced at r = 0.15 and r = 0.10, where
cache selection has headroom.

Variants: matched attention-only, vanilla PhysCache, PhysCache + each single
filter, and Symbolic-PhysCache (all four).  References: full cache with and
without the rollout projection (to separate the effect of projecting the state
from the effect on cache selection), a sliding window, and vanilla PhysCache
re-calibrated on noisy validation data.  A stress test repeats the spectral
filter with diagnostic weights that include the noise-sensitive PDE residual.

Usage:  python scripts/run_symbolic_extensions.py      (re-uses artifacts/ and results/hypotheses.json)
        python scripts/run_symbolic_extensions.py --device cuda --amp bf16     (NVIDIA GPU)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Callable, Dict, List, Sequence

import numpy as np
import torch
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from run_sandbox_hypotheses import (K, L, R_MAIN, W_PROTECT, WEIGHT_SETS, budgets, calibrate_physcache,  # noqa: E402
                                    device_note, eval_splits, fmt_pair, log, make_diag, param_fingerprint,
                                    prepare_backbone, prepare_data)
from src import evaluation as ev                                           # noqa: E402
from src.cache_policies import CachePolicy, FullCache, PhysCache, SlidingWindow   # noqa: E402
from src.runtime import add_runtime_args, runtime_from_args                 # noqa: E402
from src.symbolic_filters import (DynamicRegimeSymbolicGate, PhysicalProjectionFilter,  # noqa: E402
                                  SpectralDiagnosticFilter, UpstreamTransportSymbolicFilter)

PATCH = 4
BUDGET_RATIOS = (R_MAIN, 0.15, 0.10)
# small validation grids: one or two knobs per filter, everything else is fixed a priori
GATE_GRID = [dict(delta=0.3, lam_span=0.25, tau_age=4.0), dict(delta=0.15, lam_span=0.25, tau_age=4.0),
             dict(delta=0.3, lam_span=0.15, tau_age=4.0), dict(delta=0.3, lam_span=0.25, tau_age=8.0)]
SPECTRAL_GRID = [dict(energy=0.99), dict(energy=0.95)]
TRANSPORT_GRID = [dict(c_diff=1.0, floor=0.25), dict(c_diff=1.0, floor=0.5), dict(c_diff=0.5, floor=0.25),
                  dict(c_diff=1.0, floor=0.75)]
PROJECTION_GRID = [dict(energy=0.999), dict(energy=0.99)]
SINGLE = ["+ DynamicRegimeSymbolicGate", "+ SpectralDiagnosticFilter", "+ UpstreamTransportSymbolicFilter",
          "+ PhysicalProjectionFilter", "Symbolic-PhysCache (all 4)"]
METRICS = ("mae", "e_grad", "e_pde", "spec_err", "spec_hf", "spec_hf_signed", "mass_drift", "var_drift")


class FullCacheProjected(FullCache):
    """Full cache whose predictions are projected before being fed back (reference only)."""
    name = "Full KV Cache + projection"

    def __init__(self, projection):
        self.projection = projection

    def project(self, x):
        return self.projection(x)


def evaluate(model, norm, policy: CachePolicy, split, pde, budget, sigma: float, seeds: Sequence[int]) -> Dict:
    """Metrics averaged over noise realisations (one run if sigma == 0)."""
    runs = [ev.evaluate_policy(model, norm, policy, split, pde, L, K, budget, W_PROTECT, noise_sigma=sigma, noise_seed=s)
            for s in (seeds if sigma > 0 else (0,))]
    mse = torch.stack([r["per_traj"]["mse_h"] for r in runs]).mean(dim=0)          # [n_traj, K], averaged over noise seeds
    out = {"rmse": ev.pooled_rmse(mse), "mse_traj": mse}
    for k in METRICS:
        out[k] = float(np.mean([r[k] for r in runs]))
        out[k + "_traj"] = torch.stack([r["per_traj"][k] for r in runs]).mean(dim=0)
    out["tokens_final"] = runs[0]["tokens_final"]
    return out


def select(name: str, grid: List[Dict], build: Callable[[Dict], CachePolicy], score: Callable[[CachePolicy], float]) -> Dict:
    table = [{"params": g, "val_score": score(build(g))} for g in grid]
    best = min(table, key=lambda d: d["val_score"])
    log(f"  [select] {name:12s} " + "  ".join(f"{d['params']}: {d['val_score']:.4f}" for d in table)
        + f"  -> {best['params']}")
    return {"best": best["params"], "table": table}


def diagnostic_robustness(diag, sdiag, weights, test, norm, sigma: float, seed: int = 0) -> Dict:
    """How well do physical diagnostics computed from noisy fields reproduce the clean ones?"""
    gen = torch.Generator().manual_seed(seed)
    f, v = test["fields"][:, :L], test["vel"][:, :L]
    noisy = f + sigma * torch.randn(f.shape, generator=gen).to(f.device) * norm.stats(f)[1]
    uniform = (1 / 3, 1 / 3, 1 / 3)
    out = {}
    for label, d in (("plain", diag), ("spectral", sdiag)):
        per = {m: ([], []) for m in ("temp", "spat", "pde", "p_calibrated", "p_uniform")}
        ref = []
        for s in range(1, L):
            nc = d.normalize(d.raw(f[:, s], f[:, s - 1], v[:, s]))
            nn_ = d.normalize(d.raw(noisy[:, s], noisy[:, s - 1], v[:, s]))
            for m in ("temp", "spat", "pde"):
                per[m][0].append(nc[m].flatten())
                per[m][1].append(nn_[m].flatten())
            for key, w in (("p_calibrated", weights), ("p_uniform", uniform)):
                per[key][0].append(d.combine(nc, w).flatten())
                per[key][1].append(d.combine(nn_, w).flatten())
            ref.append(diag.score(f[:, s], f[:, s - 1], v[:, s], uniform).flatten())
        quiet = torch.cat(ref).cpu().numpy() < 0.05                     # truly quiescent tokens (unfiltered clean score)
        res = {"n_quiescent": int(quiet.sum()), "n_tokens": int(len(quiet))}
        for m, (c, n) in per.items():
            c, n = torch.cat(c).cpu().numpy(), torch.cat(n).cpu().numpy()
            res[f"spearman_{m}"] = float(stats.spearmanr(c, n).statistic) if np.ptp(n) > 0 else float("nan")
            res[f"quiescent_clean_{m}"] = float(c[quiet].mean())
            res[f"quiescent_noisy_{m}"] = float(n[quiet].mean())
            res[f"saturated_noisy_{m}"] = float((n >= 1.0 - 1e-6).mean())
        out[label] = res
    return out


def fmt(x: float, prec: int = 3) -> str:
    return "n/a" if x != x else f"{x:.{prec}f}"


def build_tables(R: Dict) -> str:
    out: List[str] = []
    A = out.append
    c = R["config"]
    A("### Symbolic-filter settings (all calibrated without the test set)\n")
    A("| Filter | Symbolic calibration (training set) | Validation-selected knob(s) |")
    A("|---|---|---|")
    A(f"| DynamicRegimeSymbolicGate | Pe_ref = {c['gate']['pe_ref']:.3f}, Da_ref = {c['gate']['da_ref']:.3f}, beta = 2 | {c['gate']['selected']} |")
    A(f"| SpectralDiagnosticFilter | Butterworth order 4, cutoff k_c = {c['spectral']['k_c']:.2f} (Nyquist = 16) | {c['spectral']['selected']} |")
    A(f"| UpstreamTransportSymbolicFilter | r_diff = c sqrt(D_mean (t-s) dt) + L_patch, D_mean = {c['D_mean']}, dt = {c['dt_frame']} | {c['transport']['selected']} |")
    A(f"| PhysicalProjectionFilter | Butterworth order 8, cutoff k_c = {c['projection']['k_c']:.2f}; bounds u in [{c['projection']['lo'][0]:.3f}, {c['projection']['hi'][0]:.3f}], c in [{c['projection']['lo'][1]:.3f}, {c['projection']['hi'][1]:.3f}] | {c['projection']['selected']} |")
    A("")
    v, vn = c["vanilla"], c["vanilla_noisy_recalibration"]
    A(f"Vanilla PhysCache uses the clean validation calibration lambda = {v['lam']}, weights = `{v['weights']}`, rho = {v['rho']}. "
      f"Re-calibration on noisy validation data selects lambda = {vn['lam']}, weights = `{vn['weights']}`, rho = {vn['rho']}. "
      f"Knob selection objective: {c['selection_objective']}.\n")

    for r in c["ratios"]:
        for regime, title in (("clean", "clean rollout"),
                              ("noisy", f"noisy rollout (sigma = {c['sigma']}, mean over {len(c['noise_seeds'])} noise realisations)")):
            T = R["tables"][str(r)][regime]
            A(f"### r = {r} (B = {c['budgets'][str(r)]}), {title}\n")
            A("| Variant | RMSE | Delta_RMSE % vs full | RMSE diff vs vanilla [95 % CI] | E_grad | E_pde | Spectral err. | HF energy log10 ratio | Mass drift | Var. drift |")
            A("|---|---|---|---|---|---|---|---|---|---|")
            for name, e in T.items():
                if name.startswith("stress:"):
                    continue
                pair = fmt_pair(e["vs_vanilla"]) if "vs_vanilla" in e else "-"
                A(f"| {name} | {e['rmse']:.4f} | {e['delta_rmse_pct']:+.1f} | {pair} | {e['e_grad']:.5f} | {e['e_pde']:.4f} | "
                  f"{e['spec_err']:.4f} | {e['spec_hf_signed']:+.2f} | {e['mass_drift']:.4f} | {e['var_drift']:.4f} |")
            A("")

    A("### Gains of each filter over vanilla PhysCache, in % of the vanilla value (negative = better)\n")
    A("| Budget | Filter | clean: RMSE | clean: E_grad | clean: E_pde | clean: spectral | noisy: RMSE | noisy: E_grad | noisy: E_pde | noisy: spectral |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for r in c["ratios"]:
        for name in SINGLE:
            g = R["gains"][str(r)][name]
            A(f"| r = {r} | {name} | " + " | ".join(f"{g[reg][m]:+.1f}" for reg in ("clean", "noisy")
                                                   for m in ("rmse", "e_grad", "e_pde", "spec_err")) + " |")
    A("")

    pf = R["projection_on_full"]
    A(f"Projection applied to the full cache (no eviction), RMSE difference to the plain full cache: "
      f"clean {fmt_pair(pf['clean'])}, noisy {fmt_pair(pf['noisy'])}.\n")
    A("### Stress test of the SpectralDiagnosticFilter: diagnostic weights that include the PDE residual\n")
    A("RMSE (Delta_RMSE % vs. full cache of the same regime); the last two columns are the paired RMSE differences "
      "filtered - unfiltered [95 % CI] without and with noise (negative = the filter helps).\n")
    A("| Budget | Diagnostic weights | clean, raw | clean, filtered | noisy, raw | noisy, filtered "
      "| clean: filtered - raw | noisy: filtered - raw |")
    A("|---|---|---|---|---|---|---|---|")
    for r in c["ratios"]:
        for wname in ("uniform", "pde"):
            cells = []
            for regime in ("clean", "noisy"):
                for kind in ("raw", "filtered"):
                    e = R["tables"][str(r)][regime][f"stress:{wname}:{kind}"]
                    cells.append(f"{e['rmse']:.4f} ({e['delta_rmse_pct']:+.1f})")
            pairs = [R["tables"][str(r)][regime][f"stress:{wname}:filtered"]["vs_raw"] for regime in ("clean", "noisy")]
            A(f"| r = {r} | `{wname}` | " + " | ".join(cells) + " | " + " | ".join(fmt_pair(p) for p in pairs) + " |")
    A("")

    D = R["diagnostic_robustness"]
    A(f"### Robustness of the diagnostics to sigma = {c['sigma']} input noise (observed context of the test set)\n")
    A("Spearman rank correlation between the diagnostic computed from noisy fields and from clean fields, and the mean "
      "normalised value assigned to truly quiescent tokens (clean -> noisy).\n")
    A("| Diagnostics | Spearman temp | spat | pde | p (calibrated weights) | p (uniform weights) | quiescent g_temp | quiescent g_spat | quiescent g_pde | tokens with saturated g_pde = 1 under noise |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for label, title in (("plain", "Eqs. 10-12 on raw fields"), ("spectral", "with SpectralDiagnosticFilter")):
        d = D[label]
        A(f"| {title} | {fmt(d['spearman_temp'])} | {fmt(d['spearman_spat'])} | {fmt(d['spearman_pde'])} | "
          f"{fmt(d['spearman_p_calibrated'])} | {fmt(d['spearman_p_uniform'])} | "
          + " | ".join(f"{d[f'quiescent_clean_{m}']:.3f} -> {d[f'quiescent_noisy_{m}']:.3f}" for m in ("temp", "spat", "pde"))
          + f" | {100 * d['saturated_noisy_pde']:.1f} % |")
    A(f"\nQuiescent tokens: unfiltered clean uniform-weight score below 0.05 ({D['plain']['n_quiescent']} of "
      f"{D['plain']['n_tokens']} tokens). `n/a`: the noisy diagnostic is constant, so no rank correlation exists.\n")

    where = device_note({"config": c}).replace(" (latency on ", "").rstrip(")") or "CPU"
    A(f"### Cache-management cost at r = {R_MAIN} (single sequence, {where})\n")
    A("| Variant | Median autoregressive step (ms) +/- std of per-run means | Step time relative to full cache |")
    A("|---|---|---|")
    for name, lat in R["latency"].items():
        A(f"| {name} | {lat['step_ms']:.2f} +/- {lat['step_ms_std']:.2f} | {lat['step_ms'] / R['latency']['Full KV Cache']['step_ms']:.2f}x |")
    A("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=0.03)
    ap.add_argument("--noise-seeds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--tf-steps", type=int, default=900)
    ap.add_argument("--ro-steps", type=int, default=300)
    ap.add_argument("--artifacts", default=os.path.join(ROOT, "artifacts"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--tag", default="")
    add_runtime_args(ap)
    args = ap.parse_args()
    os.makedirs(args.artifacts, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    t_start = time.time()
    rt = runtime_from_args(args)
    log(f"[runtime] {rt.describe()}")

    pde, data = prepare_data(args.artifacts, args.seed, False)
    model, norm, _ = prepare_backbone("data", pde, data, args.artifacts, args.seed, False, args.tf_steps,
                                      args.ro_steps, rt)
    fp = param_fingerprint(model)
    train = data["train"]                       # calibration of the symbolic filters stays on the host
    val, test = eval_splits(data, rt)
    mean, std = norm.mean.flatten(), norm.std.flatten()
    bud = budgets(model.N)
    diag = make_diag(pde, data, norm)
    seeds = list(range(args.noise_seeds))
    sigma = args.sigma

    # vanilla PhysCache calibration: reuse the hypothesis run if available, otherwise calibrate on validation
    hyp = os.path.join(args.out, f"hypotheses{args.tag}.json")
    if os.path.exists(hyp):
        cal = json.load(open(hyp))["calibration"]["data"]
        log(f"[calibration] reusing {hyp}")
    else:
        cal = calibrate_physcache(model, norm, diag, pde, val, bud)
    b = cal["best"]
    lam, rho, w = b["lam"], b["rho"], WEIGHT_SETS[b["weights"]]
    log(f"[calibration] vanilla PhysCache: lambda={lam} weights={b['weights']} rho={rho}")

    # ---- validation selection of the filter knobs (clean + noisy validation, never the test set) ----
    def val_score(policy: CachePolicy) -> float:
        vals = []
        for r in BUDGET_RATIOS:
            clean = ev.evaluate_policy(model, norm, policy, val, pde, L, K, bud[r], W_PROTECT)["rmse"]
            noisy = np.mean([ev.evaluate_policy(model, norm, policy, val, pde, L, K, bud[r], W_PROTECT,
                                                noise_sigma=sigma, noise_seed=1000 + s)["rmse"] for s in (0, 1)])
            vals.append(0.5 * (clean + noisy))
        return float(np.mean(vals))

    def make_gate(g):
        return DynamicRegimeSymbolicGate(pde, PATCH, std, **g).calibrate(train["fields"], train["vel"])

    def make_sdiag(g):
        spec = SpectralDiagnosticFilter(pde.H, pde.W, **g).calibrate(train["fields"], mean, std)
        return make_diag(pde, data, norm, pre_filter=spec), spec

    def make_proj(g):
        return PhysicalProjectionFilter(pde.H, pde.W, **g).calibrate(train["fields"], mean, std)

    log("\n[1/5] validation selection of filter knobs")
    log(f"  vanilla PhysCache validation objective: {val_score(PhysCache(diag, lam, w, rho)):.4f}")
    sel_gate = select("gate", GATE_GRID, lambda g: PhysCache(diag, lam, w, rho, regime_gate=make_gate(g)), val_score)
    sel_spec = select("spectral", SPECTRAL_GRID, lambda g: PhysCache(make_sdiag(g)[0], lam, w, rho), val_score)
    sel_tr = select("transport", TRANSPORT_GRID,
                    lambda g: PhysCache(diag, lam, w, rho, transport=UpstreamTransportSymbolicFilter(pde, PATCH, **g)), val_score)
    sel_proj = select("projection", PROJECTION_GRID, lambda g: PhysCache(diag, lam, w, rho, projection=make_proj(g)), val_score)

    gate = make_gate(sel_gate["best"])
    sdiag, spec = make_sdiag(sel_spec["best"])
    transport = UpstreamTransportSymbolicFilter(pde, PATCH, **sel_tr["best"])
    proj = make_proj(sel_proj["best"])

    log("\n[2/5] re-calibration of vanilla PhysCache on noisy validation data (reference row)")
    cal_noisy = calibrate_physcache(model, norm, diag, pde, val, bud, noise_sigma=sigma, noise_seeds=(0,),
                                    ratios=BUDGET_RATIOS)
    bn = cal_noisy["best"]
    log(f"  noisy-validation optimum: lambda={bn['lam']} weights={bn['weights']} rho={bn['rho']} (val RMSE {bn['val_rmse']:.4f})")

    variants: Dict[str, CachePolicy] = {
        "Matched Attention-Only (lam=0)": PhysCache(diag, 0.0, w, rho),
        "Vanilla PhysCache": PhysCache(diag, lam, w, rho),
        "+ DynamicRegimeSymbolicGate": PhysCache(diag, lam, w, rho, regime_gate=gate),
        "+ SpectralDiagnosticFilter": PhysCache(sdiag, lam, w, rho),
        "+ UpstreamTransportSymbolicFilter": PhysCache(diag, lam, w, rho, transport=transport),
        "+ PhysicalProjectionFilter": PhysCache(diag, lam, w, rho, projection=proj),
        "Symbolic-PhysCache (all 4)": PhysCache(sdiag, lam, w, rho, regime_gate=gate, transport=transport, projection=proj),
    }
    references: Dict[str, CachePolicy] = {
        "Full KV Cache": FullCache(),
        "Full KV Cache + projection": FullCacheProjected(proj),
        "Sliding Window": SlidingWindow(),
        "Vanilla PhysCache (re-calibrated on noisy validation)": PhysCache(diag, bn["lam"], WEIGHT_SETS[bn["weights"]], bn["rho"]),
    }
    stress: Dict[str, CachePolicy] = {}
    for wname in ("uniform", "pde"):                    # weight sets that include the noise-sensitive PDE residual
        stress[f"stress:{wname}:raw"] = PhysCache(diag, lam, WEIGHT_SETS[wname], rho)
        stress[f"stress:{wname}:filtered"] = PhysCache(sdiag, lam, WEIGHT_SETS[wname], rho)

    log("\n[3/5] test evaluation")
    R: Dict = {"tables": {}, "gains": {}}
    full_cache = {}
    for regime, sg in (("clean", 0.0), ("noisy", sigma)):   # budget-independent references, evaluated once
        full_cache[regime] = {n: evaluate(model, norm, references[n], test, pde, None, sg, seeds)
                              for n in ("Full KV Cache", "Full KV Cache + projection")}
    for r in BUDGET_RATIOS:
        R["tables"][str(r)] = {}
        for regime, sg in (("clean", 0.0), ("noisy", sigma)):
            res = dict(full_cache[regime])
            for name, pol in {**references, **variants, **stress}.items():
                if name not in res:
                    res[name] = evaluate(model, norm, pol, test, pde, bud[r], sg, seeds)
            full, van = res["Full KV Cache"], res["Vanilla PhysCache"]
            table = {}
            for name in list(references) + list(variants) + list(stress):
                e = res[name]
                row = {k: v for k, v in e.items() if not k.endswith("_traj")}
                row["delta_rmse_pct"] = ev.relative_degradation(e["rmse"], full["rmse"])
                if name not in ("Vanilla PhysCache", "Full KV Cache"):
                    row["vs_vanilla"] = ev.paired_bootstrap(e["mse_traj"], van["mse_traj"], args.n_boot, 0, "rmse")
                    for m in ("e_grad", "e_pde", "spec_err"):
                        row[f"vs_vanilla_{m}"] = ev.paired_bootstrap(e[m + "_traj"], van[m + "_traj"], args.n_boot, 0, "mean")
                if name.endswith(":filtered"):
                    raw = res[name.replace(":filtered", ":raw")]
                    row["vs_raw"] = ev.paired_bootstrap(e["mse_traj"], raw["mse_traj"], args.n_boot, 0, "rmse")
                table[name] = row
                if not name.startswith("stress:"):
                    log(f"  [r={r} {regime}] {name:55s} RMSE {e['rmse']:.4f} ({row['delta_rmse_pct']:+6.1f}%)  "
                        f"E_grad {e['e_grad']:.5f}  E_pde {e['e_pde']:.4f}  spec {e['spec_err']:.4f}")
            R["tables"][str(r)][regime] = table
        R["gains"][str(r)] = {
            name: {regime: {m: 100.0 * (R["tables"][str(r)][regime][name][m] - R["tables"][str(r)][regime]["Vanilla PhysCache"][m])
                            / R["tables"][str(r)][regime]["Vanilla PhysCache"][m] for m in ("rmse", "e_grad", "e_pde", "spec_err")}
                   for regime in ("clean", "noisy")} for name in SINGLE}

    log("\n[4/5] robustness of the physical diagnostics to input noise")
    R["diagnostic_robustness"] = diagnostic_robustness(diag, sdiag, w, test, norm, sigma)
    log("\n[5/5] cache-management latency")
    R["latency"] = ev.measure_latencies(model, norm, {"Full KV Cache": (FullCache(), None),
                                                      **{n: (p, bud[R_MAIN]) for n, p in variants.items()}},
                                        test, pde, L, K, W_PROTECT)
    # effect of the projection on the full cache (no cache selection involved)
    R["projection_on_full"] = {
        regime: ev.paired_bootstrap(full_cache[regime]["Full KV Cache + projection"]["mse_traj"],
                                    full_cache[regime]["Full KV Cache"]["mse_traj"], args.n_boot, 0, "rmse")
        for regime in ("clean", "noisy")}

    R["config"] = {
        "sigma": sigma, "noise_seeds": seeds, "ratios": list(BUDGET_RATIOS), "budgets": {str(r): bud[r] for r in BUDGET_RATIOS},
        "D_mean": pde.D_mean, "dt_frame": pde.dt_frame, "vanilla": b, "vanilla_noisy_recalibration": bn,
        "gate": {"pe_ref": gate.pe_ref, "da_ref": gate.da_ref, "selected": sel_gate["best"], "table": sel_gate["table"]},
        "spectral": {"k_c": spec.k_c, "selected": sel_spec["best"], "table": sel_spec["table"]},
        "transport": {"selected": sel_tr["best"], "table": sel_tr["table"]},
        "projection": {"k_c": proj.k_c, "lo": proj.lo.flatten().tolist(), "hi": proj.hi.flatten().tolist(),
                       "selected": sel_proj["best"], "table": sel_proj["table"]},
        "selection_objective": ("mean over r in " + str(list(BUDGET_RATIOS))
                                + " of 0.5 * (clean validation RMSE + noisy validation RMSE, 2 noise seeds)"),
        "runtime": rt.describe(),
    }
    R["frozen_check"] = {"unchanged": fp == param_fingerprint(model)}
    R["wall_clock_seconds"] = time.time() - t_start
    R = json.loads(json.dumps(R))
    with open(os.path.join(args.out, f"symbolic{args.tag}.json"), "w") as fh:
        json.dump(R, fh, indent=1)
    tables = build_tables(R)
    with open(os.path.join(args.out, f"symbolic_tables{args.tag}.md"), "w") as fh:
        fh.write(tables + "\n")
    log("\n" + tables)
    log(f"frozen-parameter check: {R['frozen_check']}; done in {R['wall_clock_seconds']:.0f}s")


if __name__ == "__main__":
    main()
