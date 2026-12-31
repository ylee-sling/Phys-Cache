#!/usr/bin/env python
"""Repeat the step-latency measurement of ``run_sandbox_hypotheses.py``.

Latency is the only quantity in RESULTS.md that is not deterministic.  This
script re-times every policy at r = 0.25 with the calibration stored by the
hypothesis run and reports how much the speed-up over the full KV cache
(Eq. 69) varies between independent repetitions of the whole measurement.

    python scripts/latency_repeats.py --seeds 0 1 2 --reps 5

It needs ``results/hypotheses{tag}.json`` and the frozen checkpoint of each
seed (both are shipped for seeds 0, 1 and 2); the simulated data is
regenerated if it is not cached.  Nothing is trained and no accuracy number is
touched.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src import evaluation as ev                                           # noqa: E402
from src.cache_policies import FullCache                                    # noqa: E402
from run_sandbox_hypotheses import (K, L, R_MAIN, W_PROTECT, budgets, log, make_diag, policy_suite,  # noqa: E402
                                    prepare_backbone, prepare_data)
from src.runtime import Runtime, add_runtime_args, make_runtime, runtime_from_args   # noqa: E402


def time_seed(seed: int, tag: str, reps: int, artifacts: str, results: str, runtime: Optional[Runtime] = None) -> Dict:
    runtime = runtime or make_runtime("cpu", "fp32")
    res_path = os.path.join(results, f"hypotheses{tag}.json")
    ckpt_path = os.path.join(artifacts, f"backbone_data_seed{seed}.pt")
    for path in (res_path, ckpt_path):
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found - run scripts/run_sandbox_hypotheses.py --seed {seed} "
                             f"{'--tag ' + tag if tag else ''} first")
    with open(res_path) as fh:
        cal = json.load(fh)["calibration"]["data"]
    pde, data = prepare_data(artifacts, seed, False)
    model, norm, _ = prepare_backbone("data", pde, data, artifacts, seed, False, 0, 0, runtime)
    diag = make_diag(pde, data, norm)
    suite = policy_suite(diag, cal)
    budget = budgets(model.N)[R_MAIN]
    policies = {"Full KV Cache": (FullCache(), None), **{n: (p, budget) for n, p in suite.items()}}
    step_ms: Dict[str, List[float]] = {n: [] for n in policies}
    for rep in range(reps):
        tic = time.time()
        lat = ev.measure_latencies(model, norm, policies, data["test"], pde, L, K, W_PROTECT)
        for n in policies:
            step_ms[n].append(lat[n]["step_ms"])
        log(f"  [seed {seed}] repetition {rep + 1}/{reps}: full cache {lat['Full KV Cache']['step_ms']:.2f} ms per step "
            f"({time.time() - tic:.0f}s)")
    full = np.asarray(step_ms["Full KV Cache"])
    out = {"budget": budget, "reps": reps, "policies": {}}
    for n in policies:
        ms = np.asarray(step_ms[n])
        speed = full / ms                                                  # per-repetition speed-up, Eq. 69
        out["policies"][n] = {"step_ms": [float(v) for v in ms], "speedup": [float(v) for v in speed],
                              "speedup_min": float(speed.min()), "speedup_median": float(np.median(speed)),
                              "speedup_max": float(speed.max())}
    return out


def build_table(R: Dict) -> str:
    seeds = sorted(R["seeds"], key=int)
    names = list(R["seeds"][seeds[0]]["policies"])
    rt = R["config"].get("runtime") or {}
    where = ("one CPU thread" if rt.get("device", "cpu") == "cpu"
             else f"{rt.get('gpu', rt['device'])}, {rt.get('amp', 'fp32')}")
    lines = [f"### Repeated latency measurement at r = 0.25 (single sequence, {where})\n",
             "Speed-up over the full KV cache (Eq. 69), median [min, max] over independent repetitions of the whole "
             "round-robin measurement; `step ms` is the median step time of the full cache in each repetition.\n",
             "| Policy | " + " | ".join(f"seed {s} ({R['seeds'][s]['reps']} repetitions)" for s in seeds) + " |",
             "|---|" + "---|" * len(seeds)]
    for n in names:
        cells = []
        for s in seeds:
            p = R["seeds"][s]["policies"].get(n)
            if p is None:
                cells.append("-")
            elif n == "Full KV Cache":
                cells.append("step ms: " + ", ".join(f"{v:.2f}" for v in p["step_ms"]))
            else:
                cells.append(f"{p['speedup_median']:.2f}x [{p['speedup_min']:.2f}, {p['speedup_max']:.2f}]")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--artifacts", default=os.path.join(ROOT, "artifacts"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    add_runtime_args(ap)
    args = ap.parse_args()
    tic = time.time()
    rt = runtime_from_args(args)
    log(f"[runtime] {rt.describe()}")
    R: Dict = {"seeds": {}, "config": {"ratio": R_MAIN, "L": L, "K": K, "torch": torch.__version__,
                                       "runtime": rt.describe()}}
    for seed in args.seeds:
        tag = "" if seed == 0 else f"_seed{seed}"
        R["seeds"][str(seed)] = time_seed(seed, tag, args.reps, args.artifacts, args.results, rt)
    R["wall_clock_seconds"] = time.time() - tic
    with open(os.path.join(args.results, "latency_repeats.json"), "w") as fh:
        json.dump(R, fh, indent=1)
    table = build_table(R)
    with open(os.path.join(args.results, "latency_repeats.md"), "w") as fh:
        fh.write(table)
    print("\n" + table)
    log(f"done in {time.time() - tic:.0f}s -> {os.path.join(args.results, 'latency_repeats.json')}")


if __name__ == "__main__":
    main()
