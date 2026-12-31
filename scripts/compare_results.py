#!/usr/bin/env python
"""Compare two result files written by the experiment scripts.

    python scripts/compare_results.py results/hypotheses.json results/rerun_seed0/hypotheses.json

Every numeric value is compared except wall-clock fields (latency, throughput,
speed-up, training and run time), which are never reproducible.  On the machine
that produced RESULTS.md a second run reproduces all other values exactly; on
other hardware or library versions small floating-point differences are
expected, so the largest relative differences are listed.  The exit status is 1
if a value differs by more than ``--rtol``.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from typing import List, Tuple

TIMING_WORDS = ("seconds", "throughput", "speedup")


def is_timing(path: str) -> bool:
    leaf = re.sub(r"\[\d+\]$", "", path.split("/")[-1]).lower()
    return (leaf.endswith("_ms") or leaf.endswith("ms_std") or any(w in leaf for w in TIMING_WORDS)
            or "/latency/" in path.lower())


def compare(a, b, path: str, diffs: List[Tuple[str, str, float]], stats: dict) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                diffs.append((f"{path}/{key}", "present in only one file", math.inf))
            else:
                compare(a[key], b[key], f"{path}/{key}", diffs, stats)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append((path, f"list length {len(a)} vs {len(b)}", math.inf))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f"{path}[{i}]", diffs, stats)
    elif isinstance(a, bool) or isinstance(b, bool) or not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        if a != b:
            diffs.append((path, f"{str(a)[:50]!r} vs {str(b)[:50]!r}", math.inf))
    elif is_timing(path):
        stats["timing"] += 1
    else:
        stats["numeric"] += 1
        both_nan = isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)
        if both_nan or a == b:
            stats["equal"] += 1
        else:
            diffs.append((path, f"{a!r} vs {b!r}", abs(a - b) / max(abs(a), abs(b), 1e-12)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file_a")
    ap.add_argument("file_b")
    ap.add_argument("--rtol", type=float, default=0.0, help="relative tolerance for the exit status (default: exact)")
    ap.add_argument("--show", type=int, default=15, help="number of largest differences to list")
    args = ap.parse_args()
    with open(args.file_a) as fa, open(args.file_b) as fb:
        a, b = json.load(fa), json.load(fb)
    diffs: List[Tuple[str, str, float]] = []
    stats = {"numeric": 0, "equal": 0, "timing": 0}
    compare(a, b, "", diffs, stats)
    diffs.sort(key=lambda d: -d[2])
    worst = max((d[2] for d in diffs), default=0.0)
    print(f"non-timing numeric values compared: {stats['numeric']}")
    print(f"  exactly equal: {stats['equal']}")
    print(f"  different:     {len(diffs)} (largest relative difference {worst:.3g})")
    print(f"wall-clock values skipped: {stats['timing']}")
    for path, msg, rel in diffs[: args.show]:
        print(f"  {rel:9.3g}  {path}: {msg}")
    raise SystemExit(1 if any(d[2] > args.rtol for d in diffs) else 0)


if __name__ == "__main__":
    main()
