"""Run a set of variants x seeds sequentially (skips runs whose metrics.json exists), then summarize.

Usage:
    python scripts/run_ablation.py --cache data/sim_a/v1/cache                       # MAIN variants, 3 seeds
    python scripts/run_ablation.py --cache ... --variants proprio tactile imu --seeds 0
    python scripts/run_ablation.py --summary-only
Extra args after `--` go to train.py, e.g. `-- --threads 6`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dexsense import variants


def summarize(root: Path) -> pd.DataFrame:
    rows = []
    for f in root.glob("*/cut*/seed*/metrics.json"):
        r = json.loads(f.read_text())
        rows.append({"variant": r["variant"], "cutoff": r["cutoff"], "seed": r["seed"],
                     **{f"test_{k}": r["test"][k] for k in ("auroc", "acc", "bal_acc")}})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    g = df.groupby(["variant", "cutoff"])
    out = g.agg(n=("seed", "count"), **{f"{m}_mean": (f"test_{m}", "mean") for m in ("auroc", "acc", "bal_acc")},
                **{f"{m}_std": (f"test_{m}", "std") for m in ("auroc", "acc")}).reset_index()
    order = {v: i for i, v in enumerate(variants.MAIN + [v for v in variants.VARIANTS if v not in variants.MAIN])}
    return out.sort_values(["cutoff", "variant"], key=lambda s: s.map(order) if s.name == "variant" else s)


def main() -> None:
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[: argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--variants", nargs="+", default=variants.MAIN)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--cutoff", type=float, default=0.0)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--out", type=Path, default=Path("outputs/runs"))
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args(argv)
    root = a.out / a.tag
    if not a.summary_only:
        for v in a.variants:
            for s in a.seeds:
                if (root / v / f"cut{a.cutoff:.2f}" / f"seed{s}" / "metrics.json").exists():
                    continue
                cmd = [sys.executable, "scripts/train.py", "--cache", str(a.cache), "--variant", v, "--seed", str(s),
                       "--cutoff", str(a.cutoff), "--tag", a.tag, "--out", str(a.out), *extra]
                print(">>", " ".join(cmd), flush=True)
                subprocess.run(cmd, check=True)
    df = summarize(root)
    if len(df):
        root.mkdir(parents=True, exist_ok=True)
        df.to_csv(root / "summary.csv", index=False)
        with pd.option_context("display.width", 140, "display.float_format", "{:.3f}".format):
            print(df.to_string(index=False))


if __name__ == "__main__":
    main()
