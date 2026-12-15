"""Compare variants across run folders: seed-mean AUROC tables + paired bootstrap over test episodes.

Usage:
    python scripts/compare_variants.py --cache data/sim_a/v1/cache \
        --roots outputs/runs/v1 outputs/kaggle/version3/runs/v2cam --out outputs/compare_v2cam

    python scripts/compare_variants.py --cache data/sim_a/test2/cache --fresh --roots ... --out outputs/compare_test2
`--fresh`: the cache holds new test episodes (all in split "test"), AUROCs come from the predictions only.

Test predictions are recomputed from model.pt (and checked against metrics.json), then cached in <out>/pred.
Bootstrap: episodes are resampled, AUROC is averaged over seeds, the same resamples are used for all variants.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from torch.utils.data import DataLoader

import train as T
from dexsense.models.fusion import FusionModel

PAIRS = [("vision", "proprio"), ("tactile", "proprio"), ("tactile_reg", "proprio"), ("tactile_reg", "proprio_reg"), ("proprio_reg", "proprio"), ("imu", "proprio"),
         ("tactile_imu", "proprio"), ("vision_imu", "proprio"), ("vision_tactile", "proprio"), ("all", "proprio"),
         ("ft_reg", "proprio_reg"), ("tactile_ft_reg", "proprio_reg"), ("tactile_ft_reg", "tactile_reg"),
         ("ft_reg", "tactile_reg"), ("privileged", "ft_reg"), ("privileged", "tactile_ft_reg"),
         ("proprio_nt_reg", "proprio_reg"), ("tactile_nt_reg", "proprio_nt_reg"), ("ft_nt_reg", "proprio_nt_reg"),
         ("tactile_ft_nt_reg", "proprio_nt_reg"), ("tactile_ft_nt_reg", "ft_nt_reg"),
         ("vision", "tactile"), ("vision", "tactile_reg"), ("vision_tactile", "vision"), ("vision_tactile", "tactile"),
         ("all", "vision"), ("all", "tactile_imu"), ("privileged", "vision"), ("privileged", "all")]


def auroc(p, y):
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


def predict_run(run: Path, m: dict, cache: Path):
    ck = torch.load(run / "model.pt", map_location="cpu", weights_only=False); v = ck["variant"]
    a = argparse.Namespace(cache=cache, cutoff=m["cutoff"], window=m["window"], no_noise=not m["noise"], seed=m["seed"])
    ds = T.make_ds(a, v, "test", False); ds.set_stats(ck["stats"])
    model = FusionModel(v["modalities"], proprio_dim=56 if v["proprio_targets"] else 36,
                        tactile_channels=v["tactile_channels"], modality_dropout=v["modality_dropout"],
                        tactile=v.get("tactile"), vision_index=ds.vision_index)
    model.load_state_dict(ck["model"])
    return T.predict(model, DataLoader(ds, batch_size=64))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--roots", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fresh", action="store_true", help="cache with new test episodes, not the training cache")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=7)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    (a.out / "pred").mkdir(parents=True, exist_ok=True)
    P, rows, y = {}, [], None
    for root in a.roots:
        for f in sorted(root.glob("*/cut*/seed*/metrics.json")):
            m = json.loads(f.read_text()); k = (m["variant"], m["cutoff"], m["seed"])
            assert k not in P, f"duplicate run {k} in {root}"
            pf = a.out / "pred" / f"{root.name}_{k[0]}_{k[1]:.2f}_{k[2]}.npz"
            if not pf.exists():
                p, yy = predict_run(f.parent, m, a.cache); np.savez(pf, p=p, y=yy)
            z = np.load(pf); P[k] = z["p"]; y = z["y"].astype(int)
            score = auroc(P[k], y)
            assert a.fresh or abs(score - m["test"]["auroc"]) < 2e-3, (k, score, m["test"]["auroc"])
            rows.append({"variant": k[0], "cutoff": k[1], "seed": k[2], "test": score,
                         "val": m["val"]["auroc"], "best_epoch": m["best_epoch"]})
    d = pd.DataFrame(rows); d.to_csv(a.out / "runs.csv", index=False)
    for c in ("test", "val", "best_epoch"):
        print(f"\n{c} (seed mean)\n" + d.pivot_table(index="variant", columns="cutoff", values=c).round(3).to_string())
    print("\ntest std\n" + d.pivot_table(index="variant", columns="cutoff", values="test", aggfunc="std").round(3).to_string())
    rng = np.random.default_rng(0); I = rng.integers(0, len(y), (a.boot, len(y))); res = []
    for c in sorted(d.cutoff.unique()):
        seeds = {v: sorted(g.seed) for v, g in d[d.cutoff == c].groupby("variant")}
        mean = lambda v, i: np.mean([auroc(P[v, c, s][i], y[i]) for s in seeds[v]])
        B = {v: np.array([mean(v, i) for i in I]) for v in {x for p in PAIRS for x in p} if v in seeds}
        for u, v in PAIRS:
            if u in B and v in B:
                lo, hi = np.percentile(B[u] - B[v], [2.5, 97.5])
                lo2, hi2 = np.percentile(B[u] - B[v], [1.25, 98.75])      # Bonferroni for 2 primary comparisons
                full = np.arange(len(y))
                res.append({"cutoff": c, "a": u, "b": v, "diff": mean(u, full) - mean(v, full), "lo": lo, "hi": hi,
                            "sig": "*" if lo > 0 or hi < 0 else "", "lo97.5": lo2, "hi97.5": hi2})
    r = pd.DataFrame(res); r.to_csv(a.out / "bootstrap.csv", index=False)
    print("\npaired bootstrap a - b, 95 % CI\n" + r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
