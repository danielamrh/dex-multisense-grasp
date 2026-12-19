"""Experiment F (docs/regrasp_plan.md): success rate of regrasp policies driven by the trained predictors.

Needs data/sim_a/retry (scripts/generate_retry.py, build_cache.py --test-only --no-cam, add_ft.py).

Usage:
    python scripts/regrasp_eval.py                      # predictions (cached), policies, bootstrap, plot
    python scripts/regrasp_eval.py --smart              # Experiment F2: smart regrasp (data/sim_a/retry_smart)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from compare_variants import auroc, predict_run

ROOT = Path("data/sim_a/retry")
RUNS = Path("outputs/runs/v1")
OUT = Path("outputs/regrasp")
PRED = OUT / "pred"                    # predictions are the same for F and F2
SMART = Path("data/sim_a/retry_smart")
VARIANTS = ("proprio_reg", "ft_reg")
CUTS = (0.15, 0.20)
BUDGETS = np.round(np.arange(0, 1.0001, 0.05), 2)


def scores(cut: float) -> dict[str, np.ndarray]:
    """Seed-mean predicted probability of a stable grasp, in cache order."""
    out, y = {}, None
    for v in VARIANTS:
        ps = []
        for run in sorted((RUNS / v / f"cut{cut:.2f}").glob("seed*")):
            f = PRED / f"{v}_{cut:.2f}_{run.name}.npz"
            if not f.exists():
                m = json.loads((run / "metrics.json").read_text())
                p, yy = predict_run(run, m, ROOT / "cache")
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez(f, p=p, y=yy)
            z = np.load(f)
            ps.append(z["p"])
            assert y is None or (y == z["y"]).all()
            y = z["y"].astype(int)
        assert len(ps) == 3, (v, cut, len(ps))
        out[v] = np.mean(ps, 0)
    out["y"] = y
    return out


def outcome(first: np.ndarray, again: np.ndarray, order: np.ndarray, b: float) -> np.ndarray:
    """Per-episode success when the first round(b * n) episodes of `order` regrasp."""
    k = int(round(b * len(first)))
    res = first.copy()
    res[order[:k]] = again[order[:k]]
    return res


def policies(s: dict, first: np.ndarray, again: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Order in which episodes are chosen for a regrasp (most likely failures first)."""
    n = len(first)
    tie = rng.random(n) * 1e-9                                 # random tie-break
    return {**{v: np.argsort(s[v] + tie) for v in VARIANTS},
            "random": rng.permutation(n),
            # perfect choice: failures first, among them those whose regrasp works
            "perfect": np.lexsort((-again + tie, first))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--threads", type=int, default=7)
    ap.add_argument("--smart", action="store_true")
    a = ap.parse_args()
    global OUT
    torch.set_num_threads(a.threads)
    if a.smart:
        OUT = Path("outputs/regrasp_smart")
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(ROOT / "cache" / "meta.csv")
    idx = pd.read_csv(ROOT / "index.csv").set_index("episode").loc[meta.episode]
    first = idx.label.to_numpy()
    if a.smart:
        import json
        sm = pd.DataFrame([json.loads(p.read_text()) for p in SMART.glob("ep_*.json")]).set_index("episode").loc[meta.episode]
        assert (sm.label.to_numpy() == first).all() and np.allclose(sm.rise, idx.rise, atol=1e-12), "first grasps differ"
    print(f"{len(first)} episodes, success without regrasp {first.mean():.3f}")
    curves, rows = [], []
    for cut in CUTS:
        s = scores(cut)
        assert (s["y"] == first).all(), "cache labels differ from index.csv"
        rand = idx[f"retry_label_{cut:.2f}"].to_numpy()
        again = sm[f"retry_label_{cut:.2f}"].to_numpy().astype(int) if a.smart else rand
        if a.smart:
            felt = sm[f"retry_felt_{cut:.2f}"].to_numpy().astype(bool)
            for f0 in (0, 1):
                for fe in (False, True):
                    k = (first == f0) & (felt == fe)
                    rows.append({"cut": cut, "comparison": f"smart regrasp success, first={f0}, felt={fe}", "value": again[k].mean(),
                                 "regrasp_share": k.mean()})
        print(f"\ncut-off {cut:.2f} s: AUROC " + ", ".join(f"{v} {auroc(s[v], first):.4f}" for v in VARIANTS)
              + f"; regrasp success {again.mean():.3f} (after a first failure {again[first == 0].mean():.3f}, "
              f"after a first success {again[first == 1].mean():.3f})")
        order = policies(s, first, again, np.random.default_rng(0))
        for p, o in order.items():
            for b in BUDGETS:
                bb = min(b, (first == 0).mean()) if p == "perfect" else b     # never regrasp a success
                curves.append({"cut": cut, "policy": p, "budget": b, "success": outcome(first, again, o, bb).mean()})
        curves.append({"cut": cut, "policy": "always", "budget": 1.0, "success": again.mean()})
        for v in VARIANTS:                                     # threshold policy
            r = np.where(s[v] < 0.5, again, first)
            rows.append({"cut": cut, "comparison": f"threshold 0.5: {v}", "value": r.mean(), "regrasp_share": (s[v] < 0.5).mean()})
        # paired bootstrap over episodes: ranks are recomputed inside every resample
        rng = np.random.default_rng(1)
        for b in (0.2, 0.3, 0.4, 0.5):
            full = outcome(first, again, order["ft_reg"], b).mean() - outcome(first, again, order["proprio_reg"], b).mean()
            d = np.empty(a.boot)
            for k in range(a.boot):
                i = rng.integers(0, len(first), len(first))
                f, g = first[i], again[i]
                tie = rng.random(len(i)) * 1e-9
                d[k] = (outcome(f, g, np.argsort(s["ft_reg"][i] + tie), b).mean()
                        - outcome(f, g, np.argsort(s["proprio_reg"][i] + tie), b).mean())
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"cut": cut, "comparison": f"ft_reg - proprio_reg, b = {b}", "value": full, "lo95": lo, "hi95": hi,
                         "primary": cut == 0.15 and b == 0.4})
        if a.smart:                                            # smart - random regrasp, same proprio_reg policy
            for b in (0.2, 0.3, 0.4, 0.5, 0.6):
                full = outcome(first, again, order["proprio_reg"], b).mean() - outcome(first, rand, order["proprio_reg"], b).mean()
                d = np.empty(a.boot)
                for k in range(a.boot):
                    i = rng.integers(0, len(first), len(first))
                    o = np.argsort(s["proprio_reg"][i] + rng.random(len(i)) * 1e-9)
                    d[k] = outcome(first[i], again[i], o, b).mean() - outcome(first[i], rand[i], o, b).mean()
                lo, hi = np.percentile(d, [2.5, 97.5])
                rows.append({"cut": cut, "comparison": f"smart - random regrasp (proprio_reg), b = {b}", "value": full,
                             "lo95": lo, "hi95": hi, "primary": cut == 0.15 and b == 0.4})
    c = pd.DataFrame(curves)
    c.to_csv(OUT / "curves.csv", index=False)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "results.csv", index=False)
    print("\nsuccess rate by share of regrasps\n" + c[c.budget.isin([0, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0])]
          .pivot_table(index=["cut", "budget"], columns="policy", values="success").round(3).to_string())
    print("\n" + r.round(4).to_string(index=False))
    plot(c)


def plot(c: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    style = {"perfect": ("#888888", "--", "perfect choice"), "ft_reg": ("#c2410c", "-", "proprio + wrist F/T"),
             "proprio_reg": ("#1d4ed8", "-", "proprio"), "random": ("#aaaaaa", ":", "random choice")}
    for ax, cut in zip(axs, CUTS):
        for p, (col, ls, lab) in style.items():
            d = c[(c.cut == cut) & (c.policy == p)]
            ax.plot(d.budget * 100, d.success * 100, color=col, ls=ls, label=lab)
        ax.set_title(f"regrasp decided {cut:.2f} s after lift start")
        ax.set_xlabel("grasps aborted and regrasped (%)")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("successful grasps (%)")
    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "regrasp_curves.png", dpi=150)


if __name__ == "__main__":
    main()
