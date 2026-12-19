"""Experiment F3 (docs/regrasp_plan.md): squeeze without letting go vs. regrasp, driven by the trained predictors.

Needs data/sim_a/retry (F), data/sim_a/retry_smart (F2), data/sim_a/retry_squeeze (F3) and the cached predictions
of scripts/regrasp_eval.py (outputs/regrasp/pred).

Usage:
    python scripts/react_eval.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from regrasp_eval import BUDGETS, CUTS, ROOT, outcome, scores

OUT = Path("outputs/react")


def load_json(folder: Path, episodes) -> pd.DataFrame:
    return pd.DataFrame([json.loads(p.read_text()) for p in folder.glob("ep_*.json")]).set_index("episode").loc[episodes]


def boot_diff(fn, n: int, B: int, rng) -> tuple[float, float, float]:
    """fn(index array) -> difference; full-sample value and 95 % percentile CI over episode resamples."""
    full = fn(np.arange(n))
    d = np.array([fn(rng.integers(0, n, n)) for _ in range(B)])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return full, lo, hi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(ROOT / "cache" / "meta.csv")
    idx = pd.read_csv(ROOT / "index.csv").set_index("episode").loc[meta.episode]
    sm = load_json(Path("data/sim_a/retry_smart"), meta.episode)
    sq = load_json(Path("data/sim_a/retry_squeeze"), meta.episode)
    first = idx.label.to_numpy()
    for o in (sm, sq):
        assert (o.label.to_numpy() == first).all() and np.allclose(o.rise, idx.rise, atol=1e-12), "first grasps differ"
    n = len(first)
    curves, rows, grid = [], [], []
    for cut in CUTS:
        s = scores(cut)
        R = {"random regrasp": idx[f"retry_label_{cut:.2f}"].to_numpy(),
             "smart regrasp": sm[f"retry_label_{cut:.2f}"].to_numpy().astype(int),
             "squeeze": sq[f"squeeze_label_{cut:.2f}"].to_numpy().astype(int)}
        z = R["squeeze"]
        print(f"\ncut-off {cut:.2f} s: squeeze rescues {z[first == 0].mean():.3f} of failures, keeps {z[first == 1].mean():.3f} "
              f"of successes; always squeeze {z.mean():.3f}")
        rng = np.random.default_rng(0)
        tie = rng.random(n) * 1e-9
        order = {v: np.argsort(s[v] + tie) for v in ("proprio_reg", "ft_reg")}
        order["random"] = rng.permutation(n)
        for name, again in R.items():
            for p, o in order.items():
                for b in BUDGETS:
                    curves.append({"cut": cut, "reaction": name, "policy": p, "budget": b, "success": outcome(first, again, o, b).mean()})
            perfect = np.lexsort((-again + tie, first))
            for b in BUDGETS:
                curves.append({"cut": cut, "reaction": name, "policy": "perfect", "budget": b,
                               "success": outcome(first, again, perfect, min(b, (first == 0).mean())).mean()})

        def ranked(v, i):                         # ranks recomputed inside the resample
            return np.argsort(s[v][i] + rng.random(len(i)) * 1e-9)

        brng = np.random.default_rng(1)
        r1 = boot_diff(lambda i: (outcome(first[i], z[i], o := ranked("proprio_reg", i), 0.4).mean()
                                  - outcome(first[i], R["smart regrasp"][i], o, 0.4).mean()), n, a.boot, brng)
        r2 = boot_diff(lambda i: outcome(first[i], z[i], ranked("proprio_reg", i), 0.4).mean() - z[i].mean(), n, a.boot, brng)
        rows += [{"cut": cut, "comparison": "squeeze - smart regrasp (proprio_reg, b = 0.4)", "value": r1[0], "lo95": r1[1], "hi95": r1[2],
                  "primary": cut == 0.15},
                 {"cut": cut, "comparison": "squeeze with predictor (proprio_reg, b = 0.4) - always squeeze", "value": r2[0],
                  "lo95": r2[1], "hi95": r2[2], "primary": cut == 0.15}]
        for b in (0.2, 0.4, 0.6):
            r3 = boot_diff(lambda i: outcome(first[i], z[i], ranked("ft_reg", i), b).mean()
                           - outcome(first[i], z[i], ranked("proprio_reg", i), b).mean(), n, a.boot, brng)
            rows.append({"cut": cut, "comparison": f"squeeze: ft_reg - proprio_reg, b = {b}", "value": r3[0], "lo95": r3[1], "hi95": r3[2],
                         "primary": False})
        # exploration: the lowest-ranked share b1 regrasps (smart), the next share b2 squeezes
        o = order["proprio_reg"]
        for b1 in np.round(np.arange(0, 0.41, 0.05), 2):
            for b2 in np.round(np.arange(0, 1.0001 - b1, 0.1), 2):
                k1, k2 = int(round(b1 * n)), int(round(b2 * n))
                res = first.copy()
                res[o[k1:k1 + k2]] = z[o[k1:k1 + k2]]
                res[o[:k1]] = R["smart regrasp"][o[:k1]]
                grid.append({"cut": cut, "b_regrasp": b1, "b_squeeze": b2, "success": res.mean()})
    c, r, g = pd.DataFrame(curves), pd.DataFrame(rows), pd.DataFrame(grid)
    c.to_csv(OUT / "curves.csv", index=False)
    r.to_csv(OUT / "results.csv", index=False)
    g.to_csv(OUT / "combined_grid.csv", index=False)
    show = c[(c.policy == "proprio_reg") & c.budget.isin([0, 0.2, 0.4, 0.6, 0.8, 1.0])]
    print("\nsuccess rate, proprio_reg policy\n" + show.pivot_table(index=["cut", "budget"], columns="reaction", values="success").round(3).to_string())
    print("\n" + r.round(4).to_string(index=False))
    best = g.loc[g.groupby("cut").success.idxmax()]
    print("\nbest combined policy (exploration)\n" + best.round(3).to_string(index=False))
    plot(c)


def plot(c: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = c[(c.cut == 0.15) & (c.policy == "proprio_reg")]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, col in (("random regrasp", "#9ca3af"), ("smart regrasp", "#1d4ed8"), ("squeeze", "#c2410c")):
        e = d[d.reaction == name]
        ax.plot(e.budget * 100, e.success * 100, color=col, label=name)
    ax.axhline(d[(d.reaction == "squeeze") & (d.budget == 1.0)].success.iloc[0] * 100, color="#c2410c", ls=":", lw=1,
               label="squeeze always")
    ax.set_xlabel("grasps with a reaction, chosen by the proprio predictor (%)")
    ax.set_ylabel("successful grasps (%)")
    ax.set_title("reaction 0.15 s after lift start")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "react_curves.png", dpi=150)


if __name__ == "__main__":
    main()
