"""Experiment E (docs/tud_plan.md): do fingertip tactile images add to proprioception + F/T?

Needs data/grasp_stability/tactile_full (Kaggle notebook kaggle_tactile_frames) and the out-of-fold predictions of Experiment C
(outputs/tud/main/gru_{base,ft}_{cut}_r*.npy).

Usage:
    python scripts/eval_tactile.py check     # coverage and exclusions only, no outcome comparison
    python scripts/eval_tactile.py run       # features, models, bootstrap (refuses unless all 800 trials are there)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_poseit import pooled_matrix, within
from train_tud import FOLDS, fold_of

ROOT = Path("data/grasp_stability")
FRAMES = ROOT / "tactile_full"
OUT = Path("outputs/tud/tactile")
PRED = Path("outputs/tud/main")
FINGERS = ("index", "middle", "ring", "thumb")
CUTS = (0.20, 0.15)
REPS, MAX_AGE, SIDE, GRID = 5, 0.1, 64, 4


def frame_at(z, finger: str, x: float):
    """Newest frame at time x (s, relative to the lift stamp), grayscale SIDE x SIDE float, or None if missing / too old."""
    t = z[f"{finger}_t"]
    k = np.flatnonzero(t <= x + 1e-6)
    if not len(k) or x - t[k[-1]] > MAX_AGE:
        return None
    img = Image.fromarray(z[finger][k[-1]]).convert("L").resize((SIDE, SIDE), Image.BOX)
    return np.asarray(img, np.float32)


def features(z, start: float, cut: float):
    """68 values: per finger 4 x 4 grid of |frame(cut-off) - frame(lift stamp)| + global |frame(stamp) - frame(-0.5 s)|."""
    out = []
    for f in FINGERS:
        a, b, c = frame_at(z, f, start + cut), frame_at(z, f, 0.0), frame_at(z, f, -0.5)
        if a is None or b is None or c is None:
            return None
        g = np.abs(a - b).reshape(GRID, SIDE // GRID, GRID, SIDE // GRID).mean((1, 3)).ravel()
        out += [*g, np.abs(b - c).mean()]
    return np.array(out, np.float32)


def table(cut: float) -> pd.DataFrame:
    """Subset trials with features and both baseline logits (rep mean) at this cut-off; exclusions counted in `why`."""
    sub = pd.read_csv(ROOT / "tactile_subset.csv", dtype={"trial": str})
    meta = pd.read_csv(ROOT / "cache" / f"meta_{cut:.2f}.csv", dtype={"trial": str})
    for v in ("base", "ft"):
        P = [np.load(PRED / f"gru_{v}_{cut:.2f}_r{r}.npy") for r in range(REPS)]
        assert all((p[1] == meta.label.to_numpy()).all() for p in P)
        meta[v] = np.mean([p[0] for p in P], 0)
    meta = meta.set_index(["object", "trial"])
    rows, X = [], []
    for r in sub.itertuples():
        row = {"object": r.object, "trial": r.trial, "label": r.label, "why": ""}
        f = FRAMES / r.object / f"{r.trial}.npz"
        if (r.object, r.trial) not in meta.index:
            row["why"] = "not in Experiment C"
        elif not f.exists():
            row["why"] = "not downloaded"
        else:
            m = meta.loc[(r.object, r.trial)]
            x = features(np.load(f), float(m.start), cut)
            if x is None:
                row["why"] = "frame missing or too old"
            else:
                row |= {"base": m["base"], "ft": m["ft"]}
                X.append(x)
        rows.append(row)
    d = pd.DataFrame(rows)
    ok = d.why == ""
    d.loc[ok, [f"x{i}" for i in range(68)]] = np.stack(X) if X else np.zeros((0, 68))
    return d


def oof(X: np.ndarray, y: np.ndarray, obj: np.ndarray, rep: int) -> np.ndarray:
    fold, p = fold_of(obj, rep), np.zeros(len(y))
    for k in range(FOLDS):
        te = fold == k
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X[~te], y[~te])
        p[te] = m.decision_function(X[te])
    return p


def run(boot: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for cut in CUTS:
        d = table(cut)
        print(f"\ncut-off {cut:.2f} s: " + ", ".join(f"{k or 'usable'} {v}" for k, v in d.why.value_counts().items()))
        assert (d.why != "not downloaded").all(), "not all trials downloaded: finish the Kaggle run first"
        d = d[d.why == ""].reset_index(drop=True)
        y, obj = d.label.to_numpy(int), d.object.to_numpy(str)
        T = d[[f"x{i}" for i in range(68)]].to_numpy(float)
        rng = np.random.default_rng(0)
        Tshuf = T.copy()                                        # check: tactile features shuffled within object
        for o in np.unique(obj):
            i = np.flatnonzero(obj == o)
            Tshuf[i] = T[rng.permutation(i)]
        objs = np.unique(obj)
        W = np.random.default_rng(0).multinomial(len(objs), np.ones(len(objs)) / len(objs), boot)
        W = np.concatenate([np.ones((1, len(objs)), int), W])
        S = {}
        for base in ("ft", "base"):
            b = d[base].to_numpy(float)[:, None]
            for name, X in {base: b, f"{base}+tactile": np.hstack([b, T]), f"{base}+shuffled": np.hstack([b, Tshuf])}.items():
                A, w, C = np.zeros((REPS, len(objs))), np.zeros(len(objs)), 0
                for r in range(REPS):
                    p = oof(X, y, obj, r)
                    np.save(OUT / f"{name}_{cut:.2f}_r{r}.npy", np.stack([p, y]))
                    for o, (a, ww) in within(p, y, obj).items():
                        j = np.searchsorted(objs, o)
                        A[r, j], w[j] = a, ww
                    c, N = pooled_matrix(p, y, obj, objs)
                    C = C + c / REPS
                S["within", name] = (W * w * A.mean(0)).sum(1) / (W * w).sum(1)
                S["pooled", name] = np.einsum("bi,ij,bj->b", W, C, W, optimize=True) / np.einsum("bi,ij,bj->b", W, N, W, optimize=True)
        for me in ("within", "pooled"):
            for a, b in (("ft+tactile", "ft"), ("ft+shuffled", "ft"), ("base+tactile", "base"), ("base+shuffled", "base")):
                dd = S[me, a] - S[me, b]
                lo, hi = np.percentile(dd[1:], [2.5, 97.5])
                rows.append({"cut": cut, "metric": me, "a": a, "b": b, "n": len(y), "auroc_a": S[me, a][0], "auroc_b": S[me, b][0],
                             "diff": dd[0], "lo95": lo, "hi95": hi, "primary": cut == 0.20 and me == "within" and a == "ft+tactile"})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "scores.csv", index=False)
    print("\n" + t.round(4).to_string(index=False))


def check() -> None:
    for cut in CUTS:
        d = table(cut)
        print(f"cut-off {cut:.2f} s: " + ", ".join(f"{k or 'usable'} {v}" for k, v in d.why.value_counts().items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("check", "run"))
    ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args()
    check() if a.cmd == "check" else run(a.boot)
