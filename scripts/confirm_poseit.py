"""Secondary analyses of confirmation plan C (docs/poseit_plan.md): transfer weiss -> gelsight, both archives combined.

Needs finished runs: train_poseit.py run --model summary, for both archives.
Usage: python scripts/confirm_poseit.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import train_poseit as T
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPS, BOOT, V = 10, 5000, ("base", "ft")
OUT = {"weiss": Path("outputs/poseit/summary"), "gelsight": Path("outputs/poseit/gelsight/summary")}


def per_object(preds, meta, sub, objs):
    """Mean within-object AUROC over repeats and weight, per object (0 weight where undefined)."""
    y, o = meta.y.to_numpy()[sub], meta.object.to_numpy()[sub]
    a, w = np.zeros(len(objs)), np.zeros(len(objs))
    for p in preds:
        for k, (s, ww) in T.within(p[sub], y, o).items():
            a[np.searchsorted(objs, k)] += s / len(preds)
            w[np.searchsorted(objs, k)] = ww
    return a, w


def report(name, parts, objs, W):
    """parts: list of {variant: (a, w)}, several archives share one object resampling."""
    s = {v: sum((W * p[v][1] * p[v][0]).sum(1) for p in parts) / np.maximum(sum((W * p[v][1]).sum(1) for p in parts), 1e-9) for v in V}
    d = s["ft"] - s["base"]
    lo, hi = np.percentile(d[1:], [2.5, 97.5])
    print(f"{name:32s} base {s['base'][0]:.3f}  ft {s['ft'][0]:.3f}  diff {d[0]:+.3f}  95 % CI [{lo:+.3f}, {hi:+.3f}]")


def main():
    data = {a: {v: T.load("pre", T.VARIANTS[v][1], a) for v in V} for a in OUT}
    meta = {a: data[a]["base"][1] for a in OUT}
    objs = np.unique(np.concatenate([m.object for m in meta.values()]))
    W = np.random.default_rng(0).multinomial(len(objs), np.ones(len(objs)) / len(objs), BOOT)
    W = np.concatenate([np.ones((1, len(objs)), int), W])
    g, w = meta["gelsight"], meta["weiss"]
    transfer = {v: np.zeros(len(g)) for v in V}              # leave-one-object-out is deterministic, no repeats needed
    for v in V:
        Xw, Xg = T.summary(data["weiss"][v][0]), T.summary(data["gelsight"][v][0])
        for o in g.object.unique():
            tr = (w.object != o).to_numpy()
            q = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(Xw[tr], w.y[tr])
            transfer[v][g.object == o] = q.decision_function(Xg[g.object == o])
    cv = {a: {v: [np.load(OUT[a] / f"{v}_r{r}.npy")[0] for r in range(REPS)] for v in V} for a in OUT}
    for sn in ("hard", "all"):
        sub = {a: meta[a].hard.to_numpy() if sn == "hard" else np.ones(len(meta[a]), bool) for a in OUT}
        part = {a: {v: per_object(cv[a][v], meta[a], sub[a], objs) for v in V} for a in OUT}
        report(f"{sn}: weiss CV (old)", [part["weiss"]], objs, W)
        report(f"{sn}: gelsight CV (new)", [part["gelsight"]], objs, W)
        report(f"{sn}: both combined", list(part.values()), objs, W)
        report(f"{sn}: train weiss, test gelsight", [{v: per_object([transfer[v]], g, sub["gelsight"], objs) for v in V}], objs, W)


if __name__ == "__main__":
    main()
