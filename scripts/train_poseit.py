"""Experiment B (docs/poseit_plan.md): object-wise cross-validation of sensor variants on PoseIt.

Usage:
    python scripts/train_poseit.py run --workers 7                 # all variants x 10 repeats (resumable)
    python scripts/train_poseit.py run --variants tac_ft --shuffle # check: shuffled labels -> about 0.5
    (add --archive gelsight for confirmation plan C)
    python scripts/train_poseit.py eval                            # planned comparisons, bootstrap over objects
    python scripts/train_poseit.py run --model summary             # amendment B2: simple model, then eval --model summary

Out-of-fold predictions: outputs/poseit/<tag>/<variant>_r<repeat>.npy (one logit per trial).
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path("data/poseit")
VARIANTS = {"base": ("pre", ()), "ft": ("pre", ("ft",)), "tac": ("pre", ("tac",)), "tac_ft": ("pre", ("ft", "tac")),
            "tac_ft_shake": ("shake", ("ft", "tac")), "ft_shake": ("shake", ("ft",))}
FOLDS, D, H, HZ = 5, 16, 32, 10


class Tac(nn.Module):
    """Shared encoder per finger with taxel dropout."""

    def __init__(self):
        super().__init__()
        self.drop = nn.Dropout(0.2)
        self.net = nn.Sequential(nn.Linear(84, D), nn.ReLU())
        self.out = nn.Linear(2 * D, D)

    def forward(self, x):                                    # (B, T, 2, 84)
        return self.out(self.net(self.drop(x)).flatten(2))


class Model(nn.Module):
    def __init__(self, mods: tuple[str, ...]):
        super().__init__()
        dims = {"base": 8, "ft": 12}
        self.mods = ("base", *mods)
        self.enc = nn.ModuleDict({m: Tac() if m == "tac" else nn.Linear(dims[m], D) for m in self.mods})
        self.drop = nn.Dropout(0.3)
        self.gru = nn.GRU(D * len(self.mods), H, batch_first=True)
        self.head = nn.Linear(H, 1)

    def forward(self, x):
        z = torch.cat([torch.relu(self.enc[m](x[m])) for m in self.mods], -1)
        return self.head(self.drop(self.gru(self.drop(z))[0][:, -1]))[:, 0]


def load(end: str, mods: tuple[str, ...], archive: str = "weiss"):
    cache = ROOT / archive / "cache"
    meta = pd.read_csv(cache / f"{end}_meta.csv")
    return {m: torch.from_numpy(np.load(cache / f"{end}_{m}.npy").astype(np.float32)) for m in ("base", *mods)}, meta


def make_folds(meta: pd.DataFrame, seed: int) -> np.ndarray:
    """Random object folds, balanced by the number of hard failures. Depends on the seed only, not on the variant."""
    rng = np.random.default_rng(seed)
    fails = meta[meta.hard].groupby("object").y.apply(lambda s: int((s == 0).sum()))
    size = np.zeros((FOLDS, 2))
    fold = {}
    for o in rng.permutation(sorted(meta.object.unique())):
        k = min(range(FOLDS), key=lambda i: (size[i, 0], size[i, 1]))
        fold[o] = k
        size[k] += fails.get(o, 0), (meta.object == o).sum()
    return meta.object.map(fold).to_numpy()


def fit_predict(x, y, tr, va, te, mods, seed):
    torch.manual_seed(seed)
    x = dict(x)
    for m in ("base", "ft"):                                 # normalize with training trials only
        if m in x:
            a = x[m][tr].flatten(0, 1)
            x[m] = (x[m] - a.mean(0)) / (a.std(0) + 1e-6)
    net, bce = Model(mods), nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, state, wait = np.inf, None, 0
    for ep in range(60):
        net.train()
        for b in torch.randperm(len(tr)).split(64):
            i = tr[b]
            opt.zero_grad()
            bce(net({m: v[i] for m, v in x.items()}), y[i]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            loss = bce(net({m: v[va] for m, v in x.items()}), y[va]).item()
        if loss < best:
            best, wait, best_ep = loss, 0, ep + 1
            state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 10:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return net({m: v[te] for m, v in x.items()}).numpy(), best_ep


def run(job):
    variant, rep, out, shuffle, archive = job
    torch.set_num_threads(1)
    t0 = time.time()
    end, mods = VARIANTS[variant]
    x, meta = load(end, mods, archive)
    y = meta.y.to_numpy(np.float32)
    if shuffle:                                              # within object and phase label, keeps all base rates
        rng = np.random.default_rng(rep)
        for i in meta.groupby(["object", "hard"]).indices.values():
            y[i] = y[rng.permutation(i)]
    y = torch.from_numpy(y)
    fold, obj = make_folds(meta, rep), meta.object.to_numpy()
    both = [o for o, g in meta.groupby("object") if g.y.nunique() == 2]
    pred, eps = np.full(len(meta), np.nan, np.float32), []
    for k in range(FOLDS):
        rng = np.random.default_rng(1000 * rep + k)
        val = rng.choice([o for o in both if o not in set(obj[fold == k])], 4, replace=False)
        isv = np.isin(obj, val)
        te, va, tr = (torch.from_numpy(np.flatnonzero(s)) for s in (fold == k, isv, (fold != k) & ~isv))
        pred[te], e = fit_predict(x, y, tr, va, te, mods, 1000 * rep + k)
        eps.append(e)
    assert np.isfinite(pred).all()
    np.save(out / f"{variant}_r{rep}.npy", np.stack([pred, y.numpy()]))
    return variant, rep, eps, time.time() - t0


def summary(x: dict[str, torch.Tensor]) -> np.ndarray:
    """Window summaries for the simple model (plan amendment B2)."""
    out = [x["base"][:, -1].numpy()]
    if "ft" in x:                                            # per axis: mean, spread and change; mean vibration (std channels)
        f = x["ft"].numpy()
        a = f[:, :, :6]
        out += [a.mean(1), a.std(1), a[:, -HZ:].mean(1) - a[:, :HZ].mean(1), f[:, :, 6:].mean(1)]
    if "tac" in x:                                           # per finger: total pressure (log) and number of active taxels
        t = np.expm1(x["tac"].numpy() * 8)
        for a in (np.log1p(t.sum(3)), (t > 0).sum(3).astype(np.float32)):
            out += [a[:, :HZ].mean(1), a[:, -HZ:].mean(1), a[:, -HZ:].mean(1) - a[:, :HZ].mean(1), a.min(1), a.std(1)]
    return np.concatenate(out, 1)


def run_summary(job):
    """Logistic regression on window summaries, same folds as the GRU."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    variant, rep, out, _, archive = job
    t0 = time.time()
    end, mods = VARIANTS[variant]
    x, meta = load(end, mods, archive)
    X, y, fold = summary(x), meta.y.to_numpy(), make_folds(meta, rep)
    if end == "shake":                                       # control: before shaking + during shaking + change
        Xp = summary(load("pre", mods, archive)[0])
        X = np.concatenate([Xp, X[:, 8:], X[:, 8:] - Xp[:, 8:]], 1)
    pred = np.zeros(len(y), np.float32)
    for k in range(FOLDS):
        q = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(X[fold != k], y[fold != k])
        pred[fold == k] = q.decision_function(X[fold == k])
    np.save(out / f"{variant}_r{rep}.npy", np.stack([pred, y]))
    return variant, rep, [X.shape[1]], time.time() - t0


def conc(p, y):
    """(sum of concordant pairs, n1 * n0)"""
    a, b = p[y == 1][:, None], p[y == 0][None]
    return ((a > b) + 0.5 * (a == b)).sum(), a.size * b.size


def within(p, y, obj):
    """Per object: AUROC and weight n1 n0 / (n1 + n0)."""
    r = {}
    for o in np.unique(obj):
        i = obj == o
        c, n = conc(p[i], y[i])
        if n:
            r[o] = (c / n, n / i.sum())
    return r


def pooled_matrix(p, y, obj, objs):
    """Concordant and total pairs for every (object of the stable trial, object of the failed trial)."""
    C, N = np.zeros((len(objs),) * 2), np.zeros((len(objs),) * 2)
    for i, a in enumerate(objs):
        for j, b in enumerate(objs):
            u, v = p[(obj == a) & (y == 1)], p[(obj == b) & (y == 0)]
            N[i, j] = len(u) * len(v)
            C[i, j] = ((u[:, None] > v[None]) + 0.5 * (u[:, None] == v[None])).sum()
    return C, N


def evaluate(out: Path, boot: int, reps: int, archive: str = "weiss"):
    meta = pd.read_csv(ROOT / archive / "cache" / "pre_meta.csv")
    y, obj, hard = meta.y.to_numpy(), meta.object.to_numpy(), meta.hard.to_numpy()
    P = {v: [np.load(out / f"{v}_r{r}.npy")[0] for r in range(reps)] for v in VARIANTS if (out / f"{v}_r{reps - 1}.npy").exists()}
    objs = np.unique(obj)
    W = np.random.default_rng(0).multinomial(len(objs), np.ones(len(objs)) / len(objs), boot)   # object counts
    W = np.concatenate([np.ones((1, len(objs)), int), W])                                       # row 0 = full data
    subsets = {"hard": hard, "all": np.ones(len(y), bool)}
    if "tac_max" in meta:
        subsets["hard_live_pressure"] = hard & ~((meta.tac_max == 0) & (meta.force == 80)).to_numpy()
    rows, S, perobj = [], {}, {}
    for sn, s in subsets.items():
        for v, ps in P.items():
            A = np.full((len(ps), len(objs)), np.nan)
            w = np.zeros(len(objs))
            C = N = 0
            for r, p in enumerate(ps):
                for o, (a, ww) in within(p[s], y[s], obj[s]).items():
                    j = np.searchsorted(objs, o)
                    A[r, j], w[j] = a, ww
                c, N = pooled_matrix(p[s], y[s], obj[s], objs)
                C = C + c / len(ps)
            a = np.nan_to_num(A.mean(0))
            perobj[sn, v] = A.mean(0)
            S["within", sn, v] = (W * w * a).sum(1) / np.maximum((W * w).sum(1), 1e-9)
            S["pooled", sn, v] = np.einsum("bi,ij,bj->b", W, C, W) / np.maximum(np.einsum("bi,ij,bj->b", W, N, W), 1e-9)
            per_rep = [np.nansum(w * A[r]) / w.sum() for r in range(len(ps))]
            rows.append({"metric": "within", "subset": sn, "variant": v, "auroc": S["within", sn, v][0], "std_repeats": np.std(per_rep)})
            rows.append({"metric": "pooled", "subset": sn, "variant": v, "auroc": S["pooled", sn, v][0]})
    t = pd.DataFrame(rows)
    t.to_csv(out / "scores.csv", index=False)
    print(t.pivot_table(index="variant", columns=["metric", "subset"], values="auroc").round(3).to_string())
    print("\nstd over repeats (within, hard)\n" + t[(t.metric == "within") & (t.subset == "hard")].set_index("variant").std_repeats.round(3).to_string())
    pairs = [("ft", "base"), ("tac", "base"), ("tac_ft", "base"), ("tac_ft", "ft"), ("tac_ft", "tac"), ("ft", "tac"), ("tac_ft_shake", "tac_ft"), ("ft_shake", "ft")]
    res = []
    for (me, sn) in [(a, b) for b in subsets for a in ("within", "pooled")]:
        for a, b in pairs:
            if a in P and b in P:
                d = S[me, sn, a] - S[me, sn, b]
                q = np.percentile(d[1:], [1.25, 2.5, 97.5, 98.75])
                res.append({"metric": me, "subset": sn, "a": a, "b": b, "diff": d[0], "lo95": q[1], "hi95": q[2], "lo97.5": q[0],
                            "hi97.5": q[3], "primary": me == "within" and sn == "hard" and b == "base" and a in ("ft", "tac")})
    res = pd.DataFrame(res)
    res.to_csv(out / "bootstrap.csv", index=False)
    print("\npaired bootstrap over objects\n" + res.round(3).to_string(index=False))
    pd.DataFrame({v: perobj["hard", v] for v in P}, index=objs).dropna().to_csv(out / "per_object.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "eval"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--model", choices=["gru", "summary"], default="gru", help="summary: plan amendment B2")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--archive", choices=["weiss", "gelsight"], default="weiss", help="gelsight: confirmation plan C, no pressure")
    ap.add_argument("--out", type=Path, default=Path("outputs/poseit"))
    a = ap.parse_args()
    if a.archive == "gelsight":
        a.out = a.out / "gelsight"
        a.variants = [v for v in a.variants if "tac" not in v]
    assert not (a.shuffle and a.model == "summary")
    out = a.out / ("shuffled" if a.shuffle else "main" if a.model == "gru" else "summary")
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "eval":
        return evaluate(out, a.boot, a.repeats, a.archive)
    jobs = [(v, r, out, a.shuffle, a.archive) for r in range(a.repeats) for v in a.variants if not (out / f"{v}_r{r}.npy").exists()]
    with Pool(a.workers) as pool:
        for n, (v, r, e, s) in enumerate(pool.imap_unordered(run if a.model == "gru" else run_summary, jobs), 1):
            print(f"{n}/{len(jobs)} {v} r{r} best epochs {e} {s:.0f} s", flush=True)


if __name__ == "__main__":
    main()
