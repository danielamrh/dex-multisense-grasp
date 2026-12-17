"""Experiment C (docs/tud_plan.md): does wrist F/T help in the first moments of a real lift?

Usage:
    python scripts/train_tud.py build
    python scripts/train_tud.py run --variants base --cuts 0.2               # both models; picks the primary model
    python scripts/train_tud.py run                                          # everything (resumable)
    python scripts/train_tud.py run --variants ft --cuts 0.2 --shuffle       # check: about 0.5
    python scripts/train_tud.py eval --model gru|simple [--shuffle]
    python scripts/train_tud.py run --variants ft_before ft_after --cuts 0.2 0.15   # exploration D, then: split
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
from train_poseit import pooled_matrix, within

from dexsense.datasets.tud import CUTS, HZ, build

ROOT = Path("data/grasp_stability")
OUT = Path("outputs/tud")
FOLDS, REPS, D, H = 5, 5, 32, 64
MODS = {"base": ("base",), "ft": ("base", "ft")}
SPLIT = {"ft_before": ("base", "ft"), "ft_after": ("base", "ft")}       # exploration D: F/T split at the lift stamp


class Model(nn.Module):
    def __init__(self, dims: dict[str, int]):
        super().__init__()
        self.enc = nn.ModuleDict({m: nn.Linear(n, D) for m, n in dims.items()})
        self.drop = nn.Dropout(0.3)
        self.gru = nn.GRU(D * len(dims), H, batch_first=True)
        self.head = nn.Linear(H, 1)

    def forward(self, x):
        z = torch.cat([torch.relu(e(x[m])) for m, e in self.enc.items()], -1)
        return self.head(self.drop(self.gru(self.drop(z))[0][:, -1]))[:, 0]


def load(variant: str, cut: float):
    c = ROOT / "cache"
    x, meta = {m: np.load(c / f"{m}_{cut:.2f}.npy") for m in (MODS | SPLIT)[variant]}, pd.read_csv(c / f"meta_{cut:.2f}.csv")
    if variant in SPLIT:
        x["ft"] = split_ft(x["ft"], meta.start.to_numpy() + cut, variant)
    return x, meta


def split_ft(ft: np.ndarray, end: np.ndarray, part: str) -> np.ndarray:
    """Split at the lift stamp. end: time of the last grid step after the stamp (s), per trial."""
    t = end[:, None] - np.arange(ft.shape[1] - 1, -1, -1) / HZ
    last = (t <= 0).sum(1) - 1                               # last step before the stamp
    assert (last >= 0).all()
    ref = ft[np.arange(len(ft)), last][:, None]
    before = np.where((t <= 0)[..., None], ft, ref)
    return before if part == "ft_before" else ft - before


def fold_of(objects: np.ndarray, rep: int) -> np.ndarray:
    """Object folds from the full object table: the same for all variants, cut-offs and models."""
    ref = pd.read_csv(ROOT / "dataset.csv")
    rng, size, fold = np.random.default_rng(rep), np.zeros(FOLDS), {}
    n = ref.set_index("object_name").num_trials
    for o in rng.permutation(sorted(ref.object_name)):
        k = int(size.argmin())
        fold[o], size[k] = k, size[k] + n[o]
    return np.array([fold[o] for o in objects])


def fit_gru(x, y, tr, va, te, seed):
    torch.manual_seed(seed)
    z = {}
    for m, v in x.items():                                   # normalize with training trials only
        a = v[tr].reshape(-1, v.shape[-1])
        z[m] = torch.from_numpy((v - a.mean(0)) / (a.std(0) + 1e-6))
    net, bce = Model({m: v.shape[-1] for m, v in x.items()}), nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    tr, va, te = map(torch.from_numpy, (tr, va, te))
    best, wait = np.inf, 0
    for ep in range(40):
        net.train()
        for b in torch.randperm(len(tr)).split(128):
            i = tr[b]
            opt.zero_grad()
            bce(net({m: v[i] for m, v in z.items()}), y[i]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            loss = bce(net({m: v[va] for m, v in z.items()}), y[va]).item()
        if loss < best:
            best, wait, best_ep = loss, 0, ep + 1
            state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 6:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return net({m: v[te] for m, v in z.items()}).numpy(), best_ep


def summary(x) -> np.ndarray:
    out = []
    for v in x.values():
        w = v[:, -HZ // 2:]
        out += [w[:, -1], w.mean(1), w.std(1), w[:, -1] - w[:, 0]]
    return np.concatenate(out, 1)


def run(job):
    model, variant, cut, rep, shuffle, out = job
    torch.set_num_threads(1)
    t0 = time.time()
    x, meta = load(variant, cut)
    y, obj, info = meta.label.to_numpy(np.float32), meta.object.to_numpy(), []
    if shuffle:
        rng = np.random.default_rng(rep)
        for i in meta.groupby("object").indices.values():
            y[i] = y[rng.permutation(i)]
    fold, pred = fold_of(obj, rep), np.full(len(y), np.nan, np.float32)
    X = summary(x) if model == "simple" else None
    for k in range(FOLDS):
        te = np.flatnonzero(fold == k)
        if model == "simple":
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            q = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(X[fold != k], y[fold != k])
            pred[te] = q.decision_function(X[te])
        else:
            rest = np.unique(obj[fold != k])
            val = np.random.default_rng(1000 * rep + k).choice(rest, round(0.2 * len(rest)), replace=False)
            v = np.isin(obj, val)
            pred[te], e = fit_gru(x, torch.from_numpy(y), np.flatnonzero((fold != k) & ~v), np.flatnonzero(v), te, 1000 * rep + k)
            info.append(e)
    assert np.isfinite(pred).all()
    np.save(out / f"{model}_{variant}_{cut:.2f}_r{rep}.npy", np.stack([pred, y]))
    return job[:4], info, time.time() - t0


def evaluate(model: str, out: Path, boot: int = 5000) -> None:
    objs = np.sort(pd.read_csv(ROOT / "dataset.csv").object_name.to_numpy(str))
    W = np.random.default_rng(0).multinomial(len(objs), np.ones(len(objs)) / len(objs), boot)
    W = np.concatenate([np.ones((1, len(objs)), int), W])
    rows = []
    for cut in CUTS:
        fs = {v: [out / f"{model}_{v}_{cut:.2f}_r{r}.npy" for r in range(REPS)] for v in MODS}
        fs = {v: f for v, f in fs.items() if all(p.exists() for p in f)}
        if not fs:
            continue
        meta = pd.read_csv(ROOT / "cache" / f"meta_{cut:.2f}.csv")
        obj = meta.object.to_numpy(str)
        for sn, s in {"all": np.ones(len(meta), bool), "heavy": (meta.weight_n > 0.5).to_numpy(), "light": (meta.weight_n <= 0.5).to_numpy()}.items():
            S = {}
            for v, f in fs.items():
                A, w, C = np.zeros((REPS, len(objs))), np.zeros((REPS, len(objs))), 0
                for r, p in enumerate(f):
                    pred, y = np.load(p)
                    for o, (a, ww) in within(pred[s], y[s], obj[s]).items():
                        j = np.searchsorted(objs, o)
                        A[r, j], w[r, j] = a, ww
                    c, N = pooled_matrix(pred[s], y[s], obj[s], objs)
                    C = C + c / REPS
                w = w[0]
                S["within", v] = (W * w * A.mean(0)).sum(1) / (W * w).sum(1)
                S["pooled", v] = np.einsum("bi,ij,bj->b", W, C, W, optimize=True) / np.einsum("bi,ij,bj->b", W, N, W, optimize=True)
            for me in ("within", "pooled"):
                row = {"cut": cut, "subset": sn, "metric": me, "n": int(s.sum())} | {v: S[me, v][0] for v in fs}
                if len(fs) == 2:
                    d = S[me, "ft"] - S[me, "base"]
                    q = np.percentile(d[1:], [1.25, 2.5, 97.5, 98.75])
                    row |= {"diff": d[0], "lo95": q[1], "hi95": q[2], "lo97.5": q[0], "hi97.5": q[3],
                            "primary": me == "within" and sn == "all" and cut in (0.15, 0.2)}
                rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(out / f"scores_{model}.csv", index=False)
    print(t.round(3).to_string(index=False))


def compare_split(boot: int = 5000) -> None:
    """Exploration D: within-object AUROC of base, ft and both parts of the F/T signal."""
    objs = np.sort(pd.read_csv(ROOT / "dataset.csv").object_name.to_numpy(str))
    W = np.random.default_rng(0).multinomial(len(objs), np.ones(len(objs)) / len(objs), boot)
    W = np.concatenate([np.ones((1, len(objs)), int), W])
    rows = []
    for model in ("gru", "simple"):
        for cut in (0.15, 0.2):
            meta = pd.read_csv(ROOT / "cache" / f"meta_{cut:.2f}.csv")
            obj = meta.object.to_numpy(str)
            for sn, s in {"all": np.ones(len(meta), bool), "heavy": (meta.weight_n > 0.5).to_numpy(), "light": (meta.weight_n <= 0.5).to_numpy()}.items():
                S = {}
                for v in (*MODS, *SPLIT):
                    A, w = np.zeros(len(objs)), np.zeros(len(objs))
                    for r in range(REPS):
                        p, y = np.load(OUT / "main" / f"{model}_{v}_{cut:.2f}_r{r}.npy")
                        for o, (a, ww) in within(p[s], y[s], obj[s]).items():
                            j = np.searchsorted(objs, o)
                            A[j], w[j] = A[j] + a / REPS, ww
                    S[v] = (W * w * A).sum(1) / (W * w).sum(1)
                for a, b in (("ft", "base"), ("ft_before", "base"), ("ft_after", "base"), ("ft", "ft_before"), ("ft", "ft_after"), ("ft_before", "ft_after")):
                    d = S[a] - S[b]
                    lo, hi = np.percentile(d[1:], [2.5, 97.5])
                    rows.append({"model": model, "cut": cut, "subset": sn, "a": a, "b": b, "auroc_a": S[a][0], "auroc_b": S[b][0], "diff": d[0], "lo95": lo, "hi95": hi})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "main" / "split.csv", index=False)
    print(t.round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "run", "eval", "split"])
    ap.add_argument("--model", choices=["gru", "simple"], nargs="+", default=["simple", "gru"])
    ap.add_argument("--variants", nargs="+", choices=[*MODS, *SPLIT], default=list(MODS))
    ap.add_argument("--cuts", type=float, nargs="+", default=[0.2, 0.15, 0.0, 0.1, 0.3, 0.5, 1.0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shuffle", action="store_true")
    a = ap.parse_args()
    if a.cmd == "build":
        return build(ROOT, ROOT / "cache")
    if a.cmd == "split":
        return compare_split()
    out = OUT / ("shuffled" if a.shuffle else "main")
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "eval":
        for m in a.model:
            print(f"== {m}")
            evaluate(m, out)
        return
    jobs = [(m, v, c, r, a.shuffle, out) for m in a.model for c in a.cuts for v in a.variants for r in range(REPS)
            if not (out / f"{m}_{v}_{c:.2f}_r{r}.npy").exists()]
    with Pool(a.workers) as pool:
        for n, (j, e, s) in enumerate(pool.imap_unordered(run, jobs), 1):
            print(f"{n}/{len(jobs)} {j} {e} {s:.0f} s", flush=True)


if __name__ == "__main__":
    main()
