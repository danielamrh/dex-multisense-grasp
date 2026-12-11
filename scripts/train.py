"""Train + evaluate one ablation variant for experiment A (grasp-stability prediction).

Usage:
    python scripts/train.py --cache data/sim_a/v1/cache --variant tactile --seed 0
    python scripts/train.py --cache data/sim_a/v1/cache --variant all --cutoff 0.5     # early-prediction point
    python scripts/train.py --cache ... --variant all_dropout   # also evaluates every modality subset

Writes outputs/runs/<tag>/<variant>/cut<c>/seed<s>/{metrics.json, model.pt, log.csv}.
Model selection on val AUROC; test metrics reported once at the end.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

from dexsense import variants
from dexsense.data.sim_dataset import NoiseConfig, SimGraspDataset, compute_stats
from dexsense.models.fusion import FusionModel


def make_ds(a, v, split, train):
    return SimGraspDataset(a.cache, split, v["modalities"], cutoff=a.cutoff, window=a.window,
                           tactile_channels=v["tactile_channels"], proprio_targets=v["proprio_targets"],
                           noise=NoiseConfig(enabled=not a.no_noise), train=train, seed=a.seed)


def to_dev(x, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in x.items()}


@torch.no_grad()
def predict(model, loader, present_mods=None):
    model.eval()
    dev = next(model.parameters()).device
    ps, ys = [], []
    for x, y in loader:
        present = None
        if present_mods is not None:
            B = y.shape[0]
            present = {m: torch.full((B,), m in present_mods, dtype=torch.bool, device=dev) for m in model.mods}
        ps.append(torch.sigmoid(model(to_dev(x, dev), present)).float().cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ps), np.concatenate(ys)


def metrics(p, y):
    yhat = (p > 0.5).astype(int)
    return {"acc": float((yhat == y).mean()), "bal_acc": float(balanced_accuracy_score(y, yhat)),
            "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
            "bce": float(-np.mean(y * np.log(p + 1e-7) + (1 - y) * np.log(1 - p + 1e-7))), "n": int(len(y))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--variant", required=True, choices=list(variants.VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cutoff", type=float, default=0.0, help="seconds after lift start (0 = lift start)")
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--out", type=Path, default=Path("outputs/runs"))
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else
                       ("cpu" if a.device == "auto" else a.device))
    v = variants.get(a.variant)
    run = a.out / a.tag / a.variant / f"cut{a.cutoff:.2f}" / f"seed{a.seed}"
    run.mkdir(parents=True, exist_ok=True)

    tr, va, te = make_ds(a, v, "train", True), make_ds(a, v, "val", False), make_ds(a, v, "test", False)
    stats = compute_stats(make_ds(a, v, "train", False), seed=a.seed)
    for ds in (tr, va, te):
        ds.set_stats(stats)
    dl = lambda ds, sh: DataLoader(ds, batch_size=a.bs, shuffle=sh, num_workers=a.workers,
                                   persistent_workers=a.workers > 0, pin_memory=dev.type == "cuda")
    ltr, lva, lte = dl(tr, True), dl(va, False), dl(te, False)

    pdim = 56 if v["proprio_targets"] else 36
    model = FusionModel(v["modalities"], proprio_dim=pdim, tactile_channels=v["tactile_channels"],
                        modality_dropout=v["modality_dropout"], tactile=v["tactile"],
                        vision_index=tr.vision_index).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=v["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    lossf = nn.BCEWithLogitsLoss()
    nparam = sum(p.numel() for p in model.parameters())
    print(f"{a.variant} cut={a.cutoff} seed={a.seed} [{dev}]: train {len(tr)} val {len(va)} test {len(te)}, params {nparam}")

    best, best_ep, log = -1.0, -1, []
    t0 = time.time()
    for ep in range(a.epochs):
        model.train(); tl = 0.0
        for x, y in ltr:
            x, y = to_dev(x, dev), y.to(dev)
            loss = lossf(model(x), y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tl += loss.item() * len(y)
        sched.step()
        mv = metrics(*predict(model, lva))
        log.append({"epoch": ep, "train_bce": tl / len(tr), **{f"val_{k}": x for k, x in mv.items()}})
        print(f"  ep {ep:2d} train_bce {tl / len(tr):.3f} val_auroc {mv['auroc']:.3f} val_acc {mv['acc']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if mv["auroc"] > best:
            best, best_ep = mv["auroc"], ep
            torch.save({"model": model.state_dict(), "stats": stats, "variant": v}, run / "model.pt")
        elif ep - best_ep >= a.patience:
            break

    model.load_state_dict(torch.load(run / "model.pt", map_location=dev, weights_only=False)["model"])
    res = {"variant": a.variant, "seed": a.seed, "cutoff": a.cutoff, "window": a.window, "best_epoch": best_ep,
           "params": nparam, "device": str(dev), "noise": not a.no_noise, "val": metrics(*predict(model, lva)),
           "test": metrics(*predict(model, lte)), "train_time_s": time.time() - t0}
    # per-shape test accuracy (shape is a known confound)
    meta = pd.read_csv(a.cache / "meta.csv")
    p, y = predict(model, lte)
    shapes = meta.loc[te.idx, "obj_shape"].to_numpy()
    res["test_by_shape"] = {s: metrics(p[shapes == s], y[shapes == s]) for s in np.unique(shapes)}
    if v["modality_dropout"] > 0:     # evaluate every subset that contains proprio
        others = [m for m in v["modalities"] if m != "proprio"]
        res["test_subsets"] = {}
        for r in range(len(others) + 1):
            for sub in itertools.combinations(others, r):
                mods = ("proprio",) + sub
                res["test_subsets"]["+".join(mods)] = metrics(*predict(model, lte, present_mods=mods))
    (run / "metrics.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame(log).to_csv(run / "log.csv", index=False)
    print(f"TEST {a.variant}: auroc {res['test']['auroc']:.3f} acc {res['test']['acc']:.3f} "
          f"bal_acc {res['test']['bal_acc']:.3f}  -> {run}")


if __name__ == "__main__":
    main()
