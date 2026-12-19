"""Experiment F: grasps with a regrasp branch (docs/regrasp_plan.md).

Every episode runs as in Experiment A (same recorder, no camera). At 0.15 s and 0.20 s after lift start the full simulation
state is copied; from each copy a second branch aborts the lift, puts the object down, opens the hand and grasps again
with new random grasp errors at the object's current position. The first run gives the label "without regrasp",
the branches give the labels "with regrasp at c". Per episode: ep_XXXXX.npz (as generate_dataset.py) + ep_XXXXX.json.

Usage:
    python scripts/generate_retry.py --out data/sim_a/retry --start 5000 --n 1500 --workers 7
    python scripts/generate_retry.py --out data/sim_a/retry_smart --start 5000 --n 3000 --smart   # Experiment F2

    python scripts/generate_retry.py --out data/sim_a/retry_squeeze --start 5000 --n 3000 --squeeze  # Experiment F3

--squeeze: instead of a regrasp, the hand squeezes harder without letting go (GraspEpisode.squeeze, closure 1.3).
--smart: the regrasp feels the object position and squeezes harder (GraspEpisode.retry). Only the .json per episode is
written (the first grasp is the same as in data/sim_a/retry, its label is stored and checked in the evaluation).
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from dexsense.sim.grasp import GraspEpisode
from dexsense.sim.randomize import sample_episode
from dexsense.sim.recorder import EpisodeRecorder
from dexsense.sim.scene import SceneConfig

SEED_BASE = 1_000_000            # as generate_dataset.py; episodes 0-2999 = v1, 3000-4499 = test2
RETRY_SEED = 100_000_000         # grasp errors of the second attempt: sample_episode(seed + RETRY_SEED).grasp
CUTS = (0.15, 0.20)


def run_one(args: tuple[int, str, bool, bool]) -> dict:
    i, out, smart, squeeze = args
    smart = smart or squeeze                       # both write only the .json
    path = Path(out) / f"ep_{i:05d}.npz"
    meta_path = path.with_suffix(".json")
    if meta_path.exists() and (smart or path.exists()):
        return json.loads(meta_path.read_text())
    seed = SEED_BASE + i
    spec = sample_episode(seed)
    ep = GraspEpisode(SceneConfig(obj=spec.obj), spec.grasp)
    again = sample_episode(seed + RETRY_SEED).grasp
    if squeeze:
        r = ep.run(snap_at=CUTS)
        sq = {c: ep.squeeze(s, c) for c, s in r["snapshots"].items()}
        row = {"episode": i, "label": r["label"], "rise": r["rise"],
               **{f"squeeze_{k}_{c:.2f}": v[k] for c, v in sq.items() for k in ("label", "rise")}}
        meta_path.write_text(json.dumps(row))
        return row
    if smart:
        r = ep.run(snap_at=CUTS)
        retry = {c: ep.retry(s, again, smart=True) for c, s in r["snapshots"].items()}
        row = {"episode": i, "label": r["label"], "rise": r["rise"],
               **{f"retry_{k}_{c:.2f}": v[k] for c, v in retry.items() for k in ("label", "rise", "moved", "felt", "felt_err")}}
        meta_path.write_text(json.dumps(row))
        return row
    rec = EpisodeRecorder(ep.m, ep.t0, ep.act, render=False)
    try:
        r = ep.run(rec, snap_at=CUTS)
        arrays = rec.arrays()
    finally:
        rec.close()
    retry = {c: ep.retry(s, again) for c, s in r["snapshots"].items()}
    np.savez_compressed(path, **arrays, label=np.int8(r["label"]))
    row = {"episode": i, **spec.flat(), "label": r["label"], "rise": r["rise"], "rise_lift_end": r["rise_lift_end"],
           **{f"t_{k}": v for k, v in r["phase_t"].items()},
           "table_contact_steps": int(sum(r["table_contact"].values())), "n_cam": 0, "bytes": path.stat().st_size,
           **{f"retry_label_{c:.2f}": v["label"] for c, v in retry.items()},
           **{f"retry_rise_{c:.2f}": v["rise"] for c, v in retry.items()},
           **{f"retry_moved_{c:.2f}": v["moved"] for c, v in retry.items()}}
    meta_path.write_text(json.dumps(row))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--start", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--smart", action="store_true")
    ap.add_argument("--squeeze", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, str(a.out), a.smart, a.squeeze) for i in range(a.start, a.start + a.n)]
    t, rows = time.time(), []
    with Pool(a.workers) as pool:
        for k, row in enumerate(pool.imap_unordered(run_one, jobs, chunksize=2), 1):
            rows.append(row)
            if k % 50 == 0 or k == len(jobs):
                el = time.time() - t
                print(f"{k}/{len(jobs)}  {el / 60:.1f} min  eta {(len(jobs) - k) * el / k / 60:.1f} min", flush=True)
    df = pd.DataFrame([json.loads(p.read_text()) for p in sorted(a.out.glob("ep_*.json"))]).sort_values("episode")
    df.to_csv(a.out / "index.csv", index=False)
    col = "squeeze_label" if a.squeeze else "retry_label"
    print(f"{len(df)} episodes; success without reaction {df.label.mean():.3f}; "
          + "; ".join(f"after reaction at {c:.2f} s {df[f'{col}_{c:.2f}'].mean():.3f}" for c in CUTS))


if __name__ == "__main__":
    main()
