"""Add wrist force/torque to an existing dataset by re-simulating every episode (deterministic, no camera).

Each re-simulated episode is checked against the stored proprio / tactile / IMU / object streams (must be
bit-identical), then <root>/ft/ep_XXXXX.npy is written; finally cache/ft.npy (N, 350, 6) on the cache window.

Usage: python scripts/add_ft.py data/sim_a/v1 --workers 7
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from dexsense.data.cache import HZ, POST, PRE, _window_idx, n_steps
from dexsense.sim.grasp import GraspEpisode
from dexsense.sim.randomize import sample_episode
from dexsense.sim.recorder import EpisodeRecorder
from dexsense.sim.scene import SceneConfig


class _Done(Exception):
    pass


def run_one(job) -> int:
    ep_id, seed, t_end, root = job
    out = Path(root) / "ft" / f"ep_{ep_id:05d}.npy"
    if out.exists():
        return ep_id
    spec = sample_episode(seed)
    ep = GraspEpisode(SceneConfig(obj=spec.obj), spec.grasp)
    rec = EpisodeRecorder(ep.m, ep.t0, ep.act, render=False)

    def cb(phase, m, d):
        rec(phase, m, d)
        if d.time - ep.t0 > t_end:
            raise _Done
    try:
        ep.run(cb)
    except _Done:
        pass
    new, old = rec.arrays(), np.load(Path(root) / f"ep_{ep_id:05d}.npz")
    for k in ("t100", "proprio", "tactile", "privileged", "imu"):
        if not np.array_equal(new[k], old[k][: len(new[k])]):
            raise RuntimeError(f"episode {ep_id}: {k} differs from the stored data")
    tmp = out.with_suffix(".tmp.npy"); np.save(tmp, new["ft"]); tmp.replace(out)
    return ep_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--limit", type=int, default=None, help="only the first episodes, no cache file (test)")
    a = ap.parse_args()
    meta = pd.read_csv(a.root / "cache" / "meta.csv")
    (a.root / "ft").mkdir(exist_ok=True)
    jobs = [(r.episode, r.seed, r.t_lift + POST + 0.02, str(a.root)) for r in meta.itertuples()][: a.limit]
    t = time.time()
    with Pool(a.workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(run_one, jobs, chunksize=4), 1):
            if k % 100 == 0 or k == len(jobs):
                el = time.time() - t
                print(f"{k}/{len(jobs)}  {el / 60:.1f} min  eta {(len(jobs) - k) * el / k / 60:.1f} min", flush=True)
    if a.limit:
        return
    arr = np.zeros((len(meta), n_steps("proprio"), 6), np.float32)
    for r in meta.itertuples():
        ft = np.load(a.root / "ft" / f"ep_{r.episode:05d}.npy")
        t100 = np.load(a.root / f"ep_{r.episode:05d}.npz")["t100"][: len(ft)]
        arr[r.Index] = ft[_window_idx(t100, r.t_lift - PRE, n_steps("proprio"), HZ["proprio"])]
    np.save(a.root / "cache" / "ft.npy", arr)
    print("wrote", a.root / "cache" / "ft.npy", arr.shape)


if __name__ == "__main__":
    main()
