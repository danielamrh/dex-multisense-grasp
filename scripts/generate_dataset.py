"""Generate the simulated grasp-stability dataset for experiment A.

One compressed .npz per episode (see dexsense/sim/recorder.py for the stream layout) plus index.csv
with all sampled parameters, the label and diagnostics. Resumable: existing episodes are skipped.

Usage:
    python scripts/generate_dataset.py --out data/sim_a/v1 --n 3000 --workers 7
    python scripts/generate_dataset.py --out data/sim_a/smoke --n 16 --workers 4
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

SEED_BASE = 1_000_000   # episode i uses seed SEED_BASE + i (calibration runs used 10_000+)


def run_one(args: tuple[int, str, int, int]) -> dict:
    i, out, cam_px, cam_hz = args
    path = Path(out) / f"ep_{i:05d}.npz"
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists():
        return json.loads(meta_path.read_text())
    spec = sample_episode(SEED_BASE + i)
    ep = GraspEpisode(SceneConfig(obj=spec.obj), spec.grasp)
    rec = EpisodeRecorder(ep.m, ep.t0, ep.act, cam_hz=cam_hz, cam_size=(cam_px, cam_px), render=cam_px > 0)
    try:
        r = ep.run(rec)
        arrays = rec.arrays()
    finally:
        rec.close()
    np.savez_compressed(path, **arrays, label=np.int8(r["label"]))
    row = {"episode": i, **spec.flat(), "label": r["label"], "rise": r["rise"], "rise_lift_end": r["rise_lift_end"],
           **{f"t_{k}": v for k, v in r["phase_t"].items()},
           "table_contact_steps": int(sum(r["table_contact"].values())),
           "n_cam": int(len(arrays["tcam"])), "bytes": path.stat().st_size}
    meta_path.write_text(json.dumps(row))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cam-px", type=int, default=96, help="0 disables rendering")
    ap.add_argument("--cam-hz", type=float, default=30.0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, str(a.out), a.cam_px, a.cam_hz) for i in range(a.start, a.start + a.n)]
    t = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for k, row in enumerate(pool.imap_unordered(run_one, jobs, chunksize=2), 1):
            rows.append(row)
            if k % 50 == 0 or k == len(jobs):
                el = time.time() - t
                print(f"{k}/{len(jobs)}  {el / 60:.1f} min  eta {(len(jobs) - k) * el / k / 60:.1f} min  "
                      f"stable {np.mean([r['label'] for r in rows]):.2f}", flush=True)
    # index over everything in the folder (also earlier runs)
    allrows = [json.loads(p.read_text()) for p in sorted(a.out.glob("ep_*.json"))]
    df = pd.DataFrame(allrows).sort_values("episode")
    df.to_csv(a.out / "index.csv", index=False)
    print(f"{len(df)} episodes, stable {df.label.mean():.3f}, {df.bytes.sum() / 1e9:.2f} GB, "
          f"table-contact episodes {(df.table_contact_steps > 0).sum()}")
    print(df.groupby("obj_shape").label.agg(["mean", "count"]).round(3).to_string())


if __name__ == "__main__":
    main()
