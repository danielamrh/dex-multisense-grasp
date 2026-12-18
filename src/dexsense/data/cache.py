"""Build a compact training cache from the per-episode .npz files of the simulated dataset.

All episodes share the same phase timing (scripted durations), so we cut one fixed window around the
lift start and store each stream as a memory-mapped array (episode-major):

    window = [lift_start - PRE, lift_start + POST)      PRE = 2.0 s, POST = 1.5 s

    proprio    (N, 350, 56)          float16   100 Hz
    tactile    (N, 350, 4, 16, 3)    float16   100 Hz
    privileged (N, 350, 13)          float16   100 Hz
    imu        (N, 875, 5, 6)        float16   250 Hz
    cam_v2     (N, F, 64, 64, 3)     uint8     sparse history + every 30 Hz frame around the lift, native-
                                               resolution crop around the hand (build_cam_cache)
    cam_times  (F,)                  float64   capture time of each frame, seconds relative to lift start
    labels     (N,)                  int8
    meta.csv   index rows in cache order, split.json (train/val/test, stratified by shape x label)

A model with cut-off c (seconds after lift start, 0 <= c <= POST) and history W reads samples
[PRE + c - W, PRE + c) of this window.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PRE, POST = 2.0, 1.5
HZ = {"proprio": 100, "tactile": 100, "privileged": 100, "imu": 250}
CAM_PX = 64
CROP_X, CROP_Y = 18, 6              # top-left corner of the CAM_PX crop in the 96x96 frame (hand + object)
CAM_SPARSE = np.arange(-2.0, -0.4 - 1e-9, 0.2)      # history (reach/close), seconds relative to lift start
CAM_DENSE = (-0.4, 0.5)             # every recorded 30 Hz frame in this range
SHAPES = {"proprio": (56,), "tactile": (4, 16, 3), "privileged": (13,), "imu": (5, 6)}


def n_steps(stream: str) -> int:
    return int(round((PRE + POST) * HZ[stream]))


def _window_idx(t: np.ndarray, t_start: float, n: int, hz: int) -> np.ndarray:
    """Indices of the samples nearest to t_start + k / hz, k = 0..n-1."""
    want = t_start + np.arange(n) / hz
    idx = np.clip(np.searchsorted(t, want), 0, len(t) - 1)
    prev = np.clip(idx - 1, 0, len(t) - 1)
    return np.where(np.abs(t[prev] - want) < np.abs(t[idx] - want), prev, idx)


def build_cache(root: Path, out: Path | None = None, split=(0.7, 0.15, 0.15), seed: int = 0,
                index: Path | None = None, cam: bool = True) -> Path:
    root = Path(root)
    out = Path(out) if out else root / "cache"
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(index or root / "index.csv").sort_values("episode").reset_index(drop=True)
    n = len(meta)
    arrs = {k: np.lib.format.open_memmap(out / f"{k}.npy", mode="w+",
                                         dtype=np.float16,
                                         shape=(n, n_steps(k), *SHAPES[k])) for k in HZ}
    labels = np.zeros(n, np.int8)
    for row in meta.itertuples():
        i = row.Index
        z = np.load(root / f"ep_{row.episode:05d}.npz")
        t0 = row.t_lift - PRE
        for k, tkey in (("proprio", "t100"), ("tactile", "t100"), ("privileged", "t100"), ("imu", "t250")):
            idx = _window_idx(z[tkey], t0, n_steps(k), HZ[k])
            arrs[k][i] = z[k][idx].astype(np.float16)
        labels[i] = int(z["label"])
        if (i + 1) % 250 == 0:
            print(f"cache {i + 1}/{n}", flush=True)
    for a in arrs.values():
        a.flush()
    np.save(out / "labels.npy", labels)
    meta.to_csv(out / "meta.csv", index=False)

    # stratified split by shape x label, fixed seed
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for _, g in meta.groupby(["obj_shape", "label"]):
        ids = rng.permutation(g.index.to_numpy())
        a, b = int(split[0] * len(ids)), int((split[0] + split[1]) * len(ids))
        parts["train"] += ids[:a].tolist(); parts["val"] += ids[a:b].tolist(); parts["test"] += ids[b:].tolist()
    (out / "split.json").write_text(json.dumps({k: sorted(v) for k, v in parts.items()}))
    (out / "info.json").write_text(json.dumps({"pre": PRE, "post": POST, "hz": HZ, "cam_px": CAM_PX, "n": n}))
    if cam:
        build_cam_cache(root, out)
    return out


def build_cam_cache(root: Path, out: Path | None = None) -> Path:
    """Write cam_v2.npy + cam_times.npy; episode order is taken from out/meta.csv (existing cache)."""
    root = Path(root)
    out = Path(out) if out else root / "cache"
    meta = pd.read_csv(out / "meta.csv")
    arr = times = None
    for row in meta.itertuples():
        z = np.load(root / f"ep_{row.episode:05d}.npz")
        t = z["tcam"].astype(np.float64) - row.t_lift
        if arr is None:
            sparse = np.searchsorted(t, CAM_SPARSE, side="right") - 1
            dense = np.where((t >= CAM_DENSE[0]) & (t <= CAM_DENSE[1]))[0]
            idx = np.unique(np.concatenate([np.clip(sparse, 0, None), dense]))
            times = t[idx]
            arr = np.lib.format.open_memmap(out / "cam_v2.npy", mode="w+", dtype=np.uint8,
                                            shape=(len(meta), len(idx), CAM_PX, CAM_PX, 3))
        assert np.allclose(t[idx], times, atol=1e-3), f"episode {row.episode}: different camera timing"
        off = z["cam_offsets"]
        for j, c in enumerate(idx):
            img = Image.open(io.BytesIO(z["cam_jpeg"][off[c]:off[c + 1]].tobytes())).convert("RGB")
            arr[row.Index, j] = np.asarray(img)[CROP_Y:CROP_Y + CAM_PX, CROP_X:CROP_X + CAM_PX]
        if (row.Index + 1) % 250 == 0:
            print(f"cam {row.Index + 1}/{len(meta)}", flush=True)
    arr.flush()
    np.save(out / "cam_times.npy", times)
    return out
