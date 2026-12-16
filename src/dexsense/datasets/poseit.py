"""PoseIt (weiss.zip or gelsight.zip, small CSVs from scripts/fetch_poseit.py) -> fixed arrays on a 10 Hz grid.

Time stamps in the CSVs are whole seconds, so samples are spread evenly inside each second. All windows end at a
phase start second S and only use rows stamped < S. The phase starts at or after S, so nothing from it leaks in.

Two recording protocols exist: until February 2021 the object is lifted after the "pose" time stamp, in March 2021
before it, and the March objects are much less stable. Phase flags and trial length would therefore reveal the session.
Hence: one fixed window (the last WINDOW seconds before S, the shortest trial has 5 s) and no phase information.

Arrays (N trials, T = WINDOW * HZ steps):
    base  (N, T, 8)     gripper opening, set force, 6 target joint angles of the holding pose
    ft    (N, T, 12)    mean and std of the 100 Hz wrist wrench per step; offset (first second of the trial) removed
    tac   (N, T, 2, 84) pressure per finger, log1p / 8 (weiss.zip only)
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HZ, WINDOW = 10, 5
T = HZ * WINDOW
FT = ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]


def _text(b: bytes) -> str:
    s = b.decode("utf-8-sig")
    return s.replace("+AF8-", "_").replace("+AC0-", "-").replace("\r", "")    # some files were saved as UTF-7


def _steps(time: np.ndarray, t0: int) -> np.ndarray:
    """Grid step of every row, counted from second t0. Rows are spread evenly inside their second."""
    out = np.empty(len(time))
    sec, start, n = np.unique(time, return_index=True, return_counts=True)
    full = np.median(n)
    for k, (s, a, c) in enumerate(zip(sec, start, n)):
        i = np.arange(c) + 0.5
        # first second is partial: recording starts somewhere inside it and runs to its end
        frac = 1 - (c - i) / max(full, c) if k == 0 else i / c
        out[a:a + c] = s - t0 + frac
    return np.floor(out * HZ + 1e-9).astype(int)


def _grid(x: np.ndarray, step: np.ndarray, n: int, std: bool = False) -> np.ndarray:
    """Mean (and std) per step, empty steps hold the last value."""
    g = pd.DataFrame(x).groupby(step)
    m = g.mean().reindex(range(n)).ffill().bfill().to_numpy(np.float32)
    if not std:
        return m
    return np.concatenate([m, g.std(ddof=0).reindex(range(n)).fillna(0).to_numpy(np.float32)], 1)


def load_trial(path: Path, end_phase: str = "stability", pressure: bool = True) -> tuple[dict, dict] | None:
    """None if the trial is shorter than the window."""
    with zipfile.ZipFile(path) as z:
        csv = {f: z.read(f) for f in ("f_t.csv", "gripper.csv", "label.csv", "stages.csv", *(["weiss.csv"] if pressure else []))}
    lines = [[c.strip() for c in ln.split(",") if c.strip()] for ln in _text(csv["label.csv"]).split("\n")]
    lab = {ln[0]: (ln[1] if len(ln) > 1 else "") for ln in lines if ln and ln[0][0].isalpha()}
    joints = [float(v) for v in next(ln for ln in lines if len(ln) == 6)]
    stage = {ln.split(",")[0]: int(float(ln.split(",")[1])) for ln in _text(csv["stages.csv"]).split("\n") if "," in ln}
    t0, t1 = stage["grasping"], stage[end_phase]
    n = (t1 - t0) * HZ
    if n < T:
        return None

    def stream(f: str, std: bool = False) -> np.ndarray:
        d = pd.read_csv(io.BytesIO(csv[f]))
        d = d[(d.time >= t0) & (d.time < t1)]
        return _grid(d.drop(columns="time").to_numpy(np.float64), _steps(d.time.to_numpy(), t0), n, std)

    ft, g = stream("f_t.csv", True), stream("gripper.csv")
    offset = ft[:HZ, :6].mean(0)
    ft[:, :6] -= offset
    base = np.zeros((n, 8), np.float32)
    base[:, 0] = g.mean(1)
    base[:, 1] = float(lab["force"])
    base[:, 2:] = joints

    name = path.stem.split("__")[-1]
    meta = {"trial": path.stem, "object": name.rsplit("_", 3)[0], "force": float(lab["force"]), "pre_s": t1 - t0,
            **{k: lab.get(k, "") for k in ("grasp", "pose", "stability")},
            "ft_offset_z": float(offset[2])}
    x = {"base": base[-T:], "ft": ft[-T:].astype(np.float32)}
    if pressure:
        w = stream("weiss.csv")
        x["tac"] = (np.log1p(np.maximum(w, 0)).reshape(n, 2, 84) / 8)[-T:].astype(np.float32)
        meta |= {"tac_max": float(w.max()), "tac_first_s": float(w[:HZ].max())}
    return x, meta


def build(root: Path, end_phase: str = "stability", pressure: bool = True) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """All usable trials: object still in the gripper before shaking, shaking label present."""
    xs, ms, short = [], [], []
    for p in sorted((root / "trials").glob("*.zip")):
        r = load_trial(p, end_phase, pressure)
        if r is None:
            short.append(p.stem)
            continue
        x, m = r
        if m["grasp"] in ("pass", "slip") and m["pose"] in ("pass", "slip") and m["stability"] in ("pass", "slip", "drop"):
            xs.append(x)
            ms.append(m)
    print(f"{end_phase}: {len(xs)} usable, {len(short)} shorter than {WINDOW} s {short[:5]}")
    d = pd.DataFrame(ms)
    d["y"] = (d.stability == "pass").astype(int)            # 1 = survives shaking
    d["hard"] = d.pose == "pass"                            # looked stable before shaking
    return {k: np.stack([x[k] for x in xs]) for k in xs[0]}, d
