"""TU Dresden grasp stability (scripts/fetch_grasp_lowdim.py) -> fixed arrays, one set per cut-off (docs/tud_plan.md).

Time zero is the measured start of motion: first sample after the "lift" stamp with the arm more than 1 mm higher.
Every grid step holds the newest sample that already exists at that moment, so nothing after the cut-off leaks in.

    base (N, T, 54)  hand joint position, velocity, commanded target (16 each), end-effector pose (6, angles unwrapped)
    ft   (N, T, 6)   wrist wrench minus its mean over the last 0.3 s before the grasp phase
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HZ, WINDOW, RISE_MM, MAX_AGE = 30, 2.0, 1.0, 0.1
T = int(HZ * WINDOW)
CUTS = (0.0, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)


def motion_start(t: np.ndarray, z: np.ndarray) -> float:
    i0 = max(np.searchsorted(t, 0.0, side="right") - 1, 0)   # last sample before the lift stamp
    up = np.flatnonzero((t > 0) & (z - z[i0] > RISE_MM))
    return float(t[up[0]]) if len(up) else np.nan


def hold(t: np.ndarray, x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Newest sample at or before every grid time."""
    return x[np.maximum(np.searchsorted(t, grid, side="right") - 1, 0)]


def wrench_offset(t: np.ndarray, ft: np.ndarray, t_grasp: float) -> np.ndarray:
    before = t < t_grasp
    sel = before & (t >= t_grasp - 0.3)
    if sel.sum() < 3:                                        # recording gap: last three samples before the phase
        sel = np.zeros(len(t), bool)
        sel[np.flatnonzero(before)[-3:]] = True
    return ft[sel].mean(0)


def load_trial(path: Path) -> tuple[dict[float, dict[str, np.ndarray] | None], dict]:
    z = np.load(path)
    ts = motion_start(z["ee_t"], z["ee"][:, 2])
    meta = {"trial": path.stem, "object": path.parent.name, "label": int(z["label"]), "start": ts}
    out: dict[float, dict | None] = dict.fromkeys(CUTS)
    if meta["label"] < 0 or np.isnan(ts):
        return out, meta
    ee = z["ee"].astype(np.float64)
    ee[:, 3:] = np.rad2deg(np.unwrap(np.deg2rad(ee[:, 3:]), axis=0))
    ft = z["ft"] - wrench_offset(z["ft_t"], z["ft"], float(z["phase_t"][1]))
    for c in CUTS:
        end = ts + c + 1e-6                                  # start is itself a sample time: include it at c = 0
        if any(end - z[k][np.searchsorted(z[k], end, side="right") - 1] > MAX_AGE for k in ("ft_t", "hand_q_t", "ee_t")):
            continue
        g = end - np.arange(T - 1, -1, -1) / HZ
        base = [hold(z[f"{k}_t"], z[k], g) for k in ("hand_q", "hand_qd", "hand_cmd")] + [hold(z["ee_t"], ee, g)]
        out[c] = {"base": np.concatenate(base, 1).astype(np.float32), "ft": hold(z["ft_t"], ft, g).astype(np.float32)}
    return out, meta


def build(root: Path, cache: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    ref = pd.read_csv(root / "dataset.csv").set_index("object_name")
    files = [p for p in sorted((root / "lowdim").glob("*/*.npz")) if not p.name.endswith(".tmp.npz")]
    res = [load_trial(p) for p in files]
    m = pd.DataFrame([r[1] for r in res])
    m["weight_n"] = m.object.map(ref.weight_g) * 9.81e-3
    print(f"{len(m)} trials, {(m.label < 0).sum()} without label, {m.start.isna().sum()} without motion start")
    for c in CUTS:
        i = [k for k, r in enumerate(res) if r[0][c] is not None]
        x = {k: np.stack([res[j][0][c][k] for j in i]) for k in ("base", "ft")}
        a = x["base"][:, :, 51:54]                           # same branch of every angle in all trials
        mid = np.rad2deg(np.angle(np.exp(1j * np.deg2rad(a[:, -1])).mean(0)))
        a -= 360 * np.round((a[:, -1:] - mid) / 360)
        for k, v in x.items():
            assert np.isfinite(v).all()
            np.save(cache / f"{k}_{c:.2f}.npy", v)
        d = m.iloc[i].reset_index(drop=True)
        d.to_csv(cache / f"meta_{c:.2f}.csv", index=False)
        print(f"cut-off {c:.2f} s: {len(d)} trials, {d.object.nunique()} objects, stable {d.label.mean():.3f}, "
              f"{((m.label >= 0) & m.start.notna()).sum() - len(d)} excluded (old samples), heavier than 0.5 N: {(d.weight_n > 0.5).sum()}")
