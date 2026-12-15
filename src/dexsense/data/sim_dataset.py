"""PyTorch dataset over the cache: fixed-length history window ending at a cut-off time, sensor noise,
modality selection. All streams are returned on (or as multiples of) a 50 Hz model grid.

Per sample (W = window seconds, default 2.0):
    proprio    (W*50, 56)          100 Hz averaged to 50 Hz
    tactile    (W*50, 4, 16, C)    C = 1 (normal only, "pressure") or 3 (normal + shear, "magnetic")
    privileged (W*50, 13)
    ft         (W*50, 6)           wrist force (N) + torque (Nm), palm frame (scripts/add_ft.py)
    imu        (W*250, 30)         kept at 250 Hz, the encoder downsamples
    vision     (F, 3, 64, 64)      sparse history + the last N_DENSE 30 Hz frames, newest one captured at or
                                   before the cut-off; `vision_index` maps every 50 Hz step to the newest
                                   frame that exists at the end of that step (hold-last, causal)
    label      float
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .cache import CAM_DENSE, HZ, PRE

N_DENSE = 10                  # newest 30 Hz frames given to the vision encoder (~0.33 s)
MODALITIES = ("proprio", "vision", "imu", "tactile", "privileged", "ft")


@dataclass
class NoiseConfig:
    """Std-devs of additive noise (raw units). Biases are drawn once per sample (per episode)."""
    joint_pos: float = 0.005      # rad
    joint_vel: float = 0.05       # rad/s
    mount_pos: float = 0.001      # m / rad
    tactile: float = 0.02         # per taxel channel (touch_grid units)
    acc: float = 0.05             # m/s^2 white
    acc_bias: float = 0.05
    gyro: float = 0.005           # rad/s white
    gyro_bias: float = 0.01
    ft_force: float = 0.1         # N white per 100 Hz sample (typical industrial 6-axis wrist sensor)
    ft_torque: float = 0.005      # Nm white
    ft_force_bias: float = 0.2    # N per episode (imperfect taring / drift)
    ft_torque_bias: float = 0.01  # Nm per episode
    cam_jitter: float = 0.1       # brightness/contrast, train only
    enabled: bool = True


class SimGraspDataset(Dataset):
    def __init__(self, cache: Path, split: str, modalities: tuple[str, ...], cutoff: float = 0.0,
                 window: float = 2.0, tactile_channels: int = 3, proprio_targets: bool = True,
                 noise: NoiseConfig | None = None, train: bool = False, seed: int = 0):
        self.cache = Path(cache)
        self.idx = np.array(json.loads((self.cache / "split.json").read_text())[split])
        self.mods = tuple(modalities)
        assert all(m in MODALITIES for m in self.mods), self.mods
        assert 0.0 <= cutoff and window <= PRE + cutoff
        self.cutoff, self.window, self.tc = cutoff, window, tactile_channels
        self.proprio_targets = proprio_targets
        self.noise = noise or NoiseConfig()
        self.train, self.seed = train, seed
        self.labels = np.load(self.cache / "labels.npy")
        self.arr = {}
        need = {"proprio": "proprio", "tactile": "tactile", "imu": "imu", "privileged": "privileged", "ft": "ft", "vision": "cam_v2"}
        for m in self.mods:
            self.arr[m] = np.load(self.cache / f"{need[m]}.npy", mmap_mode="r")
        self.vision_index = None
        if "vision" in self.mods:
            times = np.load(self.cache / "cam_times.npy")
            avail = np.where(times <= cutoff + 1e-6)[0]
            assert cutoff - times[avail[-1]] < 0.04, f"no camera frame close to cut-off {cutoff}"
            dense = avail[-N_DENSE:]
            coarse = avail[(times[avail] < times[dense[0]]) & (times[avail] < CAM_DENSE[0])]
            self.cam_idx = np.concatenate([coarse, dense])
            self.cam_times = times[self.cam_idx]
            step_end = cutoff - window + (np.arange(int(round(window * 50))) + 1) / 50
            self.vision_index = np.clip(np.searchsorted(self.cam_times, step_end + 1e-6, side="right") - 1, 0, None)
        self.stats = None

    def __len__(self) -> int:
        return len(self.idx)

    def _sl(self, hz: int) -> slice:
        end = int(round((PRE + self.cutoff) * hz))
        return slice(end - int(round(self.window * hz)), end)

    def set_stats(self, stats: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        self.stats = stats

    def raw(self, i: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        e = self.idx[i]
        nz = self.noise if self.noise.enabled else None
        out = {}
        if "proprio" in self.mods:
            p = np.asarray(self.arr["proprio"][e, self._sl(HZ["proprio"])], np.float32).copy()
            if nz:
                p[:, :16] += rng.normal(0, nz.joint_pos, p[:, :16].shape)
                p[:, 16:32] += rng.normal(0, nz.joint_vel, p[:, 16:32].shape)
                p[:, 48:52] += rng.normal(0, nz.mount_pos, p[:, 48:52].shape)
            if not self.proprio_targets:     # drop commanded targets -> no implicit force via tracking error
                p = np.concatenate([p[:, :32], p[:, 48:52]], 1)
            out["proprio"] = p.reshape(-1, 2, p.shape[-1]).mean(1)
        if "tactile" in self.mods:
            t = np.asarray(self.arr["tactile"][e, self._sl(HZ["tactile"])], np.float32)[..., : self.tc].copy()
            if nz:
                t += rng.normal(0, nz.tactile, t.shape)
            out["tactile"] = t.reshape(-1, 2, *t.shape[1:]).mean(1)
        if "ft" in self.mods:
            w = np.asarray(self.arr["ft"][e, self._sl(HZ["proprio"])], np.float32).copy()
            if nz:
                w[:, :3] += rng.normal(0, nz.ft_force, (len(w), 3)) + rng.normal(0, nz.ft_force_bias, 3)
                w[:, 3:] += rng.normal(0, nz.ft_torque, (len(w), 3)) + rng.normal(0, nz.ft_torque_bias, 3)
            out["ft"] = w.reshape(-1, 2, 6).mean(1)
        if "privileged" in self.mods:
            q = np.asarray(self.arr["privileged"][e, self._sl(HZ["privileged"])], np.float32)
            out["privileged"] = q.reshape(-1, 2, q.shape[-1]).mean(1)
        if "imu" in self.mods:
            u = np.asarray(self.arr["imu"][e, self._sl(HZ["imu"])], np.float32).copy()   # (T, 5, 6)
            if nz:
                u[..., :3] += rng.normal(0, nz.acc, u[..., :3].shape) + rng.normal(0, nz.acc_bias, (1, 5, 3))
                u[..., 3:] += rng.normal(0, nz.gyro, u[..., 3:].shape) + rng.normal(0, nz.gyro_bias, (1, 5, 3))
            out["imu"] = u.reshape(u.shape[0], -1)
        if "vision" in self.mods:
            c = np.asarray(self.arr["vision"][e][self.cam_idx], np.float32) / 255.0
            if nz and self.train and nz.cam_jitter > 0:
                c = np.clip(c * rng.uniform(1 - nz.cam_jitter, 1 + nz.cam_jitter)
                            + rng.uniform(-nz.cam_jitter, nz.cam_jitter) * 0.5, 0, 1)
            out["vision"] = c.transpose(0, 3, 1, 2)
        return out

    def __getitem__(self, i: int):
        # train: fresh noise every time; eval: noise fixed per sample (reproducible)
        rng = np.random.default_rng(None if self.train else (self.seed, int(self.idx[i])))
        x = self.raw(i, rng)
        if self.stats:
            for k, (mu, sd) in self.stats.items():
                if k in x:
                    x[k] = (x[k] - mu) / sd
        x = {k: torch.from_numpy(np.ascontiguousarray(v, np.float32)) for k, v in x.items()}
        return x, torch.tensor(float(self.labels[self.idx[i]]))


def compute_stats(ds: SimGraspDataset, n: int = 400, seed: int = 0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-channel mean/std over a subset of training samples (vision is left in [0, 1])."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(ds), size=min(n, len(ds)), replace=False)
    acc: dict[str, list] = {}
    for i in pick:
        for k, v in ds.raw(int(i), rng).items():
            if k != "vision":
                acc.setdefault(k, []).append(v)
    stats = {}
    for k, vs in acc.items():
        a = np.stack(vs)
        if k == "tactile":                       # one scale per channel type (normal / shear)
            mu = np.zeros(a.shape[-1], np.float32)
            sd = a.reshape(-1, a.shape[-1]).std(0) + 1e-6
        else:
            mu = a.reshape(-1, a.shape[-1]).mean(0)
            sd = a.reshape(-1, a.shape[-1]).std(0) + 1e-6
        stats[k] = (mu.astype(np.float32), sd.astype(np.float32))
    return stats
