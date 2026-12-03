"""Plot raw sensor streams of one scripted grasp (tactile normal/shear, IMU, proprio) with phase markers.

Usage: python scripts/plot_sensors.py [--shape box] [--offset 0 0] [--out outputs/sensors.png]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dexsense.sim.grasp import GraspEpisode, GraspParams
from dexsense.sim.scene import FINGERS, ObjectSpec, SceneConfig

SIZES = {"box": (0.025, 0.025, 0.03), "cylinder": (0.025, 0.04), "sphere": (0.03,)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="box", choices=list(SIZES))
    ap.add_argument("--mass", type=float, default=0.15)
    ap.add_argument("--friction", type=float, default=0.8)
    ap.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0))
    ap.add_argument("--out", type=Path, default=Path("outputs/sensors.png"))
    a = ap.parse_args()

    ep = GraspEpisode(SceneConfig(obj=ObjectSpec(a.shape, SIZES[a.shape], a.mass, a.friction)), GraspParams(1.0, tuple(a.offset)))
    log = {"t": [], "normal": [], "shear": [], "acc": [], "gyro": [], "obj_z": []}

    def rec(phase, m, d):
        log["t"].append(d.time)
        tac = np.stack([d.sensor(f"{f}_tactile").data.reshape(-1, 3) for f in FINGERS])  # (4, taxels, 3)
        log["normal"].append(np.abs(tac[..., 0]).sum(1))
        log["shear"].append(np.linalg.norm(tac[..., 1:], axis=-1).sum(1))
        log["acc"].append([np.linalg.norm(d.sensor(f"{s}_acc").data) for s in ("ff_tip_site", "th_tip_site", "palm_imu")])
        log["gyro"].append([np.linalg.norm(d.sensor(f"{s}_gyro").data) for s in ("ff_tip_site", "th_tip_site", "palm_imu")])
        log["obj_z"].append(d.sensor("object_pos").data[2])

    r = ep.run(rec)
    t = np.array(log["t"])
    fig, ax = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
    for i, f in enumerate(FINGERS):
        ax[0].plot(t, np.array(log["normal"])[:, i], label=f)
        ax[1].plot(t, np.array(log["shear"])[:, i], label=f)
    for i, s in enumerate(("ff tip", "thumb tip", "palm")):
        ax[2].plot(t, np.array(log["acc"])[:, i], label=s)
        ax[3].plot(t, np.array(log["gyro"])[:, i], label=s)
    ax[4].plot(t, log["obj_z"], "k")
    for a_, yl in zip(ax, ("tactile normal (sum)", "tactile shear (sum |t|)", "|acc| m/s²", "|gyro| rad/s", "object z (m)")):
        a_.set_ylabel(yl, fontsize=8)
        for ph, t0 in r["phase_t"].items():
            a_.axvline(t0, color="grey", lw=0.6, ls="--")
    for ph, t0 in r["phase_t"].items():
        ax[0].text(t0, ax[0].get_ylim()[1], ph, fontsize=7, va="bottom")
    ax[0].legend(fontsize=7, ncol=4); ax[2].legend(fontsize=7, ncol=3)
    ax[4].set_xlabel("time (s)")
    fig.suptitle(f"{a.shape}, offset={tuple(a.offset)} -> label={r['label']} (rise {r['rise']:.3f} m)", fontsize=9)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(a.out, dpi=100)
    print(f"label={r['label']} -> {a.out}")


if __name__ == "__main__":
    main()
