"""Render a scripted grasp episode as an image strip (debugging the scene and grasp script).

Usage: python scripts/render_grasp.py [--shape box] [--closure 0.85] [--out outputs/grasp_strip.png]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from dexsense.sim.grasp import GraspEpisode, GraspParams
from dexsense.sim.scene import ObjectSpec, SceneConfig

SIZES = {"box": (0.025, 0.025, 0.03), "cylinder": (0.025, 0.04), "sphere": (0.03,), "capsule": (0.02, 0.02)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="box", choices=list(SIZES))
    ap.add_argument("--closure", type=float, default=1.0)
    ap.add_argument("--mass", type=float, default=0.15)
    ap.add_argument("--friction", type=float, default=0.8)
    ap.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0))
    ap.add_argument("--out", type=Path, default=Path("outputs/grasp_strip.png"))
    a = ap.parse_args()

    cfg = SceneConfig(obj=ObjectSpec(a.shape, SIZES[a.shape], a.mass, a.friction))
    ep = GraspEpisode(cfg, GraspParams(a.closure, tuple(a.offset)))
    rend_front = mujoco.Renderer(ep.m, 240, 320)
    cam_side = mujoco.MjvCamera()
    cam_side.lookat[:] = (0.0, 0.0, 0.08)
    cam_side.distance, cam_side.azimuth, cam_side.elevation = 0.45, 90.0, -10.0
    frames, last = [], {}

    def rec(phase, m, d):
        k = int(d.time / 0.75)
        if last.get("k") != k:
            last["k"] = k
            rend_front.update_scene(d, "cam_front")
            a_img = rend_front.render().copy()
            rend_front.update_scene(d, cam_side)
            frames.append((f"{phase} t={d.time:.1f}s", a_img, rend_front.render().copy()))

    r = ep.run(rec)
    n = len(frames)
    fig, ax = plt.subplots(2, n, figsize=(2.2 * n, 3.6))
    for i, (title, f1, f2) in enumerate(frames):
        ax[0, i].imshow(f1); ax[1, i].imshow(f2); ax[0, i].set_title(title, fontsize=7)
        ax[0, i].axis("off"); ax[1, i].axis("off")
    fig.suptitle(f"{a.shape} closure={a.closure} mass={a.mass} mu={a.friction} -> label={r['label']} rise={r['rise']:.3f} m", fontsize=9)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(a.out, dpi=110)
    print(f"label={r['label']} rise={r['rise']:.3f} -> {a.out}")


if __name__ == "__main__":
    main()
