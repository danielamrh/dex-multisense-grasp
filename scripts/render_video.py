"""Render GIFs of simulated grasps for the README (MuJoCo offscreen rendering, no display needed).

Three clips from the test episodes of Experiment F/F2 (ids 5000-7999):
  stable   a grasp that holds
  fail     a grasp that slips out of the hand
  regrasp  the predictor warns 0.15 s after lift start -> abort, feel the object, grasp again firmer

Usage:
    python scripts/render_video.py --frame 5000             # one still image to check the view
    python scripts/render_video.py stable 5003 fail 5011 regrasp 5020
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dexsense.sim.grasp import PHASES, GraspEpisode
from dexsense.sim.randomize import sample_episode
from dexsense.sim.scene import SceneConfig

OUT = Path("docs/media")
W, H, FPS = 480, 360, 15
SEED_BASE, RETRY_SEED, CUT = 1_000_000, 100_000_000, 0.15
PRED = Path("outputs/regrasp/pred")


def font(size: int):
    for f in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


F_BIG, F_SMALL = font(20), font(15)


def camera() -> mujoco.MjvCamera:
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = (0.0, 0.0, 0.13)
    c.distance, c.azimuth, c.elevation = 0.58, -50.0, -15.0
    return c


def predicted_stability(episode: int) -> dict[str, float]:
    """Seed-mean predicted probability of a stable grasp at 0.15 s (cached by regrasp_eval.py)."""
    import pandas as pd
    meta = pd.read_csv("data/sim_a/retry/cache/meta.csv")
    k = int(np.flatnonzero(meta.episode.to_numpy() == episode)[0])
    out = {}
    for v in ("proprio_reg", "ft_reg"):
        out[v] = float(np.mean([np.load(f)["p"][k] for f in sorted(PRED.glob(f"{v}_{CUT:.2f}_seed*.npz"))]))
    return out


class Clip:
    def __init__(self, m: mujoco.MjModel):
        self.r = mujoco.Renderer(m, H, W)
        self.cam = camera()
        self.frames: list[Image.Image] = []
        self.next = 0.0

    def __call__(self, d: mujoco.MjData, t: float, title: str, note: str = "", color=(255, 255, 255)) -> None:
        if t + 1e-9 < self.next:
            return
        self.next = t + 1 / FPS
        self.r.update_scene(d, self.cam)
        img = Image.fromarray(self.r.render())
        g = ImageDraw.Draw(img, "RGBA")
        g.rectangle((0, 0, W, 34), fill=(0, 0, 0, 150))
        g.text((10, 7), title, font=F_BIG, fill=(255, 255, 255))
        g.text((W - 70, 10), f"{t:4.1f} s", font=F_SMALL, fill=(220, 220, 220))
        if note:
            g.rectangle((0, H - 30, W, H), fill=(0, 0, 0, 150))
            g.text((10, H - 25), note, font=F_SMALL, fill=color)
        self.frames.append(img)

    def hold(self, n: int) -> None:
        self.frames += [self.frames[-1]] * n

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in self.frames]
        pal[0].save(path, save_all=True, append_images=pal[1:], duration=int(1000 / FPS), loop=0, optimize=True)
        print(f"wrote {path} ({len(pal)} frames, {path.stat().st_size / 1e6:.1f} MB)")


def episode(i: int) -> GraspEpisode:
    spec = sample_episode(SEED_BASE + i)
    return GraspEpisode(SceneConfig(obj=spec.obj), spec.grasp)


def first_grasp(i: int, label_note: bool, stop_at: float | None = None):
    """Run the first grasp; frames until `stop_at` seconds after lift start (None: whole episode)."""
    ep = episode(i)
    clip = Clip(ep.m)
    lift_t = {}

    def rec(k, m, d):
        t = d.time - ep.t0
        if PHASES[k] == "lift":
            lift_t.setdefault("t", t)
        if stop_at is not None and "t" in lift_t and t > lift_t["t"] + stop_at:
            return
        clip(d, t, f"grasp: {PHASES[k]}")

    r = ep.run(rec, snap_at=(stop_at,) if stop_at else ())
    if label_note:
        ok = r["label"] == 1
        clip.frames[-1:] = []
        clip.next = 0
        clip(ep.d, ep.d.time - ep.t0, "grasp: hold", "object held" if ok else "object slipped out: grasp failed",
             (120, 230, 120) if ok else (255, 120, 120))
        clip.hold(FPS * 2)
    return ep, clip, r


def render_simple(name: str, i: int) -> None:
    _, clip, r = first_grasp(i, True)
    clip.save(OUT / f"{name}.gif")


def render_regrasp(i: int) -> None:
    p = predicted_stability(i)
    ep, clip, r = first_grasp(i, False, stop_at=CUT)
    warn = f"model ({CUT:.2f} s after lift start): {100 * (1 - p['ft_reg']):.0f} % failure risk -> abort"
    clip.hold(0)
    for _ in range(FPS * 2):
        clip.frames.append(clip.frames[-1].copy())
        g = ImageDraw.Draw(clip.frames[-1], "RGBA")
        g.rectangle((0, H - 30, W, H), fill=(0, 0, 0, 170))
        g.text((10, H - 25), warn, font=F_SMALL, fill=(255, 200, 90))
    t0 = ep.d.time - ep.t0
    stage = {"n": 0}
    total = int(round((0.4 + 0.5 + 0.5 + 0.3 + 1.0 + 1.0 + 1.2 + 1.5 + 3.0) / ep.m.opt.timestep))
    names = [(0.4, "regrasp: put down, feel the object"), (0.9, "regrasp: open"), (1.7, "regrasp: move above felt position"),
             (3.7, "regrasp: grasp firmer"), (4.9, "regrasp: lift"), (99, "regrasp: hold")]
    snap = r["snapshots"][CUT]
    start = snap.time

    def cb(m, d):
        t = d.time - start
        title = next(n for lim, n in names if t <= lim)
        clip(d, t0 + t, title)

    clip.next = 0
    rr = ep.retry(snap, sample_episode(SEED_BASE + i + RETRY_SEED).grasp, smart=True, callback=cb)
    ok = rr["label"] == 1
    clip.next = 0
    last = clip.frames[-1].copy()
    g = ImageDraw.Draw(last, "RGBA")
    g.rectangle((0, H - 30, W, H), fill=(0, 0, 0, 170))
    g.text((10, H - 25), "regrasp succeeded" if ok else "regrasp failed", font=F_SMALL,
           fill=(120, 230, 120) if ok else (255, 120, 120))
    clip.frames += [last] * (FPS * 2)
    clip.save(OUT / "regrasp.gif")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", type=int, help="write one still image of this episode at lift start")
    ap.add_argument("clips", nargs="*", help="pairs: name episode")
    a = ap.parse_args()
    if a.frame is not None:
        ep = episode(a.frame)
        clip = Clip(ep.m)
        ep.run(lambda k, m, d: clip(d, d.time - ep.t0, PHASES[k]) if PHASES[k] == "lift" and not clip.frames else None)
        OUT.mkdir(parents=True, exist_ok=True)
        clip.frames[0].save(OUT / "frame_check.png")
        print("wrote", OUT / "frame_check.png")
        return
    for name, i in zip(a.clips[::2], map(int, a.clips[1::2])):
        render_regrasp(i) if name == "regrasp" else render_simple(name, i)


if __name__ == "__main__":
    main()
