"""Random sampling of objects and grasp parameters for experiment A.

Ranges are tuned for a roughly balanced stable/unstable label split (see docs/ablation_plan.md).
Object heights are 7-14 cm (cans, bottles, boxes): the palm cannot go below 0.15 m without the thumb
hitting the table, so shorter objects would fail trivially.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .grasp import GraspParams
from .scene import ObjectSpec

# capsule / ellipsoid / sphere tip over or roll away in this top-down pinch (0-17 % success in a
# 400-episode calibration run) -> they would make shape a trivial predictor; left out for now.
SHAPES = ("box", "cylinder")
SHAPE_P = (0.5, 0.5)


@dataclass
class Ranges:
    radius: tuple[float, float] = (0.018, 0.035)       # half-width / radius (m)
    half_height: tuple[float, float] = (0.035, 0.07)
    sphere_r: tuple[float, float] = (0.03, 0.045)
    mass: tuple[float, float] = (0.05, 0.4)            # kg, log-uniform
    friction: tuple[float, float] = (0.4, 1.2)
    table_xy: float = 0.04                             # object position on the table, +/- m
    offset_r: float = 0.03                             # grasp position error, radius of a disk (m)
    height_err: float = 0.02                           # +/- m
    hand_yaw: float = 0.4                              # +/- rad
    closure: tuple[float, float] = (0.7, 1.05)


@dataclass
class EpisodeSpec:
    seed: int
    obj: ObjectSpec
    grasp: GraspParams
    meta: dict = field(default_factory=dict)

    def flat(self) -> dict:
        o, g = asdict(self.obj), asdict(self.grasp)
        size = list(o.pop("size")) + [0.0] * (3 - len(self.obj.size))
        out = {"seed": self.seed, **{f"obj_{k}": v for k, v in o.items() if k not in ("pos", "rgba")},
               "obj_size0": size[0], "obj_size1": size[1], "obj_size2": size[2],
               "obj_x": self.obj.pos[0], "obj_y": self.obj.pos[1],
               **{f"grasp_{k}": v for k, v in g.items() if k != "offset_xy"},
               "grasp_dx": self.grasp.offset_xy[0], "grasp_dy": self.grasp.offset_xy[1]}
        return out


def sample_episode(seed: int, r: Ranges | None = None) -> EpisodeSpec:
    r = r or Ranges()
    rng = np.random.default_rng(seed)
    shape = str(rng.choice(SHAPES, p=SHAPE_P))
    rad = rng.uniform(*r.radius)
    hh = rng.uniform(*r.half_height)
    if shape == "box":
        size = (rad, rng.uniform(*r.radius), hh)
    elif shape == "cylinder":
        size = (rad, hh)
    elif shape == "capsule":
        size = (rad, max(hh - rad, 0.005))           # total half height = rad + half-length
    elif shape == "ellipsoid":
        size = (rad, rng.uniform(*r.radius), hh)
    else:
        size = (rng.uniform(*r.sphere_r),)
    mass = float(np.exp(rng.uniform(np.log(r.mass[0]), np.log(r.mass[1]))))
    rgba = tuple(float(v) for v in rng.uniform(0.15, 0.95, 3)) + (1.0,)
    obj = ObjectSpec(shape=shape, size=tuple(float(s) for s in size), mass=mass,
                     friction=float(rng.uniform(*r.friction)),
                     pos=tuple(float(v) for v in rng.uniform(-r.table_xy, r.table_xy, 2)),
                     yaw=float(rng.uniform(0, np.pi)), rgba=rgba)
    ang, rr = rng.uniform(0, 2 * np.pi), r.offset_r * np.sqrt(rng.uniform())
    grasp = GraspParams(closure=float(rng.uniform(*r.closure)),
                        offset_xy=(float(rr * np.cos(ang)), float(rr * np.sin(ang))),
                        height_err=float(rng.uniform(-r.height_err, r.height_err)),
                        yaw=float(rng.uniform(-r.hand_yaw, r.hand_yaw)))
    return EpisodeSpec(seed, obj, grasp)
