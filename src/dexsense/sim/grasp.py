"""Scripted top-down grasp episode: reach -> descend -> grasp -> lift -> hold, with stability label.

Grasp geometry (measured, palm frame -> world with palm facing down, fingers along +x):
  thumb rotated under the palm (thj0=1.4) hangs at x ~ -0.08 m and closes towards +x via thj2/thj3;
  fingers curl from +x towards -x. Thumb hangs at y ~ +0.05, so the pinch point is offset in y as well: (-0.02, +0.03), ~0.10 m below.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .scene import FINGERS, SceneConfig, load_model

GRASP_OFFSET = np.array([-0.02, 0.03])   # found by grid search (box + cylinder lift)   # object xy relative to palm origin (palm frame, yaw=0)
PALM_ABOVE_OBJ = 0.10                    # palm origin height above object center at grasp
MIN_PALM_Z = 0.13                        # keep thumb off the table
LIFT = 0.10
PHASES = ("reach", "grasp", "lift", "hold")
DURATION = {"reach": 1.5, "descend": 1.0, "grasp": 1.2, "lift": 1.5, "hold": 3.0}


@dataclass
class GraspParams:
    closure: float = 1.0           # finger target; beyond the contact level -> squeeze force
    offset_xy: tuple[float, float] = (0.0, 0.0)   # grasp position error (m)
    height_err: float = 0.0        # grasp height error (m)
    yaw: float = 0.0               # hand yaw (rad)


def finger_targets(closure: float) -> dict[str, float]:
    q = {}
    for f in ("ff", "mf", "rf"):
        q.update({f"{f}j0": 0.0, f"{f}j1": 1.2 * closure, f"{f}j2": 1.0 * closure, f"{f}j3": 0.8 * closure})
    q.update({"thj0": 1.39, "thj1": 0.5, "thj2": -0.1 + 1.3 * closure, "thj3": -0.1 + 0.9 * closure})
    return q


class GraspEpisode:
    def __init__(self, cfg: SceneConfig, params: GraspParams):
        self.cfg, self.p = cfg, params
        self.m = load_model(cfg)
        self.d = mujoco.MjData(self.m)
        self.act = {self.m.joint(self.m.actuator_trnid[i, 0]).name: i for i in range(self.m.nu)}
        mujoco.mj_forward(self.m, self.d)
        self.obj0 = self.d.sensor("object_pos").data.copy()

    # --- control helpers -------------------------------------------------------------------
    def _mount_target(self, palm_xyz: np.ndarray, yaw: float) -> None:
        h0 = self.cfg.mount_height
        for ax, v in zip(("mount_x", "mount_y", "mount_z"), (palm_xyz[0], palm_xyz[1], palm_xyz[2] - h0)):
            self.d.ctrl[self.act[ax]] = v
        self.d.ctrl[self.act["mount_yaw"]] = yaw

    def _fingers(self, closure: float) -> None:
        for j, v in finger_targets(closure).items():
            self.d.ctrl[self.act[j]] = v

    def grasp_palm_pose(self) -> np.ndarray:
        c, s = np.cos(self.p.yaw), np.sin(self.p.yaw)
        off = np.array([[c, -s], [s, c]]) @ GRASP_OFFSET
        xy = self.obj0[:2] - off + np.asarray(self.p.offset_xy)
        z = max(self.obj0[2] + PALM_ABOVE_OBJ + self.p.height_err, MIN_PALM_Z)
        return np.array([xy[0], xy[1], z])

    # --- run ------------------------------------------------------------------------------------
    def run(self, recorder=None) -> dict:
        """Run the scripted episode. `recorder(phase, model, data)` is called every physics step."""
        m, d, p = self.m, self.d, self.p
        grasp = self.grasp_palm_pose()
        above = grasp + np.array([0, 0, 0.08])
        start = np.array([0.0, 0.0, self.cfg.mount_height])
        phase_t = {}

        def step_phase(name, dur, fn):
            phase_t[name] = d.time
            n = int(dur / m.opt.timestep)
            for i in range(n):
                fn(i / max(n - 1, 1))
                mujoco.mj_step(m, d)
                if recorder is not None:
                    recorder(name if name != "descend" else "reach", m, d)

        step_phase("reach", DURATION["reach"], lambda a: (self._mount_target(start + a * (above - start), p.yaw * a), self._fingers(0.0)))
        step_phase("descend", DURATION["descend"], lambda a: self._mount_target(above + a * (grasp - above), p.yaw))
        step_phase("grasp", DURATION["grasp"], lambda a: self._fingers(p.closure * min(1.0, 1.5 * a)))
        lifted = grasp + np.array([0, 0, LIFT])
        step_phase("lift", DURATION["lift"], lambda a: self._mount_target(grasp + a * (lifted - grasp), p.yaw))
        step_phase("hold", DURATION["hold"], lambda a: None)

        obj = d.sensor("object_pos").data.copy()
        rise = obj[2] - self.obj0[2]
        in_hand = any(self._touching(f"{f}_tip") for f in FINGERS)
        label = int(rise > 0.5 * LIFT and in_hand)
        return {"label": label, "rise": rise, "phase_t": phase_t, "obj_final": obj}

    def _touching(self, body: str) -> bool:
        bid, oid = self.m.body(body).id, self.m.body("object").id
        for c in self.d.contact[: self.d.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if {b1, b2} == {bid, oid}:
                return True
        return False
