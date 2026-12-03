"""Scripted top-down grasp episode: settle -> reach -> descend -> grasp -> lift -> hold, with stability label.

Grasp geometry (measured, palm frame -> world with palm facing down, fingers along +x):
  thumb rotated under the palm (thj0=1.39) hangs at x ~ -0.08 m, y ~ +0.05 m and closes towards +x
  via thj2/thj3; fingers curl from +x towards -x. Pinch point: object at (-0.02, +0.03) m from the
  palm origin (grid search), ~0.10 m below it.
  In the open pose the thumb reaches 0.142 m below the palm origin -> MIN_PALM_Z = 0.15 keeps it off
  the table (contacts are still monitored per phase: `table_contact` in the result).

The hand starts in the open pose (qpos = ctrl = open targets), and the first SETTLE seconds are
simulated without recording so the object comes to rest.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .scene import FINGERS, SceneConfig, load_model

GRASP_OFFSET = np.array([-0.02, 0.03])   # object xy relative to palm origin (palm frame, yaw = 0)
PALM_ABOVE_OBJ = 0.10                    # palm origin height above object center at grasp
MIN_PALM_Z = 0.15                        # thumb reaches 0.142 m below the palm in the open pose
LIFT = 0.10
SETTLE = 0.3
PHASES = ("reach", "descend", "grasp", "lift", "hold")
DURATION = {"reach": 1.5, "descend": 1.0, "grasp": 1.2, "lift": 1.5, "hold": 3.0}


@dataclass
class GraspParams:
    closure: float = 1.0                          # finger target; beyond contact level -> squeeze force
    offset_xy: tuple[float, float] = (0.0, 0.0)   # grasp position error (m, world frame)
    height_err: float = 0.0                       # grasp height error (m)
    yaw: float = 0.0                              # hand yaw (rad)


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
        m, d = self.m, self.d
        self.act = {m.joint(m.actuator_trnid[i, 0]).name: i for i in range(m.nu)}
        self.hand_bodies = self._subtree(m.body("palm").id)
        self.table_geom = m.geom("table").id
        self.obj_body = m.body("object").id

        # start in the open pose: joint angles and position targets agree -> no start-up jerk
        for j, v in finger_targets(0.0).items():
            d.qpos[m.joint(j).qposadr] = v
            d.ctrl[self.act[j]] = v
        mujoco.mj_forward(m, d)
        for _ in range(int(SETTLE / m.opt.timestep)):
            mujoco.mj_step(m, d)
        self.t0 = d.time
        self.obj0 = d.sensor("object_pos").data.copy()

    def _subtree(self, root: int) -> set[int]:
        out = {root}
        for b in range(self.m.nbody):
            p = b
            while p != 0:
                if p == root:
                    out.add(b)
                    break
                p = self.m.body_parentid[p]
        return out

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

    # --- contact queries ------------------------------------------------------------------------
    def _hand_table_contact(self) -> bool:
        m, d = self.m, self.d
        for c in d.contact[: d.ncon]:
            if self.table_geom in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self.table_geom else c.geom1
                if m.geom_bodyid[other] in self.hand_bodies:
                    return True
        return False

    def _touching(self, body: str) -> bool:
        bid = self.m.body(body).id
        for c in self.d.contact[: self.d.ncon]:
            if {self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]} == {bid, self.obj_body}:
                return True
        return False

    # --- run ------------------------------------------------------------------------------------
    def run(self, recorder=None) -> dict:
        """Run the scripted episode. `recorder(phase_idx, model, data)` is called after every physics step."""
        m, d, p = self.m, self.d, self.p
        grasp = self.grasp_palm_pose()
        above = grasp + np.array([0, 0, 0.08])
        start = np.array([0.0, 0.0, self.cfg.mount_height])
        phase_t, table_contact = {}, {}

        def step_phase(k, dur, fn):
            name = PHASES[k]
            phase_t[name] = d.time - self.t0
            table_contact[name] = 0
            n = int(round(dur / m.opt.timestep))
            for i in range(n):
                fn(i / max(n - 1, 1))
                mujoco.mj_step(m, d)
                table_contact[name] += self._hand_table_contact()
                if recorder is not None:
                    recorder(k, m, d)

        step_phase(0, DURATION["reach"], lambda a: self._mount_target(start + a * (above - start), p.yaw * a))
        step_phase(1, DURATION["descend"], lambda a: self._mount_target(above + a * (grasp - above), p.yaw))
        step_phase(2, DURATION["grasp"], lambda a: self._fingers(p.closure * min(1.0, 1.5 * a)))
        lifted = grasp + np.array([0, 0, LIFT])
        step_phase(3, DURATION["lift"], lambda a: self._mount_target(grasp + a * (lifted - grasp), p.yaw))
        lift_end_rise = d.sensor("object_pos").data[2] - self.obj0[2]
        step_phase(4, DURATION["hold"], lambda a: None)

        obj = d.sensor("object_pos").data.copy()
        rise = obj[2] - self.obj0[2]
        in_hand = any(self._touching(f"{f}_tip") for f in FINGERS)
        label = int(rise > 0.5 * LIFT and in_hand)
        return {"label": label, "rise": float(rise), "rise_lift_end": float(lift_end_rise),
                "phase_t": phase_t, "table_contact": table_contact, "grasp_palm": grasp}
