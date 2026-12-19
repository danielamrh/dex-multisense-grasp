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

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from .scene import FINGERS, SceneConfig, load_model

GRASP_OFFSET = np.array([-0.02, 0.03])   # object xy relative to palm origin (palm frame, yaw = 0)
PALM_ABOVE_OBJ = 0.10                    # palm origin height above object center at grasp
MIN_PALM_Z = 0.15                        # thumb reaches 0.142 m below the palm in the open pose
LIFT = 0.10
SMART_CLOSURE = 1.3                      # regrasp "smart": squeeze harder (finger joints stay inside their limits)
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
    def run(self, recorder=None, snap_at: tuple[float, ...] = ()) -> dict:
        """Run the scripted episode. `recorder(phase_idx, model, data)` is called after every physics step.

        snap_at: times after lift start (s) at which a copy of the full simulation state is kept in
        result["snapshots"], e.g. to branch off a regrasp (see `retry`). Copies do not change the run."""
        m, d, p = self.m, self.d, self.p
        grasp = self.grasp_palm_pose()
        above = grasp + np.array([0, 0, 0.08])
        start = np.array([0.0, 0.0, self.cfg.mount_height])
        phase_t, table_contact, snaps = {}, {}, {}
        snap_steps = {int(round(c / m.opt.timestep)) - 1: c for c in snap_at}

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
                if name == "lift" and i in snap_steps:
                    snap = mujoco.MjData(m)
                    mujoco.mj_copyData(snap, m, d)
                    snaps[snap_steps[i]] = snap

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
                "phase_t": phase_t, "table_contact": table_contact, "grasp_palm": grasp, "snapshots": snaps}

    def squeeze(self, snap: mujoco.MjData, cut: float, pause: float = 0.0, closure: float = SMART_CLOSURE,
                ramp: float = 0.2, callback=None) -> dict:
        """React without letting go: from a snapshot taken `cut` s after lift start, close the fingers further (to `closure`
        within `ramp` s), optionally stop the lift for `pause` s meanwhile, then finish the scripted lift and hold.
        Label as in `run` (relative to the object's start position)."""
        m, p = self.m, self.p
        d = mujoco.MjData(m)
        mujoco.mj_copyData(d, m, snap)
        grasp = self.grasp_palm_pose()
        lifted = grasp + np.array([0, 0, LIFT])
        n_lift = int(round(DURATION["lift"] / m.opt.timestep))
        k0 = int(round(cut / m.opt.timestep))                  # lift steps already done
        t_start = d.time
        c0 = p.closure

        def fingers_at(t):
            a = min(1.0, (t - t_start) / ramp) if ramp > 0 else 1.0
            for j, v in finger_targets(c0 + a * (closure - c0)).items():
                d.ctrl[self.act[j]] = v

        def step():
            fingers_at(d.time)
            mujoco.mj_step(m, d)
            if callback is not None:
                callback(m, d)

        for _ in range(int(round(pause / m.opt.timestep))):     # mount target stays where it is
            step()
        for i in range(k0, n_lift):
            a = i / max(n_lift - 1, 1)
            self._mount_target_d(d, grasp + a * (lifted - grasp), p.yaw)
            step()
        for _ in range(int(round(DURATION["hold"] / m.opt.timestep))):
            step()
        obj = d.sensor("object_pos").data.copy()
        rise = obj[2] - self.obj0[2]
        in_hand = any({m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} == {m.body(f"{f}_tip").id, self.obj_body}
                      for f in FINGERS for c in d.contact[: d.ncon])
        return {"label": int(rise > 0.5 * LIFT and in_hand), "rise": float(rise)}

    def _mount_target_d(self, d: mujoco.MjData, palm_xyz: np.ndarray, yaw: float) -> None:
        h0 = self.cfg.mount_height
        for ax, v in zip(("mount_x", "mount_y", "mount_z"), (palm_xyz[0], palm_xyz[1], palm_xyz[2] - h0)):
            d.ctrl[self.act[ax]] = v
        d.ctrl[self.act["mount_yaw"]] = yaw

    def _touch_xy(self, d: mujoco.MjData) -> np.ndarray | None:
        """Object position felt by the hand: midpoint between the thumb contact and the mean contact of the other fingertips
        (thumb and fingers press on opposite sides; needs the thumb and >= 1 finger in contact, else None).
        The robot knows these points from its joint angles and fingertip tactile sensors."""
        m, pts = self.m, {}
        for f in FINGERS:
            tid = m.body(f"{f}_tip").id
            c = [k.pos[:2] for k in d.contact[: d.ncon] if {m.geom_bodyid[k.geom1], m.geom_bodyid[k.geom2]} == {tid, self.obj_body}]
            if c:
                pts[f] = np.mean(c, 0)
        others = [p for f, p in pts.items() if f != "th"]
        if "th" not in pts or not others:
            return None
        return 0.5 * (pts["th"] + np.mean(others, 0))

    def retry(self, snap: mujoco.MjData, params: GraspParams, smart: bool = False, callback=None) -> dict:
        """Abort the lift from a snapshot and grasp again: lower the object, open the hand, lift the palm clear,
        then a new scripted grasp at the object's current position (perception is assumed, as for the first grasp)
        with new grasp errors `params`. Label as in `run`, relative to the object's resting height after release.

        smart: the regrasp uses what the first attempt revealed. Before opening, the hand feels where the object is
        (`_touch_xy`); if that works, the new grasp is centred on the felt position instead of the camera estimate
        (no random position error, the touch estimate brings its own). It also squeezes harder (SMART_CLOSURE).
        callback(model, data) is called after every physics step (e.g. for rendering)."""
        m = self.m
        d = mujoco.MjData(m)
        mujoco.mj_copyData(d, m, snap)
        old = self.p
        cur = np.array([d.ctrl[self.act[a]] for a in ("mount_x", "mount_y", "mount_z")]) + np.array([0, 0, self.cfg.mount_height])
        yaw0 = float(d.ctrl[self.act["mount_yaw"]])
        down = cur.copy()
        down[2] = self.grasp_palm_pose()[2]                       # back to the height of the first grasp
        clear = down + np.array([0, 0, 0.08])

        def steps(dur, fn):
            n = int(round(dur / m.opt.timestep))
            for i in range(n):
                fn(i / max(n - 1, 1))
                mujoco.mj_step(m, d)
                if callback is not None:
                    callback(m, d)

        def mount(xyz, yaw):
            h0 = self.cfg.mount_height
            for ax, v in zip(("mount_x", "mount_y", "mount_z"), (xyz[0], xyz[1], xyz[2] - h0)):
                d.ctrl[self.act[ax]] = v
            d.ctrl[self.act["mount_yaw"]] = yaw

        def fingers(c):
            for j, v in finger_targets(c).items():
                d.ctrl[self.act[j]] = v

        steps(0.4, lambda a: mount(cur + a * (down - cur), yaw0))
        felt = self._touch_xy(d) if smart else None
        steps(0.5, lambda a: fingers(old.closure * (1 - a)))
        steps(0.5, lambda a: mount(down + a * (clear - down), yaw0))
        steps(0.3, lambda a: None)
        obj_rest = d.sensor("object_pos").data.copy()
        # new grasp at the current object position
        if smart:
            params = replace(params, closure=SMART_CLOSURE)
        target = obj_rest.copy()
        if felt is not None:
            target[:2] = felt
            params = replace(params, offset_xy=(0.0, 0.0))
        self.p, obj0 = params, self.obj0
        self.obj0 = target
        try:
            grasp = self.grasp_palm_pose()
        finally:
            self.p, self.obj0 = old, obj0
        above = grasp + np.array([0, 0, 0.08])
        steps(1.0, lambda a: mount(clear + a * (above - clear), yaw0 + a * (params.yaw - yaw0)))
        steps(DURATION["descend"], lambda a: mount(above + a * (grasp - above), params.yaw))
        steps(DURATION["grasp"], lambda a: fingers(params.closure * min(1.0, 1.5 * a)))
        lifted = grasp + np.array([0, 0, LIFT])
        steps(DURATION["lift"], lambda a: mount(grasp + a * (lifted - grasp), params.yaw))
        steps(DURATION["hold"], lambda a: None)
        obj = d.sensor("object_pos").data.copy()
        rise = obj[2] - obj_rest[2]
        bid = self.obj_body
        in_hand = False
        for f in FINGERS:
            tid = m.body(f"{f}_tip").id
            if any({m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} == {tid, bid} for c in d.contact[: d.ncon]):
                in_hand = True
        return {"label": int(rise > 0.5 * LIFT and in_hand), "rise": float(rise),
                "moved": float(np.linalg.norm(obj_rest[:2] - self.obj0[:2])), "felt": felt is not None,
                "felt_err": float(np.linalg.norm(felt - obj_rest[:2])) if felt is not None else float("nan")}
