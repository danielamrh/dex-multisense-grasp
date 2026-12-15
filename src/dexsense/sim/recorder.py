"""Record one grasp episode at fixed sensor rates (physics runs at 500 Hz).

Stored raw and noise-free; sensor noise / dropout is applied at training time so it can be varied.

| stream     | rate   | shape per sample            | sampling                                   |
|------------|--------|-----------------------------|--------------------------------------------|
| proprio    | 100 Hz | 56 = hand q(16) qd(16) target(16) + mount q(4) target(4) | instantaneous |
| tactile    | 100 Hz | (4 fingers, 16 taxels, 3)   | mean over the 5 physics steps (sensor filter) |
| imu        | 250 Hz | (5 sites, 6) acc(3)+gyro(3) | mean over 2 steps (anti-alias, like an IMU DLPF) |
| ft         | 100 Hz | 6 = wrist force(3) torque(3), palm frame (x = down), N / Nm | mean over 5 steps |
| privileged | 100 Hz | 13 = obj pos rel. palm(3), obj quat(4), obj lin vel(3), obj ang vel(3) | instantaneous |
| camera     | 30 Hz  | RGB JPEG (default 96x96)    | rendered until the end of the lift phase   |

Every stream has its own timestamp array (s, relative to the end of settling) and a phase index.
"""

from __future__ import annotations

import io

import mujoco
import numpy as np
from PIL import Image

from .scene import FINGERS

HAND_JOINTS = [f"{f}j{i}" for f in FINGERS for i in range(4)]
MOUNT_JOINTS = ["mount_x", "mount_y", "mount_z", "mount_yaw"]
IMU_SITES = [f"{f}_tip_site" for f in FINGERS] + ["palm_imu"]
LIFT_PHASE = 3


class EpisodeRecorder:
    def __init__(self, m: mujoco.MjModel, t0: float, act: dict[str, int], cam_hz: float = 30.0,
                 cam_size: tuple[int, int] = (96, 96), render: bool = True, jpeg_quality: int = 90):
        self.m, self.t0, self.cam_hz, self.jpeg_quality = m, t0, cam_hz, jpeg_quality
        self.dt = m.opt.timestep
        self.n_tac = round(0.01 / self.dt)      # 100 Hz
        self.n_imu = round(0.004 / self.dt)     # 250 Hz
        self.qadr = np.array([m.joint(j).qposadr[0] for j in HAND_JOINTS + MOUNT_JOINTS])
        self.vadr = np.array([m.joint(j).dofadr[0] for j in HAND_JOINTS])
        self.act_idx = np.array([act[j] for j in HAND_JOINTS + MOUNT_JOINTS])
        self.tac_ids = [m.sensor(f"{f}_tactile").id for f in FINGERS]
        self.imu_ids = [(m.sensor(f"{s}_acc").id, m.sensor(f"{s}_gyro").id) for s in IMU_SITES]
        self.ft_ids = [m.sensor("wrist_force").id, m.sensor("wrist_torque").id]
        self.ft_acc = np.zeros(6)
        self.palm = m.body("palm").id
        self.obj = m.body("object").id
        self.renderer = mujoco.Renderer(m, cam_size[1], cam_size[0]) if render else None
        self.step = 0
        self.tac_acc = np.zeros((4, 16, 3))
        self.imu_acc = np.zeros((5, 6))
        self.next_cam = 0.0
        self.buf = {k: [] for k in ("t100", "ph100", "proprio", "tactile", "ft", "priv", "t250", "ph250", "imu",
                                    "tcam", "phcam", "cam")}

    def _sens(self, d, sid):
        a, n = self.m.sensor_adr[sid], self.m.sensor_dim[sid]
        return d.sensordata[a:a + n]

    def __call__(self, phase: int, m: mujoco.MjModel, d: mujoco.MjData) -> None:
        self.step += 1
        t = d.time - self.t0
        self.tac_acc += np.stack([self._sens(d, s).reshape(16, 3) for s in self.tac_ids])
        self.ft_acc += np.concatenate([self._sens(d, s) for s in self.ft_ids])
        self.imu_acc += np.stack([np.concatenate([self._sens(d, a), self._sens(d, g)]) for a, g in self.imu_ids])

        if self.step % self.n_imu == 0:
            self.buf["t250"].append(t); self.buf["ph250"].append(phase)
            self.buf["imu"].append(self.imu_acc / self.n_imu); self.imu_acc = np.zeros((5, 6))

        if self.step % self.n_tac == 0:
            b = self.buf
            b["t100"].append(t); b["ph100"].append(phase)
            b["tactile"].append(self.tac_acc / self.n_tac); self.tac_acc = np.zeros((4, 16, 3))
            b["ft"].append(self.ft_acc / self.n_tac); self.ft_acc = np.zeros(6)
            b["proprio"].append(np.concatenate([d.qpos[self.qadr[:16]], d.qvel[self.vadr], d.ctrl[self.act_idx[:16]],
                                                d.qpos[self.qadr[16:]], d.ctrl[self.act_idx[16:]]]))
            R = d.xmat[self.palm].reshape(3, 3)
            rel = R.T @ (d.xpos[self.obj] - d.xpos[self.palm])
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.obj, vel, 0)  # [ang, lin] world
            b["priv"].append(np.concatenate([rel, d.xquat[self.obj], vel[3:], vel[:3]]))

        if self.renderer is not None and phase <= LIFT_PHASE and t >= self.next_cam:
            self.next_cam += 1.0 / self.cam_hz
            self.renderer.update_scene(d, "cam_front")
            img = Image.fromarray(self.renderer.render())
            f = io.BytesIO(); img.save(f, format="JPEG", quality=self.jpeg_quality)
            self.buf["tcam"].append(t); self.buf["phcam"].append(phase); self.buf["cam"].append(f.getvalue())

    def arrays(self) -> dict[str, np.ndarray]:
        b = self.buf
        out = {
            "t100": np.asarray(b["t100"], np.float32), "phase100": np.asarray(b["ph100"], np.int8),
            "proprio": np.asarray(b["proprio"], np.float32), "tactile": np.asarray(b["tactile"], np.float32),
            "privileged": np.asarray(b["priv"], np.float32), "ft": np.asarray(b["ft"], np.float32),
            "t250": np.asarray(b["t250"], np.float32), "phase250": np.asarray(b["ph250"], np.int8),
            "imu": np.asarray(b["imu"], np.float32),
            "tcam": np.asarray(b["tcam"], np.float32), "phasecam": np.asarray(b["phcam"], np.int8),
        }
        lens = np.array([len(x) for x in b["cam"]], np.int64)
        out["cam_jpeg"] = np.frombuffer(b"".join(b["cam"]), np.uint8) if b["cam"] else np.zeros(0, np.uint8)
        out["cam_offsets"] = np.concatenate([[0], np.cumsum(lens)])
        return out

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()


def decode_frames(cam_jpeg: np.ndarray, cam_offsets: np.ndarray) -> np.ndarray:
    """(N, H, W, 3) uint8 from the concatenated JPEG buffer."""
    frames = [np.asarray(Image.open(io.BytesIO(cam_jpeg[a:b].tobytes())).convert("RGB"))
              for a, b in zip(cam_offsets[:-1], cam_offsets[1:])]
    return np.stack(frames) if frames else np.zeros((0, 0, 0, 3), np.uint8)
