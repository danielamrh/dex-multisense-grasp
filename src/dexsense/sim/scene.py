"""MJCF scene for experiment A: Allegro right hand on a 4-DoF mount above a table, one object.

Sensors (raw, noise-free; noise is added in Python, MuJoCo's `noise` attribute is metadata only):
  - tactile: `mujoco.sensor.touch_grid` on each fingertip, 3 channels per taxel
             (normal, tangent, tangent) -> channel 0 alone = pressure sensor, all 3 = "magnetic" 3-axis
  - IMU:     accelerometer (incl. gravity) + gyro at each fingertip and at the palm
  - proprio: joint pos/vel of 16 hand joints + 4 mount joints (read from qpos/qvel, not sensors)
  - vision:  fixed external camera "cam_front" (rendered separately)
  - privileged: object pose (framepos/framequat), used only for labels and the upper-bound model

Hand orientation: palm faces down (-z), fingers point to +x. The palmar direction is +x in the
palm and finger frames (measured), so tactile sites use zaxis="-1 0 0" (touch_grid looks along -z).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ALLEGRO_DIR = REPO / "third_party" / "mujoco_menagerie" / "wonik_allegro"

FINGERS = ("ff", "mf", "rf", "th")
# fingertip capsule centers in the *_tip body frames (from the Menagerie collision classes)
TIP_CENTER = {"ff": 0.019, "mf": 0.019, "rf": 0.019, "th": 0.035}


@dataclass
class ObjectSpec:
    shape: str = "box"                      # box | cylinder | sphere | capsule | ellipsoid
    size: tuple[float, ...] = (0.03, 0.03, 0.03)   # MuJoCo geom size (half-extents / radius, half-length)
    mass: float = 0.15                       # kg
    friction: float = 0.8                    # sliding friction
    pos: tuple[float, float] = (0.0, 0.0)   # xy on table
    yaw: float = 0.0                         # rad
    rgba: tuple[float, float, float, float] = (0.85, 0.25, 0.2, 1.0)

    def half_height(self) -> float:
        s = self.size
        if self.shape in ("box", "ellipsoid"):
            return s[2]
        if self.shape == "cylinder":
            return s[1]
        if self.shape == "capsule":
            return s[0] + s[1]
        return s[0]  # sphere


@dataclass
class SceneConfig:
    taxel_grid: tuple[int, int] = (4, 4)
    taxel_fov: tuple[float, float] = (90.0, 60.0)   # deg, horizontal/vertical
    finger_kp: float = 1.0                           # Menagerie default
    mount_height: float = 0.25                       # initial palm height above table
    timestep: float = 0.002
    cam_size: tuple[int, int] = (128, 128)
    obj: ObjectSpec = field(default_factory=ObjectSpec)


def _hand_body(cfg: SceneConfig) -> str:
    """Menagerie right hand, re-oriented and with sensor sites added."""
    src = (ALLEGRO_DIR / "right_hand.xml").read_text()
    body = src[src.index("<worldbody>") + len("<worldbody>"): src.index("</worldbody>")]
    # palm faces down: +90 deg about world y  (palm x -> world -z, palm z -> world +x)
    body = body.replace('<body name="palm" quat="0 1 0 1"', '<body name="palm" quat="0.7071068 0 0.7071068 0"', 1)
    for f in FINGERS:
        tag = f'<body name="{f}_tip">'
        site = (f'{tag}\n<site name="{f}_tip_site" pos="0 0 {TIP_CENTER[f]}" zaxis="-1 0 0" '
                f'size="0.004" rgba="0 1 0 0.5" group="4"/>')
        body = body.replace(tag, site, 1)
    palm_site = ('<site name="palm_imu" pos="0.0111 0 -0.0475" zaxis="-1 0 0" size="0.004" '
                 'rgba="0 0 1 0.5" group="4"/>')
    # wrist F/T: the palm is welded to the mount, so a site in the palm reads the mount-hand interaction wrench
    wrist_site = '<site name="wrist_ft" pos="0 0 0" size="0.004" rgba="1 0 0 0.5" group="4"/>'
    body = body.replace('<geom class="palm_collision"/>', '<geom class="palm_collision"/>\n' + palm_site + wrist_site, 1)
    return body


def _section(src: str, tag: str) -> str:
    return src[src.index(f"<{tag}>") + len(tag) + 2: src.rindex(f"</{tag}>")]  # outermost (defaults nest)


def _object_xml(o: ObjectSpec) -> str:
    size = " ".join(f"{v:.4f}" for v in o.size)
    rgba = " ".join(f"{v:.3f}" for v in o.rgba)
    z = o.half_height() + 0.001
    return f"""
    <body name="object" pos="{o.pos[0]:.4f} {o.pos[1]:.4f} {z:.4f}" euler="0 0 {o.yaw:.4f}">
      <freejoint name="object_free"/>
      <geom name="object_geom" type="{o.shape}" size="{size}" mass="{o.mass:.4f}" rgba="{rgba}"
            friction="{o.friction:.3f} 0.005 0.0001" condim="4" priority="1"/>
      <site name="object_site" size="0.003" group="4"/>
    </body>"""


def build_xml(cfg: SceneConfig | None = None) -> str:
    cfg = cfg or SceneConfig()
    src = (ALLEGRO_DIR / "right_hand.xml").read_text()
    defaults = _section(src, "default")
    assets = _section(src, "asset")
    contact = _section(src, "contact")
    actuators = _section(src, "actuator").replace('<position kp="1"/>', "")
    defaults = defaults.replace('<position kp="1"/>', f'<position kp="{cfg.finger_kp}"/>')
    gx, gy = cfg.taxel_grid
    fx, fy = cfg.taxel_fov

    touch_sensors = "\n".join(
        f'''    <plugin name="{f}_tactile" plugin="mujoco.sensor.touch_grid" objtype="site" objname="{f}_tip_site">
      <config key="nchannel" value="3"/>
      <config key="size" value="{gx} {gy}"/>
      <config key="fov" value="{fx} {fy}"/>
      <config key="gamma" value="0"/>
    </plugin>''' for f in FINGERS)
    imu_sites = [f"{f}_tip_site" for f in FINGERS] + ["palm_imu"]
    imu_sensors = "\n".join(
        f'    <accelerometer name="{s}_acc" site="{s}"/>\n    <gyro name="{s}_gyro" site="{s}"/>' for s in imu_sites)

    w, h = cfg.cam_size
    return f"""<mujoco model="dexsense_grasp_scene">
  <compiler angle="radian" meshdir="{ALLEGRO_DIR.as_posix()}/assets" autolimits="true"/>
  <option timestep="{cfg.timestep}" cone="elliptic" impratio="10"/>
  <extension><plugin plugin="mujoco.sensor.touch_grid"/></extension>
  <visual><global offwidth="640" offheight="480"/><quality shadowsize="2048"/></visual>

  <default>
{defaults}
    <default class="mount">
      <joint type="slide" damping="20" armature="0.1"/>
      <position kp="4000" kv="200"/>
    </default>
  </default>

  <asset>
{assets}
    <texture type="2d" name="grid" builtin="checker" rgb1="0.55 0.5 0.45" rgb2="0.5 0.45 0.4" width="256" height="256"/>
    <material name="table" texture="grid" texrepeat="6 6"/>
  </asset>

  <worldbody>
    <light pos="0 -0.4 1.2" dir="0 0.3 -1" directional="true"/>
    <light pos="0.5 0.5 1.0" dir="-0.4 -0.4 -1" diffuse="0.3 0.3 0.3"/>
    <geom name="table" type="box" pos="0 0 -0.02" size="0.4 0.4 0.02" material="table" friction="0.8 0.005 0.0001"/>
    <camera name="cam_front" pos="0.45 -0.45 0.38" xyaxes="0.707 0.707 0 -0.36 0.36 0.86" fovy="45"/>

    <body name="mount" pos="0 0 {cfg.mount_height}">
      <joint name="mount_x" class="mount" axis="1 0 0" range="-0.2 0.2"/>
      <joint name="mount_y" class="mount" axis="0 1 0" range="-0.2 0.2"/>
      <joint name="mount_z" class="mount" axis="0 0 1" range="-0.25 0.15"/>
      <joint name="mount_yaw" type="hinge" axis="0 0 1" range="-3.1416 3.1416" damping="2" armature="0.01"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
{_hand_body(cfg)}
    </body>
{_object_xml(cfg.obj)}
  </worldbody>

  <contact>
{contact}
  </contact>

  <actuator>
{actuators}
    <position name="mount_x_a" joint="mount_x" class="mount" ctrlrange="-0.2 0.2"/>
    <position name="mount_y_a" joint="mount_y" class="mount" ctrlrange="-0.2 0.2"/>
    <position name="mount_z_a" joint="mount_z" class="mount" ctrlrange="-0.25 0.15"/>
    <position name="mount_yaw_a" joint="mount_yaw" kp="40" kv="4" ctrlrange="-3.1416 3.1416"/>
  </actuator>

  <sensor>
{touch_sensors}
{imu_sensors}
    <force name="wrist_force" site="wrist_ft"/>
    <torque name="wrist_torque" site="wrist_ft"/>
    <framepos name="object_pos" objtype="site" objname="object_site"/>
    <framequat name="object_quat" objtype="site" objname="object_site"/>
  </sensor>
</mujoco>"""


def load_model(cfg: SceneConfig | None = None):
    import mujoco

    return mujoco.MjModel.from_xml_string(build_xml(cfg))
