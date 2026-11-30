"""Frames the door skill needs on the robot: the pelvis pose from DLIO, the head camera's pose with the waist turned, and whether a handle
is inside the camera's view.

Both head sensors (the Livox Mid-360 that DLIO runs on, and the D435) sit on the TORSO (config/sensor_mounts.yaml: parent torso_link; their
`xyz_pelvis` is given with the waist at zero). The door skill moves the waist (yaw, roll, pitch up to ~0.2 rad), so the torso - and with it
the lidar and the camera - turns relative to the pelvis. Two consequences handled here:

* DLIO's odometry is the pose of ITS body frame. Unless DLIO is configured with a lidar-to-base extrinsic, that is the lidar (or its IMU)
  frame, not the pelvis. `pelvis_from_lidar` gives T_odom_pelvis = T_odom_lidar * inv(T_pelvis_lidar(q_waist)), with T_pelvis_lidar(q) =
  T_pelvis_torso(q) * T_torso_lidar from the URDF waist chain and the mount. With the waist at 0.3 rad yaw, skipping this costs 0.3 rad of
  heading. Which frame DLIO really publishes is a DLIO launch parameter: set `localizer.frame` (lidar | pelvis) in autonomy.yaml after
  checking it on the robot (UNVERIFIED here).
* The camera's optical-to-pelvis pose follows the waist the same way (`camera_in_pelvis`), so a handle seen with the torso leaned back is
  placed correctly.

numpy + the URDF (kinematics.load_arm_chain); PyYAML only through sensors/mounts.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..geometry import quat_to_matrix
from ..manipulation.kinematics import DEFAULT_URDF, _axis_rotation, load_arm_chain
from ..pipeline.perception.sensing import camera_pose_from_mount


def torso_in_pelvis(waist_q) -> tuple:
    """(R, t) of torso_link in the pelvis frame for waist (yaw, roll, pitch) in rad, from the URDF chain."""
    chain = load_arm_chain(str(DEFAULT_URDF), "right")
    R, t = np.eye(3), np.zeros(3)
    for spec, q in zip(chain.joints[:3], waist_q):
        t = t + R @ spec.pos
        R = R @ spec.rot @ _axis_rotation(spec.axis, float(q))
    return R, t


def _pitch_down(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])


def _mount_rotation(roll_deg: float, pitch_down_deg: float, yaw_deg: float) -> np.ndarray:
    """= sensors.mounts.mount_rotation (Rz(yaw) Ry(pitch_down) Rx(roll)); imported lazily to keep this module's imports light."""
    from ..sensors.mounts import mount_rotation

    return mount_rotation(roll_deg, pitch_down_deg, yaw_deg)


@dataclass(frozen=True)
class SensorMount:
    """A sensor on the torso, given in the pelvis frame with the waist at zero (sensor_mounts.yaml convention)."""

    xyz_pelvis: tuple
    pitch_down_deg: float
    roll_deg: float = 0.0                # 180 = upside down (the real Mid-360, user report 2026-11-26); same convention as sensor_mounts.yaml
    yaw_deg: float = 0.0

    def in_pelvis(self, waist_q, optical: bool = False) -> tuple:
        """(R, t) of the sensor frame (x forward; or the optical frame x right, y down, z forward) in the pelvis frame at `waist_q`."""
        plain = self.roll_deg == 0.0 and self.yaw_deg == 0.0
        if optical and plain:
            p0 = camera_pose_from_mount(self.xyz_pelvis, math.radians(self.pitch_down_deg))
            R0, t0 = p0.rotation_matrix(), np.asarray(p0.position, float)
        elif optical:
            from ..sensors.mounts import OPTICAL_IN_LINK

            R0, t0 = _mount_rotation(self.roll_deg, self.pitch_down_deg, self.yaw_deg) @ OPTICAL_IN_LINK, np.asarray(self.xyz_pelvis, float)
        else:
            R0 = _pitch_down(self.pitch_down_deg) if plain else _mount_rotation(self.roll_deg, self.pitch_down_deg, self.yaw_deg)
            t0 = np.asarray(self.xyz_pelvis, float)
        Rz, tz = torso_in_pelvis((0.0, 0.0, 0.0))
        Rq, tq = torso_in_pelvis(waist_q)
        R_ts, t_ts = Rz.T @ R0, Rz.T @ (t0 - tz)                  # sensor in the torso frame (fixed)
        return Rq @ R_ts, Rq @ t_ts + tq


def mounts_from_config(raw: dict, where: str = "robot") -> dict:
    """{"mid360": SensorMount, "d435": SensorMount, ...} from the parsed sensor_mounts.yaml. where="robot" applies each frame's `robot:`
    overrides (the inverted Mid-360: roll 180); "sim" = the asset frames (the simulator un-rolls its inverted lidar itself)."""
    if where not in ("robot", "sim"):
        raise ValueError("where must be robot or sim")
    out = {}
    for k, f0 in raw["frames"].items():
        f = {**f0, **((f0.get("robot") or {}) if where == "robot" else {})}
        out[k] = SensorMount(tuple(float(v) for v in f["xyz_pelvis"]), float(f["pitch_down_deg"]), float(f.get("roll_deg", 0.0)),
                             float(f.get("yaw_deg", 0.0)))
    return out


@dataclass(frozen=True)
class PelvisPose:
    x: float
    y: float
    yaw: float
    z: float
    R: np.ndarray            # full rotation pelvis -> odom
    stamp: float
    healthy: bool
    sigma_xy_m: float        # sqrt of the larger x/y variance reported by DLIO

    def planar(self) -> tuple:
        return (self.x, self.y, self.yaw)

    def roll_pitch(self) -> tuple:
        R = self.R
        return math.atan2(R[2, 1], R[2, 2]), math.asin(max(-1.0, min(1.0, -R[2, 0])))


def pelvis_from_lidar(est, waist_q, lidar: SensorMount, frame: str = "lidar") -> PelvisPose | None:
    """Pelvis pose in DLIO's odom frame from a LocalizerEstimate (`frame` = what DLIO publishes: "lidar" or "pelvis").
    Uses: est.pose (position, quaternion), est.variance[0:2] (x, y), est.healthy, est.stamp. None for a missing estimate."""
    if est is None:
        return None
    R_ol = est.pose.rotation_matrix()
    t_ol = np.asarray(est.pose.position, float)
    if frame == "pelvis":
        R_op, t_op = R_ol, t_ol
    elif frame == "lidar":
        R_pl, t_pl = lidar.in_pelvis(waist_q)
        R_op = R_ol @ R_pl.T
        t_op = t_ol - R_op @ t_pl
    else:
        raise ValueError("localizer frame must be lidar or pelvis")
    yaw = math.atan2(R_op[1, 0], R_op[0, 0])
    var = est.variance
    return PelvisPose(float(t_op[0]), float(t_op[1]), yaw, float(t_op[2]), R_op, float(est.stamp), bool(est.healthy),
                      math.sqrt(max(float(var[0]), float(var[1]), 0.0)))


@dataclass(frozen=True)
class CameraModel:
    width: int
    height: int
    hfov_deg: float
    min_range_m: float = 0.28
    max_range_m: float = 4.0

    @property
    def f(self) -> float:
        return (self.width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)

    @property
    def vfov_deg(self) -> float:
        return 2.0 * math.degrees(math.atan((self.height / 2.0) / self.f))


def project(cam: CameraModel, R_pc, t_pc, p_pelvis, margin_px: float = 4.0):
    """Pixel (u, v) and depth of a pelvis-frame point, or None when it is behind, out of range or outside the image (minus margin)."""
    q = np.asarray(R_pc).T @ (np.asarray(p_pelvis, float) - np.asarray(t_pc))
    if q[2] < cam.min_range_m or q[2] > cam.max_range_m:
        return None
    u = cam.f * q[0] / q[2] + (cam.width - 1) / 2.0
    v = cam.f * q[1] / q[2] + (cam.height - 1) / 2.0
    if not (margin_px <= u <= cam.width - 1 - margin_px and margin_px <= v <= cam.height - 1 - margin_px):
        return None
    return float(u), float(v), float(q[2])


def bar_visible(cam: CameraModel, mount: SensorMount, waist_q, bar_centre_pelvis, bar_axis_pelvis=(0, 0, 1), bar_len: float = 0.12) -> str:
    """"" when both ends of the bar project inside the image within the depth range at this waist pose, else the reason."""
    R, t = mount.in_pelvis(waist_q, optical=True)
    c = np.asarray(bar_centre_pelvis, float)
    a = np.asarray(bar_axis_pelvis, float)
    for end in (c + a * bar_len / 2, c - a * bar_len / 2):
        if project(cam, R, t, end) is None:
            q = R.T @ (end - t)
            return (f"handle end ({end[0]:.2f}, {end[1]:.2f}, {end[2]:.2f}) m (pelvis frame) is outside the camera view "
                    f"(optical x {q[0]:.2f}, y {q[1]:.2f}, depth {q[2]:.2f} m)")
    return ""


def visible_distances(cam: CameraModel, mount: SensorMount, handle_height_m: float, pelvis_height_m: float, waist_pitch: float = 0.0,
                      lateral_m: float = 0.0, d_range=(0.2, 2.5), step: float = 0.01) -> tuple:
    """(nearest, farthest) horizontal pelvis-to-bar distance (m) at which a 12 cm vertical bar at `handle_height_m` above the floor,
    straight ahead (+ `lateral_m` to the left), is fully in view with the waist pitched by `waist_pitch` (rad; negative = leaning back on
    the G1 URDF). (nan, nan) when never."""
    ok = [d for d in np.arange(d_range[0], d_range[1], step)
          if not bar_visible(cam, mount, (0.0, 0.0, waist_pitch), (d, lateral_m, handle_height_m - pelvis_height_m))]
    return (float(min(ok)), float(max(ok))) if ok else (math.nan, math.nan)
