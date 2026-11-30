"""Sensor mounts: one file (config/sensor_mounts.yaml) for the simulator and for the stack's extrinsics.

Pure Python + numpy. Frames are given in the pelvis frame of the standing robot; the stack works in a ground-referenced body frame
(origin on the floor under the pelvis, x forward, z up), so every pose here takes the standing pelvis height.
The camera convention is converted in ONE place: `OPTICAL_FROM_USD` (a USD / Isaac camera looks along -z with +y up; the stack's
optical frame is x right, y down, z forward, as RealSense and OpenCV use).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from humanoid_arc_bme.onboard.pipeline.interfaces import Intrinsics, Pose
from humanoid_arc_bme.onboard.pipeline.perception.sensing import DepthNoise, camera_pose_from_mount, matrix_to_quat

from humanoid_arc_bme.onboard.paths import CONFIG_DIR

DEFAULT = CONFIG_DIR / "sensor_mounts.yaml"
OPTICAL_FROM_USD = np.diag([1.0, -1.0, -1.0])        # p_optical = OPTICAL_FROM_USD @ p_usd_camera (its own inverse)
# A camera prim placed in a link frame (x forward, y left, z up) so that it looks along the link's +x: columns are the USD camera's
# axes (x right, y up, z backward) expressed in the link frame.
USD_CAMERA_IN_LINK = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def usd_depth_to_optical(points_usd: np.ndarray) -> np.ndarray:
    """(N, 3) points in a USD camera frame -> the optical frame (x right, y down, z forward)."""
    return np.asarray(points_usd, float) @ OPTICAL_FROM_USD.T


def intrinsics_from_fov(width: int, height: int, hfov_deg: float) -> Intrinsics:
    """Square pixels, principal point at the image centre in the pixel-centre convention (cx = (W - 1) / 2)."""
    f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return Intrinsics(f, f, (width - 1) / 2.0, (height - 1) / 2.0, width, height)


# The optical frame (x right, y down, z forward) in a sensor link frame (x forward, y left, z up): columns are the optical axes.
OPTICAL_IN_LINK = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
WHERE = ("sim", "robot", "sim_sonic")


def mount_rotation(roll_deg: float = 0.0, pitch_down_deg: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    """Rotation of a sensor frame in its parent (pelvis) frame: R = Rz(yaw) Ry(pitch_down) Rx(roll), i.e. turn left by yaw, tip the x axis
    down by pitch_down, then roll about the sensor's OWN x axis. pitch_down_deg keeps its meaning (the x axis below horizontal) for any roll.
    An upside-down sensor is roll 180 (z down, y right): the Mid-360 on our G1 (user report 2026-11-26) and the simulator's "inverted"
    mount (isaac/sensors.py: RotateX 180 inside mid360_link)."""
    r, p, y = (math.radians(float(v)) for v in (roll_deg, pitch_down_deg, yaw_deg))
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(r), -math.sin(r)], [0.0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def frame_rotation(f: dict) -> np.ndarray:
    """mount_rotation of one parsed frame entry (roll_deg / yaw_deg optional, default 0: old files keep their meaning)."""
    return mount_rotation(float(f.get("roll_deg", 0.0)), float(f["pitch_down_deg"]), float(f.get("yaw_deg", 0.0)))


def lidar_pose_from_mount(xyz, roll_deg: float = 0.0, pitch_down_deg: float = 0.0, yaw_deg: float = 0.0) -> Pose:
    """lidar -> body pose (p_body = R p_lidar + t) from a mount position (ground-referenced body frame) and the full rotation."""
    return Pose(tuple(float(v) for v in xyz), tuple(float(v) for v in matrix_to_quat(mount_rotation(roll_deg, pitch_down_deg, yaw_deg))))


def optical_pose_from_mount(xyz, roll_deg: float = 0.0, pitch_down_deg: float = 0.0, yaw_deg: float = 0.0) -> Pose:
    """optical -> body pose of a camera with the full mount rotation (roll 0, yaw 0 = sensing.camera_pose_from_mount)."""
    R = mount_rotation(roll_deg, pitch_down_deg, yaw_deg) @ OPTICAL_IN_LINK
    return Pose(tuple(float(v) for v in xyz), tuple(float(v) for v in matrix_to_quat(R)))


@dataclass(frozen=True)
class Mounts:
    raw: dict

    def frame(self, name: str, where: str | None = None) -> dict:
        """One frame entry. where="robot" applies the entry's `robot:` overrides (the real robot differs from the asset, e.g. the inverted
        Mid-360); None / "sim" = the asset values the simulator builds its sensors from."""
        f = dict(self.raw["frames"][name])
        over = f.pop("robot", None) or {}
        if where == "robot":
            f.update(over)
        elif where not in (None, "sim", "sim_sonic"):          # sim_sonic: the sim asset's frames, SONIC's standing height
            raise ValueError(f"where must be one of {WHERE}")
        return f

    def pelvis_height(self, where: str = "robot") -> float:
        return float(self.raw["pelvis_height_m"][where])

    def camera_pose(self, name: str, where: str = "robot") -> Pose:
        """Optical-to-body pose of a camera for a robot standing at its nominal height (what the stack uses as extrinsics)."""
        f = self.frame(name, where)
        x, y, z = f["xyz_pelvis"]
        if float(f.get("roll_deg", 0.0)) == 0.0 and float(f.get("yaw_deg", 0.0)) == 0.0:
            return camera_pose_from_mount((x, y, z + self.pelvis_height(where)), math.radians(f["pitch_down_deg"]))
        return optical_pose_from_mount((x, y, z + self.pelvis_height(where)), f.get("roll_deg", 0.0), f["pitch_down_deg"], f.get("yaw_deg", 0.0))

    def lidar_pose(self, where: str = "robot") -> Pose:
        """Lidar-to-body pose: the mount position above the ground and the full mount rotation (roll 180 on the real robot: inverted).
        "sim" stays the asset's upright frame: the simulator un-rolls its inverted lidar itself (isaac/sensors.py lidar_frame)."""
        f = self.frame("mid360", where)
        x, y, z = f["xyz_pelvis"]
        return lidar_pose_from_mount((x, y, z + self.pelvis_height(where)), f.get("roll_deg", 0.0), f["pitch_down_deg"], f.get("yaw_deg", 0.0))

    def lidar_vfov_deg(self) -> tuple:
        """(lowest, highest) ray elevation in the lidar's OWN frame (Mid-360: -7..+52 deg, the asset profile; OPENED datasheet class)."""
        v = self.raw["lidar"].get("vfov_deg", (-7.0, 52.0))
        return float(v[0]), float(v[1])

    def intrinsics(self, name: str) -> Intrinsics:
        c = self.raw["cameras"][name]
        return intrinsics_from_fov(int(c["width"]), int(c["height"]), float(c["hfov_deg"]))

    def depth_noise(self) -> DepthNoise:
        return DepthNoise(**{k: float(v) for k, v in self.raw["depth_noise"].items()})

    def autonomy_overrides(self, where: str = "robot") -> dict:
        """The keys of config/autonomy.yaml that describe geometry, taken from this file (so there is one source)."""
        d, m = self.frame("d435", where), self.frame("mid360", where)
        h = self.pelvis_height(where)
        return {"pelvis_height_m": h, "camera": {"mount_torso_xyz": list(d["xyz_pelvis"]), "pitch_down_deg": d["pitch_down_deg"],
                                                  "width": self.raw["cameras"]["d435"]["width"], "height": self.raw["cameras"]["d435"]["height"],
                                                  "fps": self.raw["cameras"]["d435"]["rate_hz"]},
                "lidar": {"enabled": True, "mount_xyz": [m["xyz_pelvis"][0], m["xyz_pelvis"][1], m["xyz_pelvis"][2] + h], "pitch_down_deg": m["pitch_down_deg"],
                          "roll_deg": float(m.get("roll_deg", 0.0)), "yaw_deg": float(m.get("yaw_deg", 0.0)),
                          "mounts_where": "sim" if where == "sim_sonic" else where}}         # inside "lidar": isaac/session.py merges only these sections; build_door reads it


def load_mounts(path=None) -> Mounts:
    import yaml

    raw = yaml.safe_load(Path(path or DEFAULT).read_text())
    tags = ("ASSET", "PLACEHOLDER", "MEASURED", "USER-REPORTED")
    for name, f0 in raw["frames"].items():
        over = f0.get("robot") or {}
        unknown = set(over) - {"xyz_pelvis", "roll_deg", "pitch_down_deg", "yaw_deg", "tag"}
        if unknown:
            raise ValueError(f"sensor_mounts: frame {name}: unknown robot override keys {sorted(unknown)}")
        for f in (f0, {**f0, **over}):
            if len(f["xyz_pelvis"]) != 3 or not all(math.isfinite(float(v)) for v in f["xyz_pelvis"]) or not -90.0 <= float(f["pitch_down_deg"]) <= 90.0:
                raise ValueError(f"sensor_mounts: bad frame {name}")
            for k in ("roll_deg", "yaw_deg"):
                if not (math.isfinite(float(f.get(k, 0.0))) and -180.0 <= float(f.get(k, 0.0)) <= 180.0):
                    raise ValueError(f"sensor_mounts: frame {name}: {k} must be within -180..180")
            if f["tag"] not in tags:
                raise ValueError(f"sensor_mounts: frame {name} needs a tag {tags}")
    v = raw.get("lidar", {}).get("vfov_deg")
    if v is not None and not (len(v) == 2 and -90.0 <= float(v[0]) < float(v[1]) <= 90.0):
        raise ValueError("sensor_mounts: lidar.vfov_deg must be [low, high] within -90..90")
    return Mounts(raw)


def link_rotation_for_pitch(pitch_down_deg: float) -> np.ndarray:
    """Rotation of a sensor frame (x forward) pitched down by the angle, in its parent frame."""
    a = math.radians(pitch_down_deg)
    return np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])


def quat_of(R: np.ndarray) -> tuple:
    return matrix_to_quat(np.asarray(R, float))
