"""Glue between the door skill and the onboard stack: where the task, the handle, the pelvis pose, the permit and the guard exemption come from.

`DoorRunner` is built once (autonomy_main.build_door, from config/autonomy.yaml `door:`) and handed to the TaskExecutor. For each
"open the door" it re-reads the operator's door task file and the skill file, finds the handle, and builds a fresh DoorSkill.

* Pose: the localizer (DLIO, sensors/dlio.py) gives the pose of its own body frame; `pelvis_pose` converts it to the PELVIS with the measured
  waist (door_frames.pelvis_from_lidar). Fields used: pose (position, quaternion), variance x/y, healthy, stamp (arrival time; a pose older
  than DoorSkillConfig.no_pose_s is treated as missing). The skill works in DLIO's odom frame only (local: handle seen at the start,
  converted once, then DLIO's pose changes): no global map.
* Handle: `find_handle` runs perception/handle_detect.py on the newest depth frame with the camera placed by the waist-aware extrinsic
  (door_frames.SensorMount) when a mount is configured, else the frame's own `cam_to_body`; or the operator's `manual_handle` from the door
  task. On failure it returns the visible-distance band for the task's handle height (door_frames.visible_distances) as the reason.
* Permit (api/skill_permit.py) and exemption (pipeline/perception/skill_exemption.py): built only for a task the operator confirmed with
  relaxations; the door profile comes from its own file (config/g1_limits_door.yaml).

Dry run (`dry_run: true`): the skill runs on the live measured state and every command it computes is written to the JSONL log, but the
executor sends nothing (base 0, upper body left to SONIC) and no permit or exemption is ever issued.

numpy only (+ PyYAML for the files).
"""

from __future__ import annotations

import json
import math
import time
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..api.safety import Limits
from ..api.skill_permit import SkillPermit
from ..perception.handle_detect import depth_to_world, detect_handle
from .door import DoorObservation, DoorSkill, DoorSkillConfig, load_door_skill_config, pelvis_transform
from .door_frames import CameraModel, SensorMount, pelvis_from_lidar, visible_distances
from .door_task import DoorTask, load_door_task


def handle_from_depth(depth_frame, pose, pelvis_z=None, waist_q=None, mount: SensorMount | None = None, pelvis_height_m: float = 0.788,
                      roi_ahead_m: float = 1.0, handle_height_m: float = 1.0):
    """Handle estimate in the MAP/odom frame from one DepthFrame (RealSense SDK: metres, intrinsics from the device).

    Camera -> pelvis: `mount.in_pelvis(waist_q, optical=True)` when a mount is given (follows the waist), else the frame's `cam_to_body`
    (ground-referenced body frame, shifted down by `pelvis_height_m`). Pelvis -> map: planar `pose` (x, y, yaw) at height `pelvis_z`
    (None: `pelvis_height_m`, i.e. the map's z = 0 is the floor)."""
    if depth_frame is None or pose is None:
        return None
    K = depth_frame.intrinsics
    if mount is not None and waist_q is not None:
        R_pc, t_pc = mount.in_pelvis(waist_q, optical=True)
    else:
        R_pc = depth_frame.cam_to_body.rotation_matrix()
        t_pc = np.asarray(depth_frame.cam_to_body.position, float) - np.array([0.0, 0.0, pelvis_height_m])
    z = pelvis_height_m if pelvis_z is None else pelvis_z
    R_mp, t_mp = pelvis_transform(pose, 0.0, 0.0, z)
    R, t = R_mp @ R_pc, R_mp @ t_pc + t_mp
    depth = np.asarray(depth_frame.depth, float)
    pts = depth_to_world(np.where(np.isfinite(depth), depth, 0.0), K.fx, K.fy, K.cx, K.cy, R, t)
    floor = z - pelvis_height_m
    x, y, yaw = pose
    roi = np.array([x + roi_ahead_m * math.cos(yaw), y + roi_ahead_m * math.sin(yaw), floor + handle_height_m])
    return detect_handle(pts, roi, height_band=(floor + 0.6, floor + 1.5), camera_pos=t)


def manual_handle(task: DoorTask, pose, pelvis_z, pelvis_height_m: float):
    """The operator's measured handle (forward, left, height) relative to the robot at the start, in the map frame."""
    f, l, h = task.manual_handle
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    floor = 0.0 if pelvis_z is None else pelvis_z - pelvis_height_m
    centre = np.array([x + c * f - s * l, y + s * f + c * l, floor + h])
    return SimpleNamespace(center=centre, axis=np.array([0.0, 0.0, 1.0]), plane_normal=np.array([-c, -s, 0.0]), standoff_m=0.04,
                           kind="bar", orientation="vertical", length_m=0.12, source="manual")


class DoorRunner:
    def __init__(self, task_path, limits: Limits, cfg: DoorSkillConfig | None = None, cfg_path=None, dry_run: bool = False,
                 log_path=None, clock=time.time, profile_limits: Limits | None = None, localizer_frame: str = "lidar",
                 lidar_mount: SensorMount | None = None, camera_mount: SensorMount | None = None, camera: CameraModel | None = None):
        self.task_path = Path(task_path) if task_path is not None else None
        self.cfg_path = Path(cfg_path) if cfg_path is not None else None
        self._cfg = cfg
        self._cfg_last: DoorSkillConfig | None = None
        self.limits = limits                       # global S1: what the skill plans against without relaxations
        self.profile_limits = profile_limits       # the door profile (config/g1_limits_door.yaml), used only for a confirmed task
        self.dry_run = bool(dry_run)
        self.log_path = Path(log_path).expanduser() if log_path else None
        self.clock = clock
        self.localizer_frame = localizer_frame
        self.lidar_mount = lidar_mount or SensorMount((-0.0037, 0.0, 0.4602), 2.3, 180.0)   # sensor_mounts.yaml mid360, robot entry (inverted); build_door reads the file
        self.camera_mount = camera_mount
        self.camera = camera
        self.task_override: DoorTask | None = None        # tests / the offline dry run

    def task(self) -> DoorTask:
        if self.task_override is not None:
            return self.task_override
        if self.task_path is None:
            raise ValueError("no door task file configured")
        return load_door_task(self.task_path)

    def cfg(self) -> DoorSkillConfig:
        c = self._cfg if self._cfg is not None else (load_door_skill_config(self.cfg_path) if self.cfg_path is not None else DoorSkillConfig())
        self._cfg_last = c
        return c

    def cfg_cached(self) -> DoorSkillConfig:
        return self._cfg_last if self._cfg_last is not None else self.cfg()

    def new_skill(self, task: DoorTask, relax: bool = False, allow_reverse: bool = False) -> DoorSkill:
        """Without `relax` the skill plans against the global S1 limits (and refuses to walk below SONIC's minimum); with it, against the
        door profile. `allow_reverse` only with the operator's rear acknowledgement."""
        cfg = self.cfg()
        if allow_reverse:
            cfg = replace(cfg, allow_reverse=True)
        limits = self.profile_limits if (relax and self.profile_limits is not None) else self.limits
        return DoorSkill(task, cfg, limits)

    def pelvis_pose(self, est, waist_q):
        return pelvis_from_lidar(est, waist_q, self.lidar_mount, self.localizer_frame)

    def handle(self, depth_frame, pose, task: DoorTask, pelvis_z=None, waist_q=None):
        cfg = self.cfg_cached()
        return handle_from_depth(depth_frame, pose, pelvis_z, waist_q, self.camera_mount, cfg.pelvis_height_m,
                                 handle_height_m=task.handle_height_m)

    def find_handle(self, depth_frame, pose, pelvis_z, joints, task: DoorTask, quiet: bool = False):
        """(handle or None, reason). Order per task.handle_source: camera, manual, or camera then manual."""
        cfg = self.cfg_cached()
        waist = None if joints is None else [float(joints.get(n, 0.0)) for n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")]
        h = None
        if task.handle_source in ("camera", "camera_then_manual"):
            try:
                h = self.handle(depth_frame, pose, task, pelvis_z, waist)
            except Exception as exc:  # noqa: BLE001 - perception failure is "no handle", with the reason
                h = None
                if not quiet:
                    self.record("handle_error", {"error": f"{type(exc).__name__}: {exc}"})
            if h is not None:
                h.source = "camera"
                return h, ""
        if task.handle_source in ("manual", "camera_then_manual"):
            return manual_handle(task, pose, pelvis_z, cfg.pelvis_height_m), ""
        return None, self.visibility_hint(task, depth_frame is None)

    def visibility_hint(self, task: DoorTask, no_frame: bool) -> str:
        cfg = self.cfg_cached()
        if no_frame:
            return "no depth frame from the head camera"
        msg = "no door handle found in the depth image"
        if self.camera_mount is not None and self.camera is not None:
            near0, far0 = visible_distances(self.camera, self.camera_mount, task.handle_height_m, cfg.pelvis_height_m, 0.0)
            near1, far1 = visible_distances(self.camera, self.camera_mount, task.handle_height_m, cfg.pelvis_height_m, cfg.look_waist_pitch_rad)
            def band(a, b):
                return "never" if a != a else f"{a:.2f}-{b:.2f} m"
            msg += (f"; a {task.handle_height_m:.2f} m handle is in this camera's view at pelvis-to-handle distances {band(near0, far0)} "
                    f"(upright) / {band(near1, far1)} (leaning back {cfg.look_waist_pitch_rad:+.2f} rad): stand the robot there, or set "
                    "manual_handle in the door task")
        return msg

    def make_permit(self, skill: DoorSkill, cmd, now: float):
        """The skill permit for a confirmed (relaxed) task, once the plan has chosen a stance. None without the door profile."""
        if self.dry_run or not cmd.relax or self.profile_limits is None:
            return None
        cfg, task = skill.cfg, skill.task
        lim = self.profile_limits
        rear = 0.0
        if task.mode == "pull" and cmd.rear_clear_m and skill.geo is not None and getattr(skill, "cand", None) is not None:
            r = float(np.linalg.norm(np.asarray(skill.cand.stance_xy) - skill.geo.hinge))
            arc = r * (math.radians(task.open_target_deg) + cfg.max_lead_rad) + cfg.rear_budget_margin_m
            rear = min(float(cmd.rear_clear_m), arc)
        rear_speed = cfg.min_walk_mps if rear > 0 else 0.0
        return SkillPermit(task_id=uuid.uuid4().hex[:12], skill="door",
                           reason=f"door '{task.name}' ({task.mode}): door speed profile" + (f", reverse up to {rear:.2f} m" if rear else ""),
                           limits=lim, vx_min=-rear_speed if rear > 0 else 0.0, vx_max=lim.base_vel_max[0], vy_max=lim.base_vel_max[1],
                           wz_max=lim.base_vel_max[2], granted_at=now, ttl_s=cfg.permit_ttl_s, rear_budget_m=rear, rear_speed_max=rear_speed)

    def make_exemption(self, skill: DoorSkill, permit):
        """Guard exemption zones: the door leaf at the current estimated angle (+-half thickness + 3 cm) and the two jamb EDGES (5 cm of
        frame each, +-2 cm + 3 cm). Kept this small so a person beside the frame is still an obstacle (the spotter stands on the hinge side,
        >= 0.3 m from the frame: docs/door_robot_protocol.md)."""
        from ..pipeline.perception.skill_exemption import SkillExemption

        if skill is None or skill.geo is None or permit is None:
            return None
        g, t = skill.geo, skill.task
        th = float(getattr(skill, "_theta", 0.0) or 0.0)
        panel_end = g.hinge + g.rot(th) @ (g.u * t.door_width_m)
        post = 0.05
        zones = ((tuple(g.hinge), tuple(panel_end), t.door_thickness_m / 2.0),
                 (tuple(g.hinge - g.u * post), tuple(g.hinge), 0.02),
                 (tuple(g.hinge + g.u * t.door_width_m), tuple(g.hinge + g.u * (t.door_width_m + post)), 0.02))
        return SkillExemption(permit.task_id, zones, margin_m=0.03, rear_allowed=permit.rear_budget_m > 0, rear_speed_max=permit.rear_speed_max)

    @staticmethod
    def observation(stamp, pose, joints, roll=0.0, pitch=0.0, stop=False, pelvis_z=None, base_speed=None) -> DoorObservation:
        return DoorObservation(stamp, pose, joints, roll, pitch, stop, base_speed, pelvis_z)

    def record(self, kind: str, payload: dict) -> None:
        """Append one JSON line to the door log (dry run: every computed command). Never raises."""
        if self.log_path is None:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a") as f:
                f.write(json.dumps({"wall": self.clock(), "kind": kind, **payload}, default=_jsonable) + "\n")
        except Exception:  # noqa: BLE001 - logging must never stop the control loop
            pass


def step_record(st) -> dict:
    """A DoorStep as a JSON-ready dict (for the logs)."""
    arm = None if st.arm is None else {"body": list(st.arm.body), "left": list(st.arm.left), "right": list(st.arm.right)}
    return {"phase": st.phase, "status": st.status, "reason": st.reason, "base": list(st.base), "arm": arm, "info": st.info}


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)
