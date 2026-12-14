"""Build the autonomy stack of a real robot from config/autonomy.yaml and attach it to the operator runtime.

`build_autonomy` takes injectable sources so the wiring is testable without hardware; with none given it constructs the
real RealSense / Livox / DLIO sources (imported lazily: pyrealsense2, rclpy). Nothing here starts a thread or opens a port.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

from humanoid_arc_bme.onboard.perception.yolo_seg import YoloSegConfig, YoloSegDetector
from humanoid_arc_bme.onboard.pipeline.interfaces import Pose
from humanoid_arc_bme.onboard.pipeline.perception.sensing import camera_pose_from_mount
from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner, RunnerConfig
from humanoid_arc_bme.onboard.pipeline.manipulation.grasp_analytic import AnalyticGraspProposer
from humanoid_arc_bme.onboard.sensors.hub import SensorHub
from humanoid_arc_bme.onboard.stack import RobotStack
from humanoid_arc_bme.onboard.task.arm_task import ArmPickPlace
from humanoid_arc_bme.onboard.task.executor import ExecutorConfig

from .autonomy import AutonomyLoop


def lidar_pose(xyz, pitch_down_deg: float, roll_deg: float = 0.0, yaw_deg: float = 0.0) -> Pose:
    """lidar -> body: the mount position and the full rotation Rz(yaw) Ry(pitch_down) Rx(roll) (sensors/mounts.mount_rotation;
    roll 180 = the inverted Mid-360). roll = yaw = 0 is the old pitch-only pose."""
    from humanoid_arc_bme.onboard.sensors.mounts import lidar_pose_from_mount

    return lidar_pose_from_mount(xyz, roll_deg, pitch_down_deg, yaw_deg)


def lidar_section_pose(lc: dict, pelvis_height_m: float) -> Pose:
    """The lidar extrinsic of autonomy.yaml's `lidar:` section. `mount: sensor_mounts` (or `sensor_mounts_robot`) takes it from
    config/sensor_mounts.yaml's robot entry (one source with the door skill's DLIO conversion); otherwise mount_xyz + pitch/roll/yaw."""
    src = lc.get("mount")
    if src in ("sensor_mounts", "sensor_mounts_robot"):
        from humanoid_arc_bme.onboard.sensors.mounts import load_mounts

        m = load_mounts()
        f = m.frame("mid360", "robot")
        x, y, z = f["xyz_pelvis"]
        return lidar_pose((x, y, z + pelvis_height_m), float(f["pitch_down_deg"]), float(f.get("roll_deg", 0.0)), float(f.get("yaw_deg", 0.0)))
    if src is not None:
        raise ValueError(f"lidar.mount: sensor_mounts or absent, not {src!r}")
    return lidar_pose(lc["mount_xyz"], float(lc.get("pitch_down_deg", 0.0)), float(lc.get("roll_deg", 0.0)), float(lc.get("yaw_deg", 0.0)))


def build_lidar(cfg: dict):
    """The Livox source of autonomy.yaml's `lidar:` section: extrinsic from lidar_section_pose, and the standing-scan floor check
    (lidar.mount_check: no lidar until the extrinsic agrees with the floor; null = off)."""
    from humanoid_arc_bme.onboard.sensors.livox import LivoxSource

    lc = cfg.get("lidar", {})
    pose = lidar_section_pose(lc, float(cfg.get("pelvis_height_m", 0.78)))
    gate = None
    mc = lc.get("mount_check", {"tol_deg": 3.0, "tol_height_m": 0.08})
    if mc:
        from humanoid_arc_bme.onboard.sensors.lidar_mount_check import MountGate

        gate = MountGate(pose, float(mc.get("tol_deg", 3.0)), float(mc.get("tol_height_m", 0.08)))
    return LivoxSource(pose, topic=lc.get("topic", "/livox/lidar"), mount_gate=gate)


def load_config(path) -> dict:
    import yaml

    return yaml.safe_load(Path(path).expanduser().read_text())


def build_arm() -> ArmPickPlace:
    from humanoid_arc_bme.onboard.manipulation.dex3 import Dex3Hand
    from humanoid_arc_bme.onboard.manipulation.kinematics import G1ArmKinematics

    return ArmPickPlace({s: G1ArmKinematics(s) for s in ("left", "right")}, {s: Dex3Hand(s) for s in ("left", "right")})


def build_door(cfg: dict, limits=None):
    """The DoorRunner from the `door:` section of autonomy.yaml (task, skill, limits, limits_profile, camera, dry_run, log), or None
    without one. Relative paths are resolved against the config directory. `limits` default: the shipped S1 limits. No
    `limits_profile` = no door profile: a confirmed door task then plans against the global limits (and refuses to walk)."""
    d = cfg.get("door")
    if not d:
        return None
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
    from humanoid_arc_bme.onboard.skills.door_frames import CameraModel, mounts_from_config
    from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner

    def _path(key, default):
        v = d.get(key, default)
        if v is None:
            return None
        q = Path(v).expanduser()
        return q if q.is_absolute() else CONFIG_DIR / q

    import yaml

    mounts_raw = yaml.safe_load(_path("mounts", "sensor_mounts.yaml").read_text())
    m = mounts_from_config(mounts_raw, str(cfg.get("lidar", {}).get("mounts_where", d.get("mounts_where", "robot"))))
    cam_name = d.get("camera", "d435")
    c = mounts_raw["cameras"][cam_name]
    camera = CameraModel(int(c["width"]), int(c["height"]), float(c["hfov_deg"]), float(c.get("min_range_m", 0.28)))
    prof = _path("limits_profile", None)
    return DoorRunner(_path("task", "door_task.yaml"), limits if limits is not None else load_limits(_path("limits", DEFAULT_LIMITS.name)),
                      cfg_path=_path("skill", "door_skill.yaml"), dry_run=bool(d.get("dry_run", True)), log_path=d.get("log"),
                      profile_limits=None if prof is None else load_limits(prof),
                      localizer_frame=str(cfg.get("localizer", {}).get("frame", "lidar")),
                      lidar_mount=m["mid360"], camera_mount=m[cam_name], camera=camera)


def build_stack(cfg: dict, semantics=None, arm=None, door=None) -> RobotStack:
    r = cfg.get("runner", {})
    runner_cfg = RunnerConfig(guard_camera=r.get("guard_camera", "down"), max_range=float(r.get("max_range", 1.0)),
                              require_lidar=bool(r.get("require_lidar", False)), camera_self_radius_m=float(r.get("camera_self_radius_m", 0.0)),
                              lidar_self_radius_m=float(r.get("lidar_self_radius_m", RunnerConfig.lidar_self_radius_m)),
                              costmap_corridor=str(r.get("costmap_corridor", "inflated")),
                              footprint_subtract_inflation=bool(r.get("footprint_subtract_inflation", False)),
                              near_body_min_z_m=float(r.get("near_body_min_z_m", 0.0)),
                              costmap_floor_relative=bool(r.get("costmap_floor_relative", False)),
                              near_fresh_radius_m=float(r.get("near_fresh_radius_m", 0.0)),
                              avoid_fresh_s=float(r.get("avoid_fresh_s", 0.0)),
                              lidar_near_x=tuple(float(v) for v in r.get("lidar_near_x", RunnerConfig.lidar_near_x)),
                              lidar_arm_radius_m=float(r.get("lidar_arm_radius_m", 0.0)),
                              lidar_waist_correct=bool(r.get("lidar_waist_correct", RunnerConfig.lidar_waist_correct)),
                              camera_waist_correct=bool(r.get("camera_waist_correct", RunnerConfig.camera_waist_correct)),
                              costmap_min_obstacle_z_m=float(r.get("costmap_min_obstacle_z_m", 0.0)),
                              camera_arm_radius_m=float(r.get("camera_arm_radius_m", 0.0)),
                              camera_self_box=(tuple(float(v) for v in r["camera_self_box"]) if r.get("camera_self_box") else None),
                              camera_obstacles=bool(r.get("camera_obstacles", RunnerConfig.camera_obstacles)),
                              lidar_self_bands=tuple(tuple(float(v) for v in b) for b in (r.get("lidar_self_bands") or ())),
                              ground_fail_ticks=int(r.get("ground_fail_ticks", RunnerConfig.ground_fail_ticks)),
                              ground_recover_ticks=int(r.get("ground_recover_ticks", RunnerConfig.ground_recover_ticks)))
    ex = cfg.get("executor", {})
    exec_cfg = ExecutorConfig(pelvis_height_m=float(cfg.get("pelvis_height_m", 0.78)), reach_x_m=float(ex.get("reach_x_m", 0.25)),
                              reach_y_m=float(ex.get("reach_y_m", 0.05)), min_walk_mps=float(ex.get("min_walk_mps", 0.0)), min_turn_wz=float(ex.get("min_turn_wz", 0.0)),
                              **{k: (tuple(tuple(float(v) for v in r) for r in ex[k]) if k in ("stop_lead_table", "speed_gain_table") else
                                     (str(ex[k]) if k == "arrival_brake" else float(ex[k])))
                                 for k in ("arrival_brake", "stop_lead_table", "speed_gain_table", "slow_segment_mps", "slow_segment_m",
                                           "settle_speed_mps", "settle_s", "settle_timeout_s", "turn_tol_rad", "turn_creep_tol_rad",
                                           "turn_creep_s", "turn_timeout_s", "leg_heading_tol_rad", "heading_bias_rad",
                                           "settle_gate_hold_s", "settle_gate_yaw_rate", "settle_gate_heading_tol_rad", "settle_gate_timeout_s",
                                           "walk_hold_s", "walk_hold_hard_err_rad", "path_lookahead_m", "path_start_turn_rad", "path_resume_err_rad",
                                           "path_final_hold_m", "path_hard_dir_err_rad", "path_diag_max_rad", "path_vy_max_mps",
                                           "path_hard_turn", "path_k_yaw", "path_gate_skip_s", "turn_anticipate_s", "turn_anticipate_max_rad",
                                           "avoid_lookahead_m", "avoid_half_width_m", "avoid_max_bias_rad", "avoid_gap_ahead_m",
                                           "avoid_rate_rps", "avoid_release_rps", "avoid_hold_s", "avoid_confirm_s", "avoid_yaw_share",
                                           "avoid_clear_lateral_m", "avoid_pass_margin_m", "avoid_release_s", "avoid_stop_margin_m",
                                           "avoid_view_half_y_m", "no_motion_stage_cut_extra_s",
                                           "path_diag_wide_rad", "path_diag_wide_after_s", "path_diag_wide_wz", "path_diag_wide_rate",
                                           "path_start_turn_rad_wide", "path_swap_max_err_rad", "path_swap_max_dist_m") if ex.get(k) is not None},
                              **({"path_diagonal": bool(ex["path_diagonal"])} if "path_diagonal" in ex else {}),
                              **({"avoid_enabled": bool(ex["avoid_enabled"])} if "avoid_enabled" in ex else {}),
                              pick_skill="pick_object",   # the only pick on the robot (operator 2026-12-14)
                              **({"reach_z_range": tuple(float(v) for v in ex["reach_z_range"])} if "reach_z_range" in ex else {}),
                              **{k: float(ex[k]) for k in ("pick_arm_error_m", "pick_reach_tol_m", "pick_align_tol_m") if k in ex},
                              pick_table_lift=bool(ex.get("pick_table_lift", False)))
    if semantics is None and not cfg.get("detector", {}).get("enabled", True):
        from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics

        semantics = NullSemantics()      # detector.enabled: false -> no weights needed (mapping / locomotion without perception)
    if semantics is None:
        d = cfg.get("detector", {})
        semantics = YoloSegDetector(str(Path(d["model"]).expanduser()),
                                    YoloSegConfig(conf=float(d.get("conf", 0.35)), classes=frozenset(d.get("classes", ())) or None))
    runner = PipelineRunner(runner_cfg, semantics=semantics, proposer=AnalyticGraspProposer(seed=0))
    walk = None
    if ex.get("walk_profile"):
        from humanoid_arc_bme.onboard.api.safety import load_limits
        from humanoid_arc_bme.onboard.paths import CONFIG_DIR

        q = Path(ex["walk_profile"]).expanduser()
        walk = load_limits(q if q.is_absolute() else CONFIG_DIR / q)
    reporter = None
    if isinstance(cfg.get("behaviour"), dict):                # the behaviour supervisor runs: report grab / walk (docs/behaviour_chain.md 4)
        from humanoid_arc_bme.behaviour.client import BehaviourClient, SubModeReporter
        from humanoid_arc_bme.behaviour.endpoint import resolve

        ep, err = resolve(cfg["behaviour"].get("endpoint"))    # default: control_endpoint of config/behaviour.yaml (the supervisor's file)
        if ep:
            reporter = SubModeReporter(BehaviourClient(ep))
        else:
            print(f"behaviour sub-mode reports OFF: {err}", flush=True)
    stack = RobotStack(semantics=semantics, arm=arm if arm is not None else build_arm(), runner=runner, executor_cfg=exec_cfg,
                      door=door if door is not None else build_door(cfg), walk_profile=walk, behaviour=reporter)
    if (cfg.get("language") or {}).get("classifier") == "minilm":    # the grammar first; the MiniLM intent classifier only for what it rejects
        from humanoid_arc_bme.onboard.command.composite import CompositeParser
        from humanoid_arc_bme.onboard.command.embed_intent import load_classifier

        stack.parser = CompositeParser(stack.parser, classifier=load_classifier())   # None (model / onnxruntime missing): grammar alone, logged
    return stack


def build_autonomy(runtime, cfg: dict, controller=None, camera=None, lidar=None, localizer=None, hands=None, semantics=None,
                   arm=None) -> AutonomyLoop:
    """Compose stack + hub + loop around `runtime`. Pass fakes for any source to test without hardware."""
    c = cfg["camera"]
    ground_z = float(cfg.get("pelvis_height_m", 0.78)) + float(c["mount_torso_xyz"][2])
    mount = camera_pose_from_mount((c["mount_torso_xyz"][0], c["mount_torso_xyz"][1], ground_z), math.radians(float(c["pitch_down_deg"])))
    if camera is None:
        from humanoid_arc_bme.onboard.sensors.realsense import RealSenseSource

        camera = RealSenseSource(mount, width=int(c.get("width", 640)), height=int(c.get("height", 480)), fps=int(c.get("fps", 15)))
    lc = cfg.get("lidar", {})
    if lidar is None and lc.get("enabled"):
        lidar = build_lidar(cfg)
    if lidar is None and not bool(cfg.get("runner", {}).get("camera_obstacles", RunnerConfig.camera_obstacles)):
        # audit 2026-11-29: camera_obstacles false removes the camera from the stop distance and the drop/step check; with no lidar either nothing would stop the walk
        raise ValueError("no lidar source and runner.camera_obstacles is false: nothing would sense an obstacle. Set lidar.enabled true (and mounted) or runner.camera_obstacles true")
    if localizer is None:
        from humanoid_arc_bme.onboard.sensors.dlio import DlioSource

        localizer = DlioSource(topic=cfg.get("localizer", {}).get("topic", "/dlio/odom_node/odom"))
    hc = cfg.get("hands") or {}
    if hands is None and hc.get("source") == "dds":     # the robot's Dex3 state (without a hand feed the hub gives no joints at all)
        from humanoid_arc_bme.onboard.sensors.dex3_state import Dex3StateFeed

        hands = Dex3StateFeed(topic=str(hc.get("topic", "rt/dex3/{side}/state")), max_age_s=float(hc.get("max_age_s", 0.25)))
    elif hc and hc.get("source") not in ("dds", None):
        raise ValueError(f"hands.source: 'dds' or absent, not {hc.get('source')!r}")
    stack = build_stack(cfg, semantics=semantics, arm=arm)
    hub = SensorHub(camera, lidar, localizer, hands)
    loop = AutonomyLoop(runtime, stack, hub, controller=controller)
    from humanoid_arc_bme.onboard.sensors.ros_spin import RosSpinner

    loop.spinner = RosSpinner([lidar, localizer])    # no-op for injected fakes (they have no rclpy node); started by `serve`
    return loop


def build_sensors(cfg: dict, lidar=None, localizer=None):
    """Map-and-drive mode: ONLY the Livox lidar and the DLIO localizer (no camera, arm, hands or task stack). Returns an object with
    .hub.lidar / .hub.localizer (what the map and the obstacle stage read), .spinner (rclpy) and .close()."""
    from types import SimpleNamespace

    lc = cfg.get("lidar", {})
    if lidar is None and lc.get("enabled"):
        lidar = build_lidar(cfg)
    if localizer is None:
        from humanoid_arc_bme.onboard.sensors.dlio import DlioSource

        localizer = DlioSource(topic=cfg.get("localizer", {}).get("topic", "/dlio/odom_node/odom"))
    from humanoid_arc_bme.onboard.sensors.ros_spin import RosSpinner

    def close():
        for src in (lidar, localizer):
            if hasattr(src, "close"):
                src.close()

    return SimpleNamespace(hub=SimpleNamespace(lidar=lidar, localizer=localizer), spinner=RosSpinner([lidar, localizer]), close=close)


def describe(cfg: dict) -> dict:
    """A JSON-friendly summary for the run log: the configuration this run used."""
    return dataclasses.asdict(RunnerConfig(guard_camera=cfg.get("runner", {}).get("guard_camera", "down"))) | {"config_keys": sorted(cfg)}
