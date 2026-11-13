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


def _quat_from_matrix(R) -> tuple:
    """Unit quaternion (w, x, y, z) of a proper rotation matrix (3x3 nested sequence)."""
    t = R[0][0] + R[1][1] + R[2][2]
    if t > 0:
        k = math.sqrt(t + 1.0) * 2
        q = (0.25 * k, (R[2][1] - R[1][2]) / k, (R[0][2] - R[2][0]) / k, (R[1][0] - R[0][1]) / k)
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        k = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2
        q = ((R[2][1] - R[1][2]) / k, 0.25 * k, (R[0][1] + R[1][0]) / k, (R[0][2] + R[2][0]) / k)
    elif R[1][1] > R[2][2]:
        k = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2
        q = ((R[0][2] - R[2][0]) / k, (R[0][1] + R[1][0]) / k, 0.25 * k, (R[1][2] + R[2][1]) / k)
    else:
        k = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2
        q = ((R[1][0] - R[0][1]) / k, (R[0][2] + R[2][0]) / k, (R[1][2] + R[2][1]) / k, 0.25 * k)
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q)


def lidar_pose(xyz, pitch_down_deg: float, mount_rotation=None) -> Pose:
    """lidar -> body: `mount_rotation` (row-major 3x3, lidar frame -> the mount's own frame; identity when None: used for a lidar that
    is mounted flipped), then a rotation about y by the down-pitch (positive = looking down), and the mount position."""
    a = math.radians(pitch_down_deg)
    c, s = math.cos(a), math.sin(a)
    ry = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
    M = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] if mount_rotation is None else [list(map(float, mount_rotation[3 * i:3 * i + 3])) for i in range(3)]
    det = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
           + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
    if len(M) != 3 or not all(len(r) == 3 for r in M) or abs(det - 1.0) > 1e-6:
        raise ValueError("lidar.mount_rotation: nine numbers forming a proper rotation (det +1)")
    R = [[sum(ry[i][k] * M[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return Pose(tuple(float(v) for v in xyz), _quat_from_matrix(R))


def load_config(path) -> dict:
    import yaml

    return yaml.safe_load(Path(path).expanduser().read_text())


def build_arm() -> ArmPickPlace:
    from humanoid_arc_bme.onboard.manipulation.dex3 import Dex3Hand
    from humanoid_arc_bme.onboard.manipulation.kinematics import G1ArmKinematics

    return ArmPickPlace({s: G1ArmKinematics(s) for s in ("left", "right")}, {s: Dex3Hand(s) for s in ("left", "right")})


def build_stack(cfg: dict, semantics=None, arm=None) -> RobotStack:
    r = cfg.get("runner", {})
    runner_cfg = RunnerConfig(guard_camera=r.get("guard_camera", "down"), max_range=float(r.get("max_range", 1.0)),
                              require_lidar=bool(r.get("require_lidar", False)))
    ex = cfg.get("executor", {})
    exec_cfg = ExecutorConfig(pelvis_height_m=float(cfg.get("pelvis_height_m", 0.78)), reach_x_m=float(ex.get("reach_x_m", 0.25)),
                              reach_y_m=float(ex.get("reach_y_m", 0.05)))
    if semantics is None and not cfg.get("detector", {}).get("enabled", True):
        from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics

        semantics = NullSemantics()      # detector.enabled: false -> no weights needed (mapping / locomotion without perception)
    if semantics is None:
        d = cfg.get("detector", {})
        semantics = YoloSegDetector(str(Path(d["model"]).expanduser()),
                                    YoloSegConfig(conf=float(d.get("conf", 0.35)), classes=frozenset(d.get("classes", ())) or None))
    runner = PipelineRunner(runner_cfg, semantics=semantics, proposer=AnalyticGraspProposer(seed=0))
    return RobotStack(semantics=semantics, arm=arm if arm is not None else build_arm(), runner=runner, executor_cfg=exec_cfg)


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
        from humanoid_arc_bme.onboard.sensors.livox import LivoxSource

        lidar = LivoxSource(lidar_pose(lc["mount_xyz"], float(lc.get("pitch_down_deg", 0.0)), lc.get("mount_rotation")), topic=lc.get("topic", "/livox/lidar"))
    if localizer is None:
        from humanoid_arc_bme.onboard.sensors.dlio import DlioSource

        localizer = DlioSource(topic=cfg.get("localizer", {}).get("topic", "/dlio/odom_node/odom"))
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
        from humanoid_arc_bme.onboard.sensors.livox import LivoxSource

        lidar = LivoxSource(lidar_pose(lc["mount_xyz"], float(lc.get("pitch_down_deg", 0.0)), lc.get("mount_rotation")), topic=lc.get("topic", "/livox/lidar"))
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
