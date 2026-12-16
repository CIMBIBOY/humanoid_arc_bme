"""Connects nav/footprint_guard to the operator runtime: lidar + DLIO from the sensor hub, the depth camera, the measured joints and the IMU
attitude from the runtime's latest robot state. Used by cli.py when the autonomy yaml says `obstacle.source: footprint`.

The guard only READS: it returns a distance (or None = stop) to the existing ObstacleStage, which is unchanged and still fails closed.
If the depth camera cannot be opened (another program holds it) this raises RuntimeError with the reason: the runtime refuses to start
instead of silently running without the low-object sensor. Set `obstacle.footprint.require_depth: false` to accept a lidar-only guard
(low objects closer than about 1 m are then NOT seen)."""

from __future__ import annotations

import dataclasses
import math
import time

from ..nav.footprint_guard import DepthPoints, FootprintConfig, FootprintGuard, GuardWorker
from ..sensors.hub import roll_pitch

STATE_MAX_AGE_S = 0.2     # the joints / attitude of a state older than this are not used (the guard then has no reading: fail closed)


def footprint_config(fc: dict) -> FootprintConfig:
    names = {f.name for f in dataclasses.fields(FootprintConfig)}
    unknown = set(fc) - names - {"depth_stride"}
    if unknown:
        raise ValueError(f"obstacle.footprint: unknown key(s) {sorted(unknown)}")
    return FootprintConfig(**{k: v for k, v in fc.items() if k in names})


def build_footprint_worker(rt, src, cfg: dict, camera=None, clock=time.monotonic, separate_process=False, camera_factory=None):
    """Returns (worker, closers). `src.hub.lidar` / `.localizer` as in runtime/autonomy_main.build_sensors. `camera`: an injected depth source
    for tests; otherwise a RealSenseSource from cfg['camera']."""
    fc = dict((cfg.get("obstacle", {}) or {}).get("footprint", {}) or {})
    stride = int(fc.pop("depth_stride", 4))
    lidar, localizer = src.hub.lidar, src.hub.localizer
    if lidar is None:
        raise RuntimeError("obstacle.source footprint needs the lidar (lidar.enabled: true)")
    fcfg = footprint_config(fc)
    closers = []
    depth = None
    if fcfg.require_depth and not separate_process:          # with a separate process the child opens the camera
        if camera is None:
            from ..sensors.realsense import RealSenseSource
            from ..pipeline.perception.sensing import camera_pose_from_mount

            c = cfg["camera"]
            ground_z = float(cfg.get("pelvis_height_m", 0.78)) + float(c["mount_torso_xyz"][2])
            mount = camera_pose_from_mount((c["mount_torso_xyz"][0], c["mount_torso_xyz"][1], ground_z), math.radians(float(c["pitch_down_deg"])))
            try:
                camera = RealSenseSource(mount, width=int(c.get("width", 640)), height=int(c.get("height", 480)), fps=int(c.get("fps", 15)))
            except Exception as exc:  # noqa: BLE001 - the reason must reach the operator; nothing else is touched
                raise RuntimeError(f"depth camera unavailable ({type(exc).__name__}: {exc}). Another program probably holds it; this runtime does not "
                                   f"stop other programs. Free the camera yourself, or set obstacle.footprint.require_depth: false "
                                   f"(lidar only: low objects closer than about 1 m are then NOT seen).") from exc
            closers.append(camera.close)
        depth = DepthPoints(camera, stride=stride)
        closers.append(depth.close)
    if fcfg.memory and localizer is None:
        raise RuntimeError("obstacle.footprint.memory needs the localizer (DLIO); set memory: false to run without it")

    def fresh_state():
        st = getattr(rt, "state", None)
        age = getattr(rt, "state_age", None)
        return st if st is not None and age is not None and age <= STATE_MAX_AGE_S else None

    def joints_fn():
        st = fresh_state()
        return None if st is None else dict(zip(st.joint_names, st.joint_pos))

    def attitude_fn():
        st = fresh_state()
        return None if st is None else roll_pitch(st.imu.quat)

    def pose_fn():
        if localizer is None:
            return None
        est = localizer.estimate(clock())
        if est is None or not est.healthy:
            return None
        return (est.pose.position[0], est.pose.position[1], est.pose.yaw())

    if separate_process:
        from ..nav.footprint_process import ProcessGuardWorker, realsense_camera

        try:
            worker = ProcessGuardWorker(lidar, joints_fn, attitude_fn, pose_fn, fcfg, stride, cfg,
                                        camera_factory=camera_factory or realsense_camera, clock=clock)
        except RuntimeError as exc:
            raise RuntimeError(f"depth camera or guard process unavailable ({exc}). Another program probably holds the camera; this runtime does not "
                               "stop other programs. Free it, or set obstacle.footprint.require_depth: false (lidar only: low objects closer "
                               "than about 1 m are then NOT seen).") from exc
        closers.append(worker.close)
        worker.forget_people = True          # page switch, on by default (operator, 2026-12-16)
        return worker, closers
    guard = FootprintGuard(lidar, depth=depth, joints_fn=joints_fn, attitude_fn=attitude_fn, pose_fn=pose_fn if fcfg.memory else None,
                           cfg=fcfg, clock=clock)
    worker = GuardWorker(guard).start()
    closers.append(worker.close)
    worker.forget_people = True              # page switch, on by default (operator, 2026-12-16)
    return worker, closers
