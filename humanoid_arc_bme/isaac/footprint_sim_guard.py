"""The footprint guard (lidar + D435 depth + own-body skeleton mask + floor height / plane correction + 2D memory) as the live sim's
obstacle distance source. OPT-IN: `G1_SIM_GUARD=footprint` (sim_ui.py calls `install` after the bench is built); the default source
(the pipeline runner's clearance) is unchanged.

Wiring as the footprint harness (removed) proved it (two-process physics + render, floor_plane on), and as the robot's
onboard/runtime/footprint_wiring.py builds it from the real sensors: joints and attitude from the runtime's state, pose from the
localizer, depth points from the rig's D435. Everything runs on simulation time (no worker thread: the stage reads it in the loop).

NOT the robot's configuration: the robot runs `obstacle.source: lidar` with `--camera none`. This is the candidate to compare.
"""

from __future__ import annotations

import os
import time
from dataclasses import replace

GUARD_ENV = "G1_SIM_GUARD"


class _Src:
    def __init__(self, fn):
        self.latest = fn


class FootprintDistance:
    """The stage's distance source on simulation time: refresh the depth frame, update the guard, read it."""

    heading_aware = False
    label = "footprint guard (lidar + depth + body mask + floor fit)"

    def __init__(self, guard, depth):
        self.guard, self.depth = guard, depth

    def __call__(self, direction, heading=0.0):
        self.depth.capture()
        return self.guard(direction)

    def view3d(self, max_points: int = 12000, cell: float = 0.03) -> dict:
        return self.guard.view3d(max_points, cell)

    def clear_memory(self) -> None:
        self.guard.clear_memory()


def wanted() -> bool:
    return os.environ.get(GUARD_ENV, "").strip().lower() == "footprint"


def install(bench, floor_plane: bool = True, cfg=None):
    """Replace the live session's obstacle distance source by the footprint guard. Returns the FootprintDistance."""
    from humanoid_arc_bme.onboard.nav.footprint_guard import DepthPoints, FootprintConfig, FootprintGuard
    from humanoid_arc_bme.onboard.sensors.hub import roll_pitch

    ses, rig, sim = bench.ses, bench.rig, bench.sim
    clock = lambda: sim.t  # noqa: E731 - simulation time, like everything in the session
    depth = DepthPoints(_Src(lambda: (None, rig.depth("d435"))), stride=4, start=False)

    def state():
        return getattr(ses.rt, "state", None)

    def joints_fn():
        st = state()
        return None if st is None else dict(zip(st.joint_names, st.joint_pos))

    def attitude_fn():
        st = state()
        return None if st is None else roll_pitch(st.imu.quat)

    def pose_fn():
        est = ses.localizer.estimate(clock())
        return None if est is None or not est.healthy else (est.pose.position[0], est.pose.position[1], est.pose.yaw())

    # the live sim's lidar/depth frames arrive at the sensor rate (2-20 Hz) on simulation time: allow one-process staleness as the proven script did
    # G1_SIM_ARM_RADIUS: metres around the arm skeleton that count as the robot's own arm/hand (default 0.12 = the guard's default). The live sim
    # showed the Dex3 hands flagged as obstacles at that value (a hit 0.15 m ahead, 0.26 m to the side, hand height): raise it for the sim run.
    base = cfg if cfg is not None else FootprintConfig(max_age_s=1.0, pose_jump_m=0.6, arm_radius=float(os.environ.get("G1_SIM_ARM_RADIUS", "0.12")),
                                              z_min=float(os.environ.get("G1_SIM_Z_MIN", "0.06")))   # G1_SIM_Z_MIN: returns lower than this above the seen floor are floor/noise (live sim: floor returns at 0.08 m were flagged as an obstacle)
    guard = FootprintGuard(_Src(rig.lidar_frame), depth=depth, joints_fn=joints_fn, attitude_fn=attitude_fn, pose_fn=pose_fn,
                           cfg=replace(base, floor_plane=floor_plane), clock=clock)
    dist = FootprintDistance(guard, depth)
    ses.rt.obstacle.distance = dist
    ses.footprint_guard = guard
    return dist
