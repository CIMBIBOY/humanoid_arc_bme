"""SensorHub: one SensorFrame from the real sources (RGB-D camera, Livox, DLIO, joint state, Dex3 hand feed).

Pure assembly, no I/O of its own: every source is an object with the small method named below, so tests and the CPU
simulator plug in fakes. A frame is only produced when the essentials exist (a depth frame and a pose); a missing hand
feed leaves `joints` None, which makes the task layer refuse arm tasks with a reason instead of guessing.
"""

from __future__ import annotations

import collections
import math
import time
from typing import Protocol

from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS
from humanoid_arc_bme.onboard.stack import SensorFrame

SPEED_WINDOW_S = 1.0   # base speed: displacement over this window (see SensorHub._measure_speed)


class HandFeed(Protocol):
    def latest(self) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
        """(left 7, right 7) Dex3 joint positions in g1_layout order, or None."""

    def latest_tau(self) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
        """OPTIONAL: (left 7, right 7) measured Dex3 joint torque in N m (rt/dex3/{side}/state HandState_.motor_state[i].tau_est), or None."""


def roll_pitch(quat) -> tuple[float, float]:
    """Roll and pitch (rad) of a unit quaternion (w, x, y, z): the attitude the gravity alignment needs."""
    w, x, y, z = quat
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    s = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    return roll, math.asin(s)


class SensorHub:
    def __init__(self, camera, lidar=None, localizer=None, hands: HandFeed | None = None, clock=time.monotonic):
        """camera.latest() -> (rgb | None, DepthFrame | None); lidar.latest() -> LidarFrame | None;
        localizer.estimate(stamp) -> LocalizerEstimate | None; hands: HandFeed."""
        self.camera, self.lidar, self.localizer, self.hands, self.clock = camera, lidar, localizer, hands, clock
        self._poses: collections.deque = collections.deque()   # (stamp, x, y) of the localizer poses of the last SPEED_WINDOW_S
        self._speed = 0.0

    def _joints(self, state) -> dict | None:
        if state is None:
            return None
        q = dict(zip(state.joint_names, state.joint_pos))
        feed = self.hands.latest() if self.hands is not None else None
        if feed is None:
            return None
        left, right = feed
        q.update(zip(LEFT_HAND_JOINTS, left))
        q.update(zip(RIGHT_HAND_JOINTS, right))
        return q

    def _measure_speed(self, est) -> float:
        """Planar speed from the localizer poses (the G1 reports no base velocity): displacement over the last SPEED_WINDOW_S. Differencing
        successive poses (>= 0.05 s apart) read a standing robot at 0.04-0.30 m/s in Isaac (pose noise / 0.05 s), above every "still"
        threshold (0.03 m/s), so the Fetch search never started its dwell; over 1 s the noise term is 20x smaller while a walk at the
        0.3 m/s minimum still reads 0.3 m/s. A started walk shows within the window; every "still" user also requires a zero base command."""
        if est is None or not est.healthy:
            return self._speed
        t, x, y = est.stamp, est.pose.position[0], est.pose.position[1]
        q = self._poses
        if q and t <= q[-1][0]:
            return self._speed
        q.append((t, x, y))
        while len(q) > 2 and t - q[1][0] >= SPEED_WINDOW_S:   # keep the oldest pose that is still at least the window old
            q.popleft()
        dt = t - q[0][0]
        if dt >= 0.5 * SPEED_WINDOW_S:
            self._speed = math.hypot(x - q[0][1], y - q[0][2]) / dt
        return self._speed

    @staticmethod
    def _yaw_rate(state) -> float | None:
        try:
            g = float(state.imu.gyro[2])
            return g if math.isfinite(g) else None
        except Exception:  # noqa: BLE001 - no IMU rate: the settle gate falls back to the localizer
            return None

    def frame(self, now: float, state, safe: bool = True) -> SensorFrame | None:
        """The newest consistent frame at `now`, or None when the camera or the state is missing."""
        rgb, depth = self.camera.latest()
        if depth is None or state is None:
            return None
        est = self.localizer.estimate(now) if self.localizer is not None else None
        roll, pitch = roll_pitch(state.imu.quat)
        lidar = self.lidar.latest() if self.lidar is not None else None
        tau_fn = getattr(self.hands, "latest_tau", None)                    # optional: a feed that reports no torque leaves hand_tau None
        return SensorFrame(now, depth, rgb, lidar, est, roll, pitch, self._joints(state), self._measure_speed(est), safe,
                           joints_stamp=float(state.stamp), yaw_rate=self._yaw_rate(state), hand_tau=None if tau_fn is None else tau_fn())   # NB same clock as `now` assumed (checked in stack._camera_in_body)
