"""Someone is moving the robot: its real motion does not match the command. Pure logic, no robot I/O.

It compares the commanded velocity (vx forward, vy left, wz turn; robot frame) with the motion the robot really made (pose from odometry),
averaged over short windows. Normal gait sways (single samples: side speed up to 0.4-0.9 m/s, turn rate several rad/s in Isaac), so single
samples are never used. Measured on a straight 0.35 m/s walk in Isaac after the first 2.5 s (7 logs, N small; recomputed with this class's own windows), the largest normal values were:
  window 0.5 s: |side| 0.28 m/s, |turn| 0.47 rad/s, forward 0.41 .. +0.05 m/s
  window 1.0 s: |side| 0.13,     |turn| 0.19,       forward 0.39 ..  0.06
  window 1.5 s: |side| 0.10,     |turn| 0.11,       forward 0.37 ..  0.14
The limits below are 1.7 to 2 times those (fast turn limit 1.7x). On Isaac click-to-go routes (125 trials, no pushes) it still stops 43 of them falsely (mostly held_back): not for navigation yet. Reasons it returns:
  pushed_sideways / turned_by_hand   side speed or turn rate differs from the command (fast window: hard shove; 1 s window: gentle push)
  pushed_back                        walking forward but the robot moves backwards
  pushed_on                          forward speed exceeds the command by a lot
  held_back                          commanded forward 0.3 m/s or more, the robot barely advances over 1.5 s (a person in the way / holding it)
A robot that walks slower than commanded (measured about 70 %) is not a difference of these kinds. No pose, an old pose, or a gap in the
samples gives no judgement (None, window cleared); the caller decides what a missing pose means. Coverage limits: commands below 0.3 m/s, pure turns
below ~0.4 rad/s and sideways/backward commands held still are not caught (measured and set for forward walking at 0.35 m/s only). The first `start_grace_s` after the command
starts from standing is not judged (the first steps lurch). The caller acts on a non-None result: command zero and stand (inhibit).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class DisturbanceConfig:
    fast_s: float = 0.5
    fast_side_mps: float = 0.5
    fast_yaw_rps: float = 0.8
    fast_back_mps: float = 0.15       # forward speed below minus this while commanded forward
    fast_fwd_excess_mps: float = 0.6
    mid_s: float = 1.0
    mid_side_mps: float = 0.25
    mid_yaw_rps: float = 0.4
    mid_back_mps: float = 0.10        # moving backwards faster than this over 1 s while commanded forward
    mid_fwd_excess_mps: float = 0.3
    slow_s: float = 1.5
    slow_stall_mps: float = 0.05      # forward speed below this over 1.5 s while commanded >= stall_cmd_mps: held back / blocked
    stall_cmd_mps: float = 0.3
    stall_grace_s: float = 5.0        # the held-back rule waits this long after the command started: in Isaac the robot begins to step 1.5-2.6 s late
    yaw_lag_s: float = 1.0            # the robot keeps turning / moving on after the command drops (SONIC's facing reference leads the body): the
                                      # turn and the forward-on rules compare with the largest command of the window PLUS this much history
    max_gap_s: float = 0.3            # a pose sample gap longer than this restarts the window
    start_grace_s: float = 2.0        # after the command starts from standing the first steps lurch (Isaac: up to 90 deg turn): no judgement
    still_cmd: float = 0.05           # a command below this in every component = standing: nothing to compare
    still_s: float = 0.5              # ...for at least this long = a real stop: the window and the start grace restart (one zero tick does not)
    max_pose_age_s: float = 0.3       # a pose older than this (its own stamp, when given) is no pose


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class DisturbanceGuard:
    def __init__(self, cfg: DisturbanceConfig | None = None):
        self.cfg = cfg or DisturbanceConfig()
        self._w: deque = deque()          # (t, x, y, yaw_unwrapped, cmd)
        self._moving_since: float | None = None
        self._still_since: float | None = None
        self.info: dict = {}

    def reset(self) -> None:
        self._w.clear()
        self._moving_since = None
        self._still_since = None
        self.info = {}

    def update(self, t: float, pose, cmd, pose_t: float | None = None) -> str | None:
        """pose = (x, y, yaw) in a fixed frame, or None; cmd = (vx, vy, wz) commanded now; pose_t = the pose's own timestamp (same clock as t), if known.
        Returns a reason string or None."""
        c = self.cfg
        if pose is None or not all(math.isfinite(v) for v in (t, *pose, *cmd)) or (pose_t is not None and not (-1e-3 <= t - pose_t <= c.max_pose_age_s)):
            self._w.clear()                                                  # no judgement across a missing pose; the start grace is NOT restarted
            return None
        if self._w and (t - self._w[-1][0] > c.max_gap_s or t < self._w[-1][0]):
            self._w.clear()                                                  # a gap: no judgement across it; the start grace is NOT restarted
        if max(abs(v) for v in cmd) < c.still_cmd:                           # standing
            if self._still_since is None:
                self._still_since = t
            if t - self._still_since >= c.still_s:
                self.reset()                                                 # a real stop: the next walk starts from standing (grace again)
            return None
        self._still_since = None
        if self._moving_since is None:
            self._moving_since = t
        yaw = pose[2]
        if self._w:
            yaw = self._w[-1][3] + _wrap(pose[2] - self._w[-1][3])        # unwrapped
        self._w.append((t, pose[0], pose[1], yaw, tuple(cmd)))
        keep = c.slow_s + c.yaw_lag_s
        while len(self._w) > 2 and t - self._w[1][0] >= keep:             # keep the sample just outside the longest window as its start
            self._w.popleft()
        if t - self._moving_since < c.start_grace_s:
            return None
        r = self._check(t, pose, yaw, c.fast_s, c.fast_side_mps, c.fast_yaw_rps, c.fast_back_mps, c.fast_fwd_excess_mps)
        r = r or self._check(t, pose, yaw, c.mid_s, c.mid_side_mps, c.mid_yaw_rps, c.mid_back_mps, c.mid_fwd_excess_mps)
        if r:
            return r
        s = self._stats(t, pose, yaw, c.slow_s)
        if s is not None and t - self._moving_since >= c.stall_grace_s and s["vx_c"] >= c.stall_cmd_mps and s["vx_m"] < c.slow_stall_mps:
            return f"held_back:{s['vx_m']:+.2f}m/s_of_{s['vx_c']:.2f}"
        return None

    def _stats(self, t, pose, yaw, window):
        """Mean measured (robot frame at the window start) and commanded velocities over the last `window` s; None until that much is recorded."""
        start = None
        for smp in self._w:
            if t - smp[0] >= window - 1e-9:
                start = smp                                               # the newest sample at least `window` old
        if start is None:
            return None
        t0, x0, y0, yaw0, _ = start
        dt = t - t0
        dx, dy = pose[0] - x0, pose[1] - y0
        cy, sy = math.cos(yaw0), math.sin(yaw0)
        win = [m for m in self._w if m[0] >= t0]
        hist = [m for m in self._w if m[0] >= t0 - self.cfg.yaw_lag_s]      # the window plus the lag before it
        n = len(win)
        out = {"vx_m": (cy * dx + sy * dy) / dt, "vy_m": (-sy * dx + cy * dy) / dt, "wz_m": (yaw - yaw0) / dt,
               "vx_c": sum(m[4][0] for m in win) / n, "vy_c": sum(m[4][1] for m in win) / n, "wz_c": sum(m[4][2] for m in win) / n,
               "wz_lo": min(m[4][2] for m in hist), "wz_hi": max(m[4][2] for m in hist), "vx_hi": max(m[4][0] for m in hist)}
        self.info[window] = out
        return out

    def _check(self, t, pose, yaw, window, side, yaw_rps, back, fwd_excess):
        s = self._stats(t, pose, yaw, window)
        if s is None:
            return None
        if abs(s["vy_m"] - s["vy_c"]) > side:
            return f"pushed_sideways:{s['vy_m'] - s['vy_c']:+.2f}m/s"
        if s["vx_c"] >= self.cfg.stall_cmd_mps and s["vx_m"] < -back:     # not at low commands (below ~0.3 m/s SONIC steps in place)
            return f"pushed_back:{s['vx_m']:+.2f}m/s"
        if s["vx_m"] - s["vx_hi"] > fwd_excess:
            return f"pushed_on:{s['vx_m'] - s['vx_hi']:+.2f}m/s"
        dev = max(s["wz_m"] - s["wz_hi"], s["wz_lo"] - s["wz_m"])               # outside everything commanded lately
        if dev > yaw_rps:
            return f"turned_by_hand:{dev:+.2f}rad/s"
        return None
