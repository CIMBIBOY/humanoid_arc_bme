"""Skill permit: a per-task, operator-confirmed, expiring relaxation of the base envelope for ONE running skill (the door skill).

Why: SONIC steps in place below ~0.3 m/s, but the global S1 envelope (config/g1_limits.yaml) caps vx at 0.2 m/s; a pull door needs reverse
walking, which the runtime blocks without a rear sensor. Neither global limit is changed. Instead a running skill may hold a permit that the
operator RUN TIME applies only while all of these hold (operator_runtime.py):

* the robot is armed, the input mode is "ros" (the autonomy path), and the HOLD/deadman rules pass as always;
* the permit is unexpired (`ttl_s` from the operator's Confirm), was not revoked (STOP, disarm, fault revoke it for good), and its numbers
  stay under the HARD ceilings below (a config file cannot raise them);
* the executor still runs the task it was granted for (it withdraws the permit when the task ends).

What it changes while active: the S1 base clamp uses `limits` (a profile loaded from its own file, config/g1_limits_door.yaml) instead of the
global one; the operator envelope uses (vx_min, vx_max, vy_max, wz_max); reverse motion is allowed for at most `rear_budget_m` metres in
total at no more than `rear_speed_max` m/s (the operator's "rear clear for N m" acknowledgement, capped at the door arc length plus margin).
Everything else (acceleration ramp, joint limits, STOP, watchdogs, tilt trips, the pipeline runner's guard) is unchanged.

Stdlib only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .safety import Limits

# Absolute ceilings for any permit, whatever its profile file says.
HARD_BASE_MAX = (0.5, 0.3, 0.5)        # vx, vy (m/s), wz (rad/s)
HARD_REAR_SPEED = 0.35                 # m/s: reverse never faster (SONIC's minimum walk is ~0.3)
HARD_REAR_BUDGET_M = 3.0
HARD_TTL_S = 600.0
SKILLS = ("door", "pick", "nav")


@dataclass(frozen=True)
class SkillPermit:
    task_id: str
    skill: str
    reason: str                     # shown and logged: what the operator confirmed
    limits: Limits                  # the skill's S1 profile (base_vel_max used by the runtime's base clamp)
    vx_min: float                   # operator envelope while active
    vx_max: float
    vy_max: float
    wz_max: float
    granted_at: float               # runtime clock (monotonic) of the operator's Confirm
    ttl_s: float
    rear_budget_m: float = 0.0      # total reverse travel allowed (0 = none)
    rear_speed_max: float = 0.0

    def expired(self, now: float) -> bool:
        return not (0.0 <= now - self.granted_at <= self.ttl_s)

    def problems(self) -> list[str]:
        """Empty when the permit is inside the hard ceilings; else why the runtime refuses it."""
        out = []
        if self.skill not in SKILLS:
            out.append(f"unknown skill {self.skill!r}")
        if not self.task_id:
            out.append("no task id")
        nums = (self.vx_min, self.vx_max, self.vy_max, self.wz_max, self.granted_at, self.ttl_s, self.rear_budget_m, self.rear_speed_max)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in nums):
            return out + ["non-finite number"]
        bx, by, bw = self.limits.base_vel_max
        if bx > HARD_BASE_MAX[0] + 1e-9 or by > HARD_BASE_MAX[1] + 1e-9 or bw > HARD_BASE_MAX[2] + 1e-9:
            out.append(f"profile base_vel_max {self.limits.base_vel_max} above the hard ceiling {HARD_BASE_MAX}")
        if self.vx_max > bx + 1e-9 or self.vy_max > by + 1e-9 or self.wz_max > bw + 1e-9 or -self.vx_min > bx + 1e-9:
            out.append("operator envelope wider than the profile")
        if not (self.vx_min <= 0.0 <= self.vx_max and self.vy_max >= 0 and self.wz_max >= 0):
            out.append("malformed envelope")
        if self.rear_budget_m < 0 or self.rear_budget_m > HARD_REAR_BUDGET_M:
            out.append(f"rear budget {self.rear_budget_m} m outside 0..{HARD_REAR_BUDGET_M}")
        if self.rear_speed_max < 0 or self.rear_speed_max > HARD_REAR_SPEED:
            out.append(f"rear speed {self.rear_speed_max} above {HARD_REAR_SPEED}")
        if self.vx_min < 0 and (self.rear_budget_m <= 0 or -self.vx_min > self.rear_speed_max + 1e-9):
            out.append("reverse envelope without a matching rear budget and speed")
        if not 0 < self.ttl_s <= HARD_TTL_S:
            out.append(f"ttl {self.ttl_s} s outside (0, {HARD_TTL_S}]")
        return out

    def describe(self) -> dict:
        return {"task_id": self.task_id, "skill": self.skill, "reason": self.reason, "base_vel_max": list(self.limits.base_vel_max),
                "envelope": [self.vx_min, self.vx_max, self.vy_max, self.wz_max], "ttl_s": self.ttl_s,
                "rear_budget_m": self.rear_budget_m, "rear_speed_max": self.rear_speed_max}
