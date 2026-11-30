"""Pure-python safety helpers of the pick / carry / place skill (skills/pick_object.py): grasp verification, slip / drop detection while
holding, place contact detection, the hand-effort cap, the place-target check. No numpy, no I/O: every function is unit-tested on plain numbers.

Every threshold comes from PickConfig (a config key with a comment); all numbers are SIM numbers to be confirmed on the robot: the hand's
closure under a real load, the contact lag of a real arm and the effort of a real Dex3 are not known.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# grasp verdicts
G_HOLDING, G_EMPTY, G_NOT_CLOSED, G_MOVING = "holding", "empty", "not_closed", "moving"
# slip levels
S_OK, S_WARN, S_DROP = "ok", "warn", "drop"


def classify_grasp(closure: float, rate_per_s: float | None, *, empty_closure: float, min_closure: float, stable_rate: float) -> str:
    """Verdict of the hand after it was told to close and had its time. `closure` = measured closure (NaN = unreadable = not holding),
    `rate_per_s` = |d closure / dt| over the last window (None = unknown, counted as settled).
    empty: closed all the way (>= empty_closure): nothing between the fingers. not_closed: below min_closure: the fingers hardly moved
    (hand not following the command, or an object far too big): not a grasp either. moving: still closing, no verdict yet.
    holding: stopped between min_closure and empty_closure."""
    if closure is None or math.isnan(closure):
        return G_NOT_CLOSED
    if rate_per_s is not None and rate_per_s > stable_rate:
        return G_MOVING
    if closure >= empty_closure:
        return G_EMPTY
    if closure < min_closure:
        return G_NOT_CLOSED
    return G_HOLDING


class SlipMonitor:
    """Slip / drop detector while an object is held. The metric is any scalar that grows when the object slips out (one hand: the measured
    closure; two hands: |palm separation - baseline|). A baseline is taken as the median of the first `baseline_s` seconds after reset();
    the level is then ok / warn (drift >= warn) / drop (drift >= drop, or the drift RATE >= rate_drop for `rate_s`)."""

    def __init__(self, warn: float, drop: float, rate_drop: float, rate_s: float, baseline_s: float):
        if not (0.0 < warn <= drop):
            raise ValueError("slip: 0 < warn <= drop")
        self.warn, self.drop, self.rate_drop, self.rate_s, self.baseline_s = warn, drop, rate_drop, rate_s, baseline_s
        self.reset()

    def reset(self) -> None:
        self.baseline = None
        self._t0 = None
        self._samples: list = []
        self._prev = None            # (t, value)
        self._fast_since = None
        self.level = S_OK
        self.drift = 0.0
        self.peak_drift = 0.0

    def update(self, now: float, value: float) -> str:
        if value is None or math.isnan(value):
            self.level = S_DROP                                  # an unreadable grip is not a held grip
            return self.level
        if self._t0 is None:
            self._t0 = now
        if self.baseline is None:
            self._samples.append(value)
            if now - self._t0 >= self.baseline_s:
                s = sorted(self._samples)
                self.baseline = s[len(s) // 2]
            self._prev = (now, value)
            self.level = S_OK
            return self.level
        self.drift = value - self.baseline
        self.peak_drift = max(self.peak_drift, self.drift)
        fast = False
        if self._prev is not None and now > self._prev[0]:
            rate = (value - self._prev[1]) / (now - self._prev[0])
            fast = rate >= self.rate_drop
        self._prev = (now, value)
        if fast:
            self._fast_since = self._fast_since if self._fast_since is not None else now
        else:
            self._fast_since = None
        fast_long = self._fast_since is not None and now - self._fast_since >= self.rate_s
        if self.drift >= self.drop or fast_long:
            self.level = S_DROP
        elif self.drift >= self.warn:
            self.level = S_WARN
        else:
            self.level = S_OK
        return self.level


class ContactDetector:
    """Contact of the carried object with a surface while the hand descends. The hand is commanded down along a setpoint that moves at
    `speed`; on contact the measured hand stops while the setpoint keeps going, so (measured height - setpoint height) rises above 0.
    contact = lag >= lag_m for `hold_s` seconds in a row. lag is positive when the measured hand is HIGHER than the setpoint."""

    def __init__(self, lag_m: float, hold_s: float):
        self.lag_m, self.hold_s = lag_m, hold_s
        self._since = None

    def reset(self) -> None:
        self._since = None

    def update(self, now: float, lag: float) -> bool:
        if lag is None or math.isnan(lag) or lag < self.lag_m:
            self._since = None
            return False
        self._since = self._since if self._since is not None else now
        return now - self._since >= self.hold_s


def cap_hand_closure(commanded: float, measured: float, overdrive: float) -> float:
    """Hand command while an object is held and the skill stops moving (STOP / HOLD / failure): never more than the measured closure plus
    `overdrive`, never more than the command already given. The Dex3 is position controlled, so the squeeze force grows with (command -
    measured): this keeps it bounded and never raises it. NaN measured = keep the command (nothing better is known) but not above 1."""
    c = 0.0 if commanded is None or math.isnan(commanded) else min(max(commanded, 0.0), 1.0)
    if measured is None or math.isnan(measured):
        return c
    return min(c, min(max(measured, 0.0), 1.0) + max(overdrive, 0.0))


@dataclass(frozen=True)
class PlaceCheck:
    ok: bool
    why: str = ""


def check_place_target(centre_z: float, floor_z: float, pelvis_h: float, *, min_reach_z_m: float, max_above_pelvis_m: float) -> PlaceCheck:
    """The put-down point (object centre z, map frame) against the arm's standing reach: `pelvis_h` = pelvis height above the floor. Below
    pelvis_h + min_reach_z_m (the floor) and above pelvis_h + max_above_pelvis_m (overhead: a carried load far from the body) are refused.
    Free space / surface type are NOT known to the skill (the point is operator-given): a perception-based check is a request, see REPORT."""
    if not all(math.isfinite(v) for v in (centre_z, floor_z, pelvis_h)):
        return PlaceCheck(False, "place height is not a finite number")
    rel = centre_z - floor_z - pelvis_h
    if rel < min_reach_z_m:
        return PlaceCheck(False, "placing below standing reach (the floor) is not supported: put it on a table")
    if rel > max_above_pelvis_m:
        return PlaceCheck(False, f"place point {rel:.2f} m above the pelvis: above the safe carry reach ({max_above_pelvis_m:.2f} m)")
    return PlaceCheck(True)
