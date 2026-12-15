"""Shared obstacle stage: runs in OperatorRuntime right after S1 `filter_base` and before `controller.step`, for every
control mode (teleop / curvature / waypoints / ros) and every controller (vendor, GR00T planner, ...).

Tightening only. Output (vx, vy, wz) is the input scaled by k in [0, 1] (same k for all three, so the curve is kept), or
zeros. It never raises a component or flips a sign. Rule: A2.6 speed-and-separation, v_max(d) = min(v_nom,
sqrt(2 a_stop max(0, d - d_margin))), applied to the translation speed hypot(vx, vy).

Direction of travel: +1 (forward corridor) when vx > 0 or (vx == 0 and vy != 0: lateral uses the forward corridor as the
best available proxy); -1 when vx < 0; none for a pure turn (vx = vy = 0). A pure turn passes only when the sensor is
healthy (or in the documented no-sensor state); it is zeroed when a sensor is configured but unhealthy.

Fail closed (reason in the result):
  - distance source returns None / raises / NaN / negative / non-number / bool  -> zero   ("no_reading", "bad_reading")
  - rear motion (-1) and the source gives None for the rear (no rear sensor)    -> zero   ("no_reading")
  - non-finite command components                                               -> zero   ("bad_command")
  - cap 0 (obstacle inside d_margin)                                            -> zero   ("blocked")
  - source returns +inf = "nothing in range" -> no limit ("clear"). Staleness is the source's job (DepthDistance returns
    None past `max_age_s`); the stage additionally treats a source that raises as no reading.

NO-SENSOR POLICY (distance=None): explicit state "no_sensor", never silent. Motion toward unknown space is NOT
free: forward/lateral translation is capped to `no_sensor_speed` (default: the S1 translation limit, i.e. no extra
slowdown because the robot is already at the first-walk envelope; set lower to slow it) and rear motion is blocked
unless `allow_rear_without_sensor` is set explicitly. The state carries warning="NO OBSTACLE SENSOR" which the runtime
shows in telemetry/status and logs as an event on every state change. Pure rotation passes. The stage is a planner-level
slow-down; it does NOT replace S1 or the vendor's protection.

Idempotent with PathFollower's own guard: both apply the same monotone cap, so a second application is a no-op.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

ZERO = (0.0, 0.0, 0.0)


@dataclass
class StageResult:
    cmd: tuple
    scale: float
    reason: str          # clear | capped | blocked | no_sensor | no_reading | bad_reading | bad_command | idle
    distance: float | None
    cap: float | None
    direction: int
    warning: str | None = None
    d_stop: float | None = None          # stopdist mode only: the stop distance this tick (m)
    held: str | None = None              # walk-hold / flip debounce: the SOFT cause that was held back this tick ("stopdist", "blocked", ...)
    hard: bool = False                   # this tick's cut (zero translation) is a HARD cause: never delayed, never held

    def to_dict(self) -> dict:
        out = {"distance": self.distance, "cap": self.cap, "scale": self.scale, "reason": self.reason,
               "direction": self.direction, "warning": self.warning}
        if self.held is not None or self.hard:
            out.update({"held": self.held, "hard": self.hard})
        if self.d_stop is not None:      # stopdist mode: the extra keys (the default ramp mode's dict is unchanged)
            out.update({"mode": "stopdist", "d_stop": round(self.d_stop, 3)})
        return out


def dataclasses_replace_hard(r: "StageResult", hard: bool) -> "StageResult":
    import dataclasses
    return dataclasses.replace(r, hard=hard) if hard else r


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


RECOMMENDED_CONFIRM_FRAMES = 3      # used by the runtime wiring (cli.py, isaac/session.py)
RECOMMENDED_CONFIRM_S = 0.3
# Command shaping (2026-11-28 SONIC command audit): the class defaults are OFF (the older tests rely on them); the wiring turns them on.
RECOMMENDED_CAP_FLIP_TICKS = 3      # a cap flip open -> 0 and 0 -> open must persist this many ticks ...
RECOMMENDED_CAP_FLIP_S = 0.15       # ... spanning at least this long (soft causes only; HARD causes are never delayed)
RECOMMENDED_WALK_HOLD_S = 1.5       # once a walk has started: no IDLE from a SOFT cause for this long


@dataclass
class ObstacleStage:
    distance: Callable[[int], float | None] | None = None
    a_stop: float = 0.3
    d_margin: float = 0.5          # >= 0.5 m at 0.2 m/s until G8 is measured
    v_nominal: float = math.inf
    no_sensor_speed: float = math.inf   # cap on translation speed when no source is configured (runtime sets the S1 limit)
    allow_rear_without_sensor: bool = False
    # Turning while translation is blocked (real robot 2026-11-27: scale 0.0 'blocked' for ~1 s while the operator turned with W held):
    # the TRANSLATION stops, the yaw rate is kept (at most turn_wz_max) when the blocking reading is at least turn_clearance_m away (the
    # body sweeps ~0.45 m when it turns). 0 = the old behaviour (everything zero).
    turn_clearance_m: float = 0.45
    turn_wz_max: float = 0.25
    # Safety review 2026-11-27. MEDIUM-3: a PURE turn is also blocked when a reading ahead or behind is closer than turn_clearance_m (the
    # body and arms sweep it); False = the old rule (a pure turn always passes with a healthy source).
    pure_turn_clearance: bool = True
    # HIGH-2: short-term obstacle memory per direction. The inverted head lidar loses a LOW obstacle as it gets closer (a 0.4 m box is seen
    # only beyond ~0.6 m); a reading under memory_range_m is kept and reduced by the commanded travel toward it, and the stage uses
    # min(reading, memory). It is forgotten only after memory_s (once walked), after backing away memory_clear_back_m, or when a MEASURED
    # turn has taken the remembered point out of the walking corridor (P6 HIGH-2, below); a FARTHER reading never replaces it. 0 = off.
    memory_s: float = 5.0
    memory_range_m: float = 1.0
    memory_clear_back_m: float = 0.3
    # Glitch debounce (sim c2g 2026-11-28, C1#0 C3#1 C5#1): a reading enters (or tightens) the memory only after it was seen below
    # memory_range_m in memory_confirm_frames CONSECUTIVE control ticks spanning >= memory_confirm_s. A single camera/costmap flicker
    # (0.5 m, then inf) never latches. The LIVE reading is still used at once (min with any existing memory), so a real near obstacle
    # stops the robot in the very first frame; only the latching is delayed. The CLASS default 1 / 0.0 = the old behaviour (latch at once;
    # the older tests rely on it); the robot CLI and the sim session turn it on (RECOMMENDED_CONFIRM_*), robot_runtime.yaml can override.
    memory_confirm_frames: int = 1
    memory_confirm_s: float = 0.0
    # Review P6 HIGH-2: the turn release uses the MEASURED heading (`measured_yaw`, set by the runtime every tick from the IMU; None =
    # unknown: no turn release at all, fail closed), never the commanded yaw rate. The remembered point (straight ahead at the remaining
    # distance rem when it was seen) is released only when the measured net turn t has moved it out of the corridor: |t| >= pi/2 (beside or
    # behind) or rem * |sin t| > memory_clear_lateral_m (corridor half width 0.35 + 0.10). A memory at 0.32 m therefore needs a quarter
    # turn; one at 0.65 m about 0.77 rad. Either turn direction (the point is a single remembered point straight ahead).
    memory_clear_lateral_m: float = 0.45
    measured_yaw: float | None = None
    # The turn_memory slow turn (sim P4 d4) is allowed only when the remembered distance is >= turn_memory_min_m: closer than that, the
    # swinging hands (~0.45 m radius) could hit what the memory says is there. Escape then: back away (S), the operator release
    # (CLEAR MEMORY while standing), or move the robot by hand / with the remote.
    turn_memory_min_m: float = 0.40
    # 2026-11-28 DEADLOCK FIX (remembered 0.3993 m vs the 0.40 m rule above: forward blocked by the stop distance, the slow turn blocked
    # by turn_memory_min_m, and no rear sensor to back away: the robot was trapped). Below turn_memory_min_m the slow turn is now allowed
    # too when (a) the LIVE front reading is clear of the turn clearance (no live source confirms anything inside it), (b) the memory is
    # not closer than turn_memory_floor_m (an obstacle that close is in contact range: operator action), (c) the heading is measured (the
    # turn must be able to release the memory), and (d) at most turn_memory_close_s of such turning has been spent on this memory
    # (cumulative; then it is blocked again with the usual message). Forward motion stays blocked by the stop distance / the memory.
    # turn_memory_close_s = 0 gives the old rule (no close slow turn).
    turn_memory_floor_m: float = 0.25
    turn_memory_close_s: float = 15.0
    # 2026-11-28 nav review (n3#1: memory 0.425 m latched 10 s while the live reading was 0.7-0.9 m -> 'no motion' STOP). FAR-READING RELEASE:
    # a remembered point is also released when the LIVE reading (the source's own, without the memory) has stayed more than
    # memory_release_margin_m BEYOND the remembered distance for memory_release_s in a row (0 = off; any nearer or missing reading restarts
    # the clock). ONLY for remembered points the camera could see: below memory_release_min_m (the camera's blind_until ~0.38 m + 0.02) a low
    # object is invisible to the camera and the lidar is blind inside ~1 m, so a far reading proves nothing: such a memory keeps ONLY the
    # measured-turn release above (or back-away / expiry / operator CLEAR MEMORY). A real obstacle that is still there is read again at once
    # (live reading near), re-latches after the usual debounce, and so stops the robot again.
    memory_release_s: float = 3.0
    memory_release_margin_m: float = 0.15
    memory_release_min_m: float = 0.40
    # The memory's travel is integrated from the command SENT; SONIC really walks ~0.77x of it at 0.3 m/s (sim review). Travel TOWARD the
    # memory keeps the full commanded speed (never under-counts the approach); travel AWAY (back-away release) and the 'moved' clock count
    # only memory_travel_gain of the command, so a release by motion is never earlier than the robot's real motion. `measured_speed`
    # (m/s, set by the runtime when it has one; None = not wired) caps those release terms further: min(commanded, measured).
    memory_travel_gain: float = 0.75
    measured_speed: float | None = None
    # Command shaping (2026-11-28 SONIC command audit: 43 messages in 2 s, 6 IDLE<->walk flips). SOFT cuts (see _is_hard) of a walk that
    # started less than walk_hold_s ago are not applied (the robot keeps the walk it has, at most the speed last allowed, never more than
    # requested); HARD cuts always act at once. A soft cut also needs cap_flip_ticks consecutive ticks AND cap_flip_s seconds before the
    # output drops to 0, and after a cut the release (0 -> open) needs the same persistence. Class defaults: off (1 / 0 / 0).
    cap_flip_ticks: int = 1
    cap_flip_s: float = 0.0
    walk_hold_s: float = 0.0
    walk_hold_min_mps: float = 0.1        # a translation at or above this counts as "walking" (SONIC SLOW_WALK starts at 0.1 m/s)
    hard_floor_m: float = 0.30            # HARD obstacle: the nearest reading (live, or a memory) is closer than
    hard_margin_m: float = 0.05           # max(hard_floor_m, brake distance + reaction travel at the current speed + hard_margin_m)
    # Review P4 HIGH-A: only motion the robot can PERFORM counts as a RELEASE: a command below walk_min_mps (SONIC's dead band) is sent as
    # IDLE; backing away and the time expiry (which starts once the robot has moved >= 0.1 m since the reading) count only walking speeds.
    # Review P6 MEDIUM-2: travel TOWARD the memory shrinks it at ANY commanded speed above move_eps_mps (conservative: with walk_hysteresis
    # the robot really walks at 0.1-0.3 m/s; without it the memory only shrinks faster). The CLI sets walk_min_mps from the controller.
    walk_min_mps: float = 0.3
    move_eps_mps: float = 0.02
    # Guard MODE (user request 2026-11-28). "ramp" (default, unchanged): the translation is capped to sqrt(2 a_stop (d - d_margin)).
    # "stopdist": the translation passes UNCHANGED while the reading d >= d_stop(v), and is zeroed (reason "stopdist") below it, with no
    # gradual slow-down. d_stop(v) = stop_table(v) (measured IDLE-brake stop distance, linear, clamped at the ends) + reaction_s * v
    # (guard staleness + a control tick; a source's own scan age raises it) + stop_margin_m. Turning in place while blocked follows the
    # same rule as in ramp mode. NOTE: a smaller margin does NOT improve the head lidar's low-obstacle blind zone (~0.6 m); the memory does.
    mode: str = "ramp"
    stop_table: tuple = ((0.30, 0.084), (0.40, 0.131), (0.50, 0.187))
    reaction_s: float = 0.4
    stop_margin_m: float = 0.15
    # Turn clearance for a turn AWAY from the nearer front sector (heading-aware sources only: the +-45 deg corridors tell left from
    # right); None = turn_clearance_m (both 0.45 as before). A turn toward it, or when the source cannot tell, uses turn_clearance_m.
    turn_clearance_away_m: float | None = None
    # STEER PASS (default OFF): in stopdist mode a stop distance crossed by a cell that the COMMANDED direction no longer points at is not a
    # stop. With steer_pass on, the translation passes below d_stop (never below the hard floor / brake distance, which stay HARD) when
    #  (a) a LIVE blocker (cost-map / lidar) exists but the source's swept_run(heading, steer_swept_half_m) along the commanded walk direction
    #      is >= d_stop + steer_extra_run_m (the body, not the +-footprint strip along body x, is what must clear it), and
    #  (b) a remembered point that is closer than d_stop is geometrically OUT of the swept body: its position is tracked in 2-D (the latched
    #      lateral when the source has nearest_y, else anywhere in the +-0.37 m strip; the displacement dead-reckoned from the commands sent;
    #      the turn MEASURED) and must be > memory_clear_lateral_m from the commanded walk line (or behind it, and outside the hard floor).
    #      A memory still in the swept body, or when the heading is not measured, keeps the stop as before. Needs a distance source with swept_run (RunnerClearance); without it nothing passes.
    steer_pass: bool = False
    steer_swept_half_m: float = 0.40
    steer_extra_run_m: float = 0.25
    # ARC CHECK (2026-12-15, user request; default OFF, simulation/tests only until the numbers are approved): while translating AND turning,
    # the distance is measured along the arc the body will take (commanded and measured yaw rate), not along the straight heading. The first
    # v * arc_lag_s metres are still checked straight (the body starts to turn about 1.3 s after the command). Needs a source with
    # arc_distance() (the depth guard); the obstacle memory is fed with the arc reading; no source answer keeps the straight rule.
    arc_aware: bool = False
    arc_lag_s: float = 1.3
    arc_extra_half_m: float = 0.05
    arc_wz_min: float = 0.05
    clock: Callable[[], float] = time.monotonic
    last: StageResult | None = field(default=None, init=False)
    _mem: dict = field(default_factory=dict, init=False, repr=False)
    _t_last: float | None = field(default=None, init=False, repr=False)
    _cand: dict = field(default_factory=dict, init=False, repr=False)
    _tick: int = field(default=0, init=False, repr=False)
    _shape_st: dict = field(default_factory=dict, init=False, repr=False)
    _tm_close: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if self.a_stop <= 0 or self.d_margin < 0 or not self.no_sensor_speed > 0:
            raise ValueError("a_stop > 0, d_margin >= 0, no_sensor_speed > 0")
        if not (_num(self.memory_clear_lateral_m) and self.memory_clear_lateral_m >= 0.35 and _num(self.turn_memory_min_m)
                and self.turn_memory_min_m >= 0.0 and _num(self.walk_min_mps) and self.walk_min_mps > 0 and _num(self.move_eps_mps)
                and 0 < self.move_eps_mps < self.walk_min_mps):
            raise ValueError("memory_clear_lateral_m >= 0.35 (the corridor half width), turn_memory_min_m >= 0, 0 < move_eps_mps < walk_min_mps")
        if not (isinstance(self.memory_confirm_frames, int) and not isinstance(self.memory_confirm_frames, bool)
                and 1 <= self.memory_confirm_frames <= 50 and _num(self.memory_confirm_s) and 0.0 <= self.memory_confirm_s <= 2.0):
            raise ValueError("memory_confirm_frames 1..50 (int), memory_confirm_s 0..2 s")
        if not (isinstance(self.cap_flip_ticks, int) and not isinstance(self.cap_flip_ticks, bool) and 1 <= self.cap_flip_ticks <= 50
                and _num(self.cap_flip_s) and 0.0 <= self.cap_flip_s <= 2.0 and _num(self.walk_hold_s) and 0.0 <= self.walk_hold_s <= 5.0
                and _num(self.walk_hold_min_mps) and 0.0 < self.walk_hold_min_mps <= 0.8 and _num(self.hard_floor_m) and 0.0 <= self.hard_floor_m <= 2.0 and _num(self.hard_margin_m) and 0.0 <= self.hard_margin_m <= 1.0
                and _num(self.turn_memory_floor_m) and 0.0 <= self.turn_memory_floor_m <= self.turn_memory_min_m
                and _num(self.turn_memory_close_s) and 0.0 <= self.turn_memory_close_s <= 60.0):
            raise ValueError("cap_flip_ticks 1..50 (int), cap_flip_s 0..2, walk_hold_s 0..5, walk_hold_min_mps (0, 0.8], hard_floor_m 0..2, "
                             "0 <= turn_memory_floor_m <= turn_memory_min_m, turn_memory_close_s 0..60")
        if not (_num(self.memory_release_s) and 0.0 <= self.memory_release_s <= 60.0 and _num(self.memory_release_margin_m)
                and 0.0 <= self.memory_release_margin_m <= 1.0 and _num(self.memory_release_min_m) and 0.0 <= self.memory_release_min_m <= 2.0
                and _num(self.memory_travel_gain) and 0.0 < self.memory_travel_gain <= 1.0):
            raise ValueError("memory_release_s 0..60, memory_release_margin_m 0..1, memory_release_min_m 0..2, 0 < memory_travel_gain <= 1")
        if self.mode not in ("ramp", "stopdist"):
            raise ValueError("mode: ramp | stopdist")
        if not (isinstance(self.steer_pass, bool) and _num(self.steer_swept_half_m) and 0.3 <= self.steer_swept_half_m <= 1.0
                and _num(self.steer_extra_run_m) and 0.0 <= self.steer_extra_run_m <= 2.0):
            raise ValueError("steer_pass: bool, steer_swept_half_m 0.3..1.0 (not below the 0.37 m footprint half width + 3 cm of the "
                             "body), steer_extra_run_m 0..2")
        tab = tuple(tuple(float(v) for v in r) for r in self.stop_table)
        if not tab or any(len(r) != 2 or not (r[0] > 0 and 0 <= r[1] <= 2.0) for r in tab) or list(tab) != sorted(tab):
            raise ValueError("stop_table: ((speed > 0, stop distance 0..2 m), ...) sorted by speed")
        self.stop_table = tab
        if not (_num(self.reaction_s) and 0 <= self.reaction_s <= 2.0 and _num(self.stop_margin_m) and 0 <= self.stop_margin_m <= 1.0):
            raise ValueError("reaction_s 0..2 s, stop_margin_m 0..1 m")
        if not (_num(self.turn_clearance_m) and self.turn_clearance_m >= 0) or (
                self.turn_clearance_away_m is not None and not (_num(self.turn_clearance_away_m) and 0 <= self.turn_clearance_away_m <= self.turn_clearance_m)):
            raise ValueError("turn_clearance_m >= 0; turn_clearance_away_m in 0..turn_clearance_m (or None)")

    def d_stop(self, v: float) -> float:
        """Stop distance at translation speed v (stopdist mode): measured brake distance + reaction travel + margin."""
        tab, v = self.stop_table, abs(float(v))
        if v <= tab[0][0]:
            brake = tab[0][1] * (v / tab[0][0])
        elif v >= tab[-1][0]:
            # LOW-1: EXTRAPOLATE above the last measured speed (never clamp): the larger of the last segment's slope and v^2 scaling
            (va, da), (vb, db) = (tab[-2], tab[-1]) if len(tab) > 1 else ((0.0, 0.0), tab[-1])
            slope = max(0.0, (db - da) / (vb - va)) if vb > va else 0.0
            brake = max(db + slope * (v - vb), db * (v / vb) ** 2)
        else:
            brake = next(d0 + (d1 - d0) * (v - v0) / (v1 - v0) for (v0, d0), (v1, d1) in zip(tab, tab[1:]) if v <= v1)
        react = self.reaction_s
        age = getattr(self.distance, "scan_age", None)
        if callable(age):
            try:
                a = age()
                if _num(a) and a >= 0:
                    react = max(react, a + 0.1)          # the source's own scan age plus a tick
            except Exception:  # noqa: BLE001
                pass
        return brake + react * v + self.stop_margin_m

    def _turn_clearance_for(self, wz: float) -> float:
        """turn_clearance_m, or turn_clearance_away_m when the turn rotates AWAY from the nearer front sector (+-45 deg corridors)."""
        away_c = self.turn_clearance_away_m
        if away_c is None or not getattr(self.distance, "heading_aware", False) or wz == 0.0:
            return self.turn_clearance_m
        try:
            dl = self.distance(1, math.radians(45.0))
            dr = self.distance(1, math.radians(-45.0))
        except Exception:  # noqa: BLE001
            return self.turn_clearance_m
        if not (_num(dl) or dl == math.inf) or not (_num(dr) or dr == math.inf) or dl == dr:
            return self.turn_clearance_m
        obstacle_left = dl < dr
        away = (wz < 0) if obstacle_left else (wz > 0)       # CCW (wz > 0) turns the front toward the left
        return away_c if away else self.turn_clearance_m

    def _turn_free(self, wz: float) -> bool:
        """A turn in place that the forward corridor would hold, but the real distances allow: nothing within turn_clearance_m of
        the body axis on either side, or a turn AWAY from the only near side, which is still turn_clearance_away_m off. Needs a
        source with turn_sides() and turn_clearance_away_m set; otherwise False (the corridor rule decides, as before)."""
        away_m, sides = self.turn_clearance_away_m, getattr(self.distance, "turn_sides", None)
        if away_m is None or sides is None or not (_num(wz) and wz != 0.0):
            return False
        try:
            left, right = (float(v) for v in sides())
        except Exception:  # noqa: BLE001 - no reading of the sides: the corridor rule decides
            return False
        if left != left or right != right:
            return False
        if min(left, right) >= self.turn_clearance_m:
            return True
        near_left = left < right
        away = (wz < 0) if near_left else (wz > 0)           # CCW (wz > 0) turns the front toward the left
        return away and min(left, right) >= away_m and max(left, right) >= self.turn_clearance_m

    @property
    def has_sensor(self) -> bool:
        return self.distance is not None

    def cap_for(self, d: float) -> float:
        return min(self.v_nominal, math.sqrt(2.0 * self.a_stop * max(0.0, d - self.d_margin)))

    def _read(self, direction: int, heading: float = 0.0, cmd=None):
        """The source's reading (heading-aware when the source accepts a heading: MEDIUM-2), combined with the memory (HIGH-2)."""
        try:
            if getattr(self.distance, "heading_aware", False):       # e.g. GuardClient: a corridor turned into the travel direction
                d = self.distance(direction, heading)
            else:
                d = self.distance(direction)
        except Exception:  # noqa: BLE001 - a crashing source is no reading
            d = None
        if d is not None and cmd is not None:
            d = self._arc(cmd, direction, d)                     # the path the body will take, before the memory sees the reading
        self.__dict__.setdefault("_raw", {})[direction] = d      # the source's own (current) reading, without the memory
        if d is None:
            return None
        if self.memory_s <= 0.0 or not isinstance(d, (int, float)) or isinstance(d, bool) or d != d or d < 0:
            return d
        now = self.clock()
        m = self._mem.get(direction)
        if m is not None and ((m["moved"] >= 0.1 and now - m["t"] > self.memory_s) or m["travel"] < -self.memory_clear_back_m
                              or self._turned_out(m)):
            self._mem.pop(direction, None)
            m = None
        rem = None if m is None else max(0.0, m["d0"] - m["travel"])
        if m is not None and self._far_released(m, d, rem, now):
            self._mem.pop(direction, None)
            m, rem = None, None
        if d < self.memory_range_m and (rem is None or d <= rem):
            if self._confirmed(direction, now):
                self._mem[direction] = {"d0": float(d), "t": now, "travel": 0.0, "moved": 0.0, "yaw0": self._yaw_now(),
                                        "px": 0.0, "py": 0.0, "y0": self._lateral_now(direction)}
            return d                                       # the live reading counts at once, latched or not
        self._cand.pop(direction, None)                    # not near (or farther than the memory): the run of near frames is broken
        return d if rem is None else min(d, rem)

    def _lateral_now(self, direction: int):
        """Body y (m) of the cell behind the reading at this moment, when the source can tell (nearest_y); else None (unknown)."""
        f = getattr(self.distance, "nearest_y", None) if direction > 0 else None
        try:
            y = f() if callable(f) else None
        except Exception:  # noqa: BLE001
            return None
        return float(y) if _num(y) else None

    def _far_released(self, m, d, rem: float, now: float) -> bool:
        """Far-reading release (memory_release_s): the live reading stayed > memory_release_margin_m beyond the remembered distance for
        memory_release_s, and the remembered point was above the camera's blind zone (memory_release_min_m). A gap between calls (> 0.5 s:
        the stage was not running) restarts the clock; nothing counts from before."""
        if self.memory_release_s <= 0.0:
            return False
        last = m.get("far_last")
        m["far_last"] = now
        if not (rem >= self.memory_release_min_m and d > rem + self.memory_release_margin_m):    # inf counts as far
            m["far_t0"] = None
            return False
        if m.get("far_t0") is None or (last is not None and now - last > 0.5):
            m["far_t0"] = now
            return False
        return now - m["far_t0"] >= self.memory_release_s

    def _confirmed(self, direction: int, now: float) -> bool:
        """Debounce: True once near readings were seen on memory_confirm_frames consecutive ticks over >= memory_confirm_s."""
        c = self._cand.get(direction)
        if c is None or c["tick"] < self._tick - 1:        # first near frame, or a tick without one in between
            c = self._cand[direction] = {"tick": self._tick, "n": 1, "t0": now}
        elif c["tick"] != self._tick:                      # the next tick (_read can run twice in one tick: counted once)
            c["tick"] = self._tick
            c["n"] += 1
        return c["n"] >= self.memory_confirm_frames and now - c["t0"] >= self.memory_confirm_s

    def _close_turn_ok(self, front: float) -> tuple[bool, str]:
        """Close slow turn (remembered point inside turn_memory_min_m, live front clear of the turn clearance): allowed while the memory is
        not inside turn_memory_floor_m, the heading is measured and the cumulative budget turn_memory_close_s of this memory is not spent."""
        if self.turn_memory_close_s <= 0.0:
            return False, "close slow turn disabled"
        if front < self.turn_memory_floor_m:
            return False, f"inside the {self.turn_memory_floor_m:.2f} m contact floor"
        if self._yaw_now() is None:
            return False, "heading unknown: the turn could not release it"
        m = self._mem.get(1)
        key = None if m is None else (m["t"], m["d0"])
        st = self._tm_close
        if st.get("key") != key:
            st.clear()
            st["key"], st["used"] = key, 0.0
        if st["used"] >= self.turn_memory_close_s:
            return False, f"close slow turn budget {self.turn_memory_close_s:.0f} s spent"
        st["used"] += getattr(self, "_dt_tick", 0.0)
        return True, ""

    def _yaw_now(self) -> float | None:
        y = self.measured_yaw
        return float(y) if _num(y) else None

    def _turned_out(self, m) -> bool:
        """P6 HIGH-2: has the MEASURED net turn since the memory was set moved the remembered point out of the corridor?"""
        y = self._yaw_now()
        if y is None:
            return False                                  # heading unknown: never released by turning (fail closed)
        if m.get("yaw0") is None:
            m["yaw0"] = y                                 # first measurement: count from here (under-counts, never over-counts)
            return False
        t = abs(math.remainder(y - m["yaw0"], 2 * math.pi))
        rem = max(0.0, m["d0"] - m["travel"])
        return t >= math.pi / 2 or rem * math.sin(t) > self.memory_clear_lateral_m

    def clear_memory(self) -> dict:
        """The operator's deliberate release (runtime.clear_obstacle_memory, logged). Never automatic (not on re-arm). Returns what it held."""
        held = {d: round(max(0.0, m["d0"] - m["travel"]), 3) for d, m in self._mem.items()}
        self._mem.clear()
        self._cand.clear()
        source_clear = getattr(self.distance, "clear_memory", None)      # a source with its own memory (nav/footprint_guard)
        if callable(source_clear):
            source_clear()
        return held

    def _integrate(self, cmd_out) -> None:
        """The command SENT last tick, over the time since then (what the robot executed in that interval)."""
        now = self.clock()
        dt = 0.0 if self._t_last is None else max(0.0, min(0.5, now - self._t_last))
        self._t_last = now
        self._dt_tick = dt
        sp = math.hypot(cmd_out[0], cmd_out[1])
        # release terms (backing away, 'moved'): the command SENT overstates what SONIC walks (~0.77x), so scale it down (and cap by the
        # measured speed when the runtime provides one); toward-travel keeps the full command (never under-counts the approach)
        sp_rel = sp * self.memory_travel_gain
        ms = self.measured_speed
        if _num(ms) and ms >= 0.0:
            sp_rel = min(sp_rel, float(ms))
        walk = sp_rel if sp >= self.walk_min_mps - 1e-9 else 0.0   # below the dead band SONIC stands (IDLE): no release by motion
        creep = sp if sp > self.move_eps_mps else 0.0             # P6 MEDIUM-2: travel TOWARD it counts at any speed (conservative)
        yn = self._yaw_now()
        for direction, m in self._mem.items():
            if "px" in m and direction > 0:        # the robot's displacement since latching in the latching frame (steer_pass geometry only)
                if yn is None or m.get("yaw0") is None:
                    m["pos_ok"] = False
                else:
                    rel = math.remainder(yn - m["yaw0"], 2 * math.pi)
                    c_, s_ = math.cos(rel), math.sin(rel)
                    g = self.memory_travel_gain
                    m["px"] += g * (c_ * cmd_out[0] - s_ * cmd_out[1]) * dt * (1.0 if sp >= self.walk_min_mps - 1e-9 else 0.0)
                    m["py"] += g * (s_ * cmd_out[0] + c_ * cmd_out[1]) * dt * (1.0 if sp >= self.walk_min_mps - 1e-9 else 0.0)
            toward = creep if cmd_out[0] * direction > 0 else (-walk if cmd_out[0] * direction < 0 else 0.0)   # MEDIUM-A: hypot(vx, vy)
            m["travel"] += toward * dt
            m["moved"] += walk * dt

    def apply(self, cmd) -> StageResult:
        self._tick += 1
        try:
            self._integrate(getattr(self, "_last_out", ZERO))
        except Exception:  # noqa: BLE001 - the memory never breaks the stage
            pass
        r = self._apply(cmd)
        try:
            wz = float(cmd[2])
        except (TypeError, ValueError, IndexError):
            wz = 0.0
        if (r.reason in ("blocked", "stopdist") and self.turn_wz_max > 0.0 and r.distance is not None and math.isfinite(wz) and wz != 0.0
                and r.distance >= self._turn_clearance_for(wz)):
            lim = self.turn_wz_max
            r = StageResult((0.0, 0.0, max(-lim, min(lim, wz))), 0.0, "turn_only", r.distance, 0.0, r.direction, r.warning, r.d_stop)
        r = self._shape(cmd, r)
        self._last_out = r.cmd
        self.last = r
        return r

    # ------------------------------------------------------------------------------------------------------------------------------
    # Command shaping (2026-11-28 SONIC command audit). SOFT vs HARD cuts of a walk (translation reduced below walk_hold_min_mps):
    #   HARD (act at once, never delayed or held; default when unsure): no_reading / bad_reading / bad_command / no_sensor (fail closed);
    #     the nearest reading (live or memory, = result.distance) closer than the hard floor max(hard_floor_m, brake distance + reaction
    #     travel at the current speed), or no distance in the result; anything NOT listed as soft below. Rationale: these either mean the
    #     stage is blind, or the robot cannot stop in the distance left (the IDLE brake needs ~0.15-0.16 m at 0.3 m/s plus the reaction).
    #     (Memory counts here although it is not a live reading: the head lidar's blind zone means a LOW obstacle inside ~0.6 m is known ONLY
    #     from the memory; ignoring it for 1.5 s of walking would drive into it.)
    #   SOFT (may be held for walk_hold_s from the walk start, and need cap_flip_ticks / cap_flip_s of persistence): reason stopdist, blocked
    #     or turn_only/capped with a reading that is at or above the hard floor, i.e. the stop distance / the ramp cap was crossed by
    #     reading noise or a marginal reading but the robot still has room to brake.
    # The operator-side causes (STOP, HOLD / key release, deadman, permit loss, disarm, tilt, arrival brake) never reach this code as an
    # obstacle: they zero the REQUEST, and a zero request has nothing to hold (the output is never above the request).
    def _brake_dist(self, v: float) -> float:
        """Brake distance + reaction travel at translation speed v (the stopdist formula without its margin)."""
        return self.d_stop(v) - self.stop_margin_m

    def _is_hard(self, r: StageResult, speed: float) -> bool:
        if r.reason not in ("stopdist", "blocked", "turn_only", "capped", "clear", "hold"):
            return True                                   # no_reading, bad_reading, bad_command, no_sensor, anything unknown
        d = r.distance
        if d is None or not _num(d):
            return True
        return d < max(self.hard_floor_m, self._brake_dist(speed) + self.hard_margin_m)

    def _shape(self, cmd, r: StageResult) -> StageResult:
        if self.cap_flip_ticks <= 1 and self.cap_flip_s <= 0.0 and self.walk_hold_s <= 0.0:
            return r
        now, st = self.clock(), self._shape_st
        if st.get("t") is not None and not (0.0 <= now - st["t"] <= 0.5):
            st.clear()                                    # a gap (disarmed ticks, a stall, a clock step): nothing from before counts
        st["t"] = now
        floor = self.walk_hold_min_mps
        in_sp, out_sp = math.hypot(cmd[0], cmd[1]), math.hypot(r.cmd[0], r.cmd[1])
        if in_sp < floor:                                 # nothing requested to walk: nothing to hold or debounce
            st.pop("walk_t0", None), st.pop("cut", None), st.pop("soft", None)
            return r
        if out_sp >= floor:                               # the translation passes
            cut = st.get("cut")
            if cut is not None:                                    # release after a cut: must persist cap_flip_ticks / cap_flip_s
                rel = st.setdefault("rel", {"n": 0, "t0": now})
                rel["n"] += 1
                if rel["n"] < self.cap_flip_ticks or now - rel["t0"] < self.cap_flip_s:
                    return StageResult(ZERO, 0.0, "release_hold", r.distance, 0.0, r.direction, "releasing after a cap flip", r.d_stop, None, False)
            st.pop("cut", None), st.pop("rel", None), st.pop("soft", None)
            st.setdefault("walk_t0", now)
            st["last_out"] = (out_sp, r.cmd)
            return r
        # in_sp >= floor and the output has no translation: a cut
        st.pop("rel", None)
        walking = "walk_t0" in st
        speed = max(in_sp, st["last_out"][0]) if walking else in_sp
        hard = self._is_hard(r, speed)
        if not walking or hard:                           # standing (stay cut) or a HARD cause: act now
            st.pop("walk_t0", None), st.pop("soft", None)
            st["cut"] = True
            return dataclasses_replace_hard(r, hard)
        sc = st.setdefault("soft", {"n": 0, "t0": now})
        sc["n"] += 1
        persisted = sc["n"] >= self.cap_flip_ticks and now - sc["t0"] >= self.cap_flip_s
        held = now - st["walk_t0"] < self.walk_hold_s
        if persisted and not held:
            st.pop("walk_t0", None), st.pop("soft", None)
            st["cut"] = True
            return r
        keep = min(1.0, st["last_out"][0] / in_sp)        # never more than requested, never more than the speed last allowed
        out = (cmd[0] * keep, cmd[1] * keep, r.cmd[2] if abs(r.cmd[2]) > 0.0 else cmd[2] * keep)
        why = "walk hold" if held else "flip debounce"
        return StageResult(out, keep, "hold", r.distance, r.cap, r.direction, f"{r.reason} held back ({why}, soft cause)", r.d_stop, r.reason, False)

    def _apply(self, cmd) -> StageResult:
        try:
            vx, vy, wz = cmd
        except (TypeError, ValueError):
            return StageResult(ZERO, 0.0, "bad_command", None, None, 0)
        if not (_num(vx) and _num(vy) and _num(wz)):
            return StageResult(ZERO, 0.0, "bad_command", None, None, 0)
        cmd = (float(vx), float(vy), float(wz))
        trans = math.hypot(vx, vy)
        direction = 0 if trans == 0.0 else (-1 if vx < 0 else 1)
        if self.distance is None:
            warn = "NO OBSTACLE SENSOR"
            if direction == 0:
                return StageResult(cmd, 1.0, "no_sensor", None, None, 0, warn)
            if direction < 0 and not self.allow_rear_without_sensor:
                return StageResult(ZERO, 0.0, "no_sensor", None, 0.0, direction, warn + ": rear motion blocked")
            return self._scale(cmd, trans, self.no_sensor_speed, "no_sensor", None, direction, warn)
        if direction == 0:
            if not self._healthy():
                return StageResult(ZERO, 0.0, "no_reading", None, 0.0, 0, self._source_why(1))
            if self.pure_turn_clearance and self.turn_clearance_m > 0.0 and cmd[2] != 0.0:
                # P4 MEDIUM-B: the FRONT only (the arms sweep forward; a spotter or a post behind must not block every turn)
                front = self._read(1)
                tc = self._turn_clearance_for(cmd[2])
                if (isinstance(front, (int, float)) and not isinstance(front, bool) and front == front and front < tc
                        and not self._turn_free(cmd[2])):
                    raw = self._raw.get(1)
                    if (isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw == raw and raw >= tc
                            and self.turn_wz_max > 0.0 and front < self.turn_memory_min_m):
                        # P6 HIGH-2 (b): only the memory blocks, but it is within the hands' reach: no slow turn (the swing could hit it),
                        # EXCEPT the bounded close slow turn (2026-11-28 deadlock fix, see turn_memory_close_s)
                        ok, why = self._close_turn_ok(float(front))
                        if not ok:
                            return StageResult(ZERO, 0.0, "blocked", float(front), 0.0, 0,
                                               f"obstacle memory {front:.2f} m ahead (closer than {self.turn_memory_min_m:.2f} m): no turn ({why}); back away (S), "
                                               "or after checking the way: CLEAR MEMORY while standing, or move the robot by hand / remote")
                    if (isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw == raw and raw >= tc
                            and self.turn_wz_max > 0.0):
                        # Sim P4 d4 deadlock: only the MEMORY is closer than the clearance (the current front reading is clear and
                        # observed, so nothing stands in the arms' sweep at arm height): allow a slow turn in place; the signed net
                        # MEASURED turn that takes the point out of the corridor then releases it (P6 HIGH-2). Walking forward stays blocked.
                        lim = self.turn_wz_max
                        return StageResult((0.0, 0.0, max(-lim, min(lim, cmd[2]))), 0.0, "turn_memory", float(front), 0.0, 0)
                    return StageResult(ZERO, 0.0, "blocked", float(front), 0.0, 0)          # the body would sweep into it
            return StageResult(cmd, 1.0, "clear", None, None, 0)
        heading = math.atan2(vy, vx) if direction > 0 else math.atan2(-vy, -vx)
        d = self._read(direction, heading, cmd)
        if d is None:
            return StageResult(ZERO, 0.0, "no_reading", None, 0.0, direction, self._source_why(direction))
        if not isinstance(d, (int, float)) or isinstance(d, bool) or d != d or d < 0 or d == -math.inf:
            return StageResult(ZERO, 0.0, "bad_reading", None, 0.0, direction)
        if self.mode == "stopdist":
            ds = self.d_stop(trans)
            if d == math.inf or d >= ds:                      # pass UNCHANGED (no ramp); v_nominal still caps as in ramp mode
                r = self._scale(cmd, trans, self.v_nominal, "clear", d, direction)
                return StageResult(r.cmd, r.scale, r.reason, r.distance, r.cap, r.direction, r.warning, ds)
            if self.steer_pass and direction > 0:
                r = self._steer_pass(cmd, heading, trans, float(d), ds)
                if r is not None:
                    return r
            return StageResult(ZERO, 0.0, "stopdist", float(d), 0.0, direction, None, ds)
        if d == math.inf:
            return self._scale(cmd, trans, self.v_nominal, "clear", d, direction)
        return self._scale(cmd, trans, self.cap_for(float(d)), "capped", float(d), direction)

    def _yaw_rate_now(self) -> float | None:
        """Measured yaw rate (rad/s) from the heading history of the last 0.5 s; None when the heading is not measured."""
        y = self._yaw_now()
        if y is None:
            return None
        now = self.clock()
        h = self.__dict__.setdefault("_yaw_hist", [])
        h.append((now, y))
        del h[:-40]
        old = [p for p in h if now - p[0] <= 0.5]
        if len(old) < 2 or old[-1][0] - old[0][0] < 0.2:
            return None
        return math.remainder(old[-1][1] - old[0][1], 2 * math.pi) / (old[-1][0] - old[0][0])

    def _arc(self, cmd, direction: int, d):
        """The straight reading `d`, or the distance along the turning path (arc_aware). Falls back to `d` when it cannot be judged."""
        wz = cmd[2]
        meas = self._yaw_rate_now() if self.arc_aware else None
        if not self.arc_aware or direction == 0 or (abs(wz) < self.arc_wz_min and (meas is None or abs(meas) < self.arc_wz_min)):
            return d
        fn = getattr(self.distance, "arc_distance", None)
        if fn is None:                                                   # no arc source: the straight rule
            return d
        try:
            rates = [wz] + ([meas] if meas is not None else [])
            a = fn(cmd[0], cmd[1], rates, self.arc_lag_s, self.arc_extra_half_m, self.arc_wz_min)
        except Exception:  # noqa: BLE001 - a failing arc check is no reading of its own: keep the straight one
            return d
        if a is None or not isinstance(a, (int, float)) or isinstance(a, bool) or a != a or a < 0:
            return d
        return float(a)

    def _memory_clear_of_path(self, m, heading: float) -> bool:
        """The remembered point is out of the swept body of the commanded walk direction `heading` (body frame). The point was latched at
        (d0, y0) in the heading frame yaw0 (y0 = the source's lateral if it has one, else anywhere in the +-0.37 m footprint strip); the
        robot's displacement since is dead-reckoned from the commands SENT (x memory_travel_gain, 0 below the walking floor) and its turn is
        MEASURED. Clear = along-track <= 0 (behind) or every lateral guess is > memory_clear_lateral_m from the walk line, AND the point is
        not inside the hard floor. Unknown heading / position: fail closed."""
        y, y0 = self._yaw_now(), m.get("yaw0")
        if y is None or y0 is None or m.get("pos_ok") is False or "px" not in m:
            return False
        rel = math.remainder(y - y0, 2 * math.pi)
        c, s_ = math.cos(rel), math.sin(rel)
        u = 0.15 if m.get("y0") is not None else 0.37
        yc = m["y0"] if m.get("y0") is not None else 0.0
        ch, sh = math.cos(heading), math.sin(heading)
        for yy in (yc - u, yc, yc + u):
            wx, wy = m["d0"] - m["px"], yy - m["py"]                  # the point relative to the robot, in the latching frame
            qx, qy = c * wx + s_ * wy, -s_ * wx + c * wy               # ... in the body frame now
            if math.hypot(qx, qy) < self.hard_floor_m:
                return False
            along, cross = qx * ch + qy * sh, -qx * sh + qy * ch
            if along > 0.0 and abs(cross) <= self.memory_clear_lateral_m:
                return False
        return True

    def _steer_pass(self, cmd, heading: float, trans: float, d: float, ds: float):
        """See steer_pass. None = keep the stop."""
        try:
            raw = self._raw.get(1)
            if not ((_num(raw) and raw >= 0) or raw == math.inf):
                return None
            m = self._mem.get(1)
            rem = None if m is None else max(0.0, m["d0"] - m["travel"])
            d_live = d
            if rem is not None and rem < ds:                       # the memory limits too: it must be out of the swept body
                if not self._memory_clear_of_path(m, heading):
                    return None
                d_live = raw                                       # then only the live reading counts
            hard = max(self.hard_floor_m, self._brake_dist(trans) + self.hard_margin_m)
            if d_live < hard:
                return None                                        # HARD stays hard
            if d_live >= ds:
                clear = True
            else:
                probe = getattr(self.distance, "swept_run", None)
                need = ds + self.steer_extra_run_m
                run = probe(heading, self.steer_swept_half_m, need + 0.5) if callable(probe) else None
                clear = _num(run) and run >= need
            if not clear:
                return None
            r = self._scale(cmd, trans, self.v_nominal, "clear", d_live, 1, "steering past an obstacle (steer_pass)")
            return StageResult(r.cmd, r.scale, r.reason, r.distance, r.cap, r.direction, r.warning, ds)
        except Exception:  # noqa: BLE001 - never a pass on a failure
            return None

    def _source_why(self, direction: int) -> str | None:
        """The distance source's own reason for a missing reading (RunnerClearance.why / GuardClient.reading), for the status; else None."""
        try:
            w = getattr(self.distance, "why", None)
            if callable(w):
                return w(direction) or None
            rd = getattr(self.distance, "reading", None)
            if callable(rd):
                return rd()[1] or None
        except Exception:  # noqa: BLE001 - diagnostic only
            return None
        return None

    def _healthy(self) -> bool:
        d = self._read(1)                                  # through the memory: a standing robot still records what is ahead
        return isinstance(d, (int, float)) and not isinstance(d, bool) and d == d and d >= 0

    @staticmethod
    def _scale(cmd, trans, cap, reason, d, direction, warn=None) -> StageResult:
        if cap <= 1e-6:
            return StageResult(ZERO, 0.0, "blocked" if reason == "capped" else reason, d, 0.0, direction, warn)
        if trans <= cap:
            return StageResult(cmd, 1.0, reason if reason != "capped" else "clear", d, cap, direction, warn)
        k = cap / trans
        return StageResult((cmd[0] * k, cmd[1] * k, cmd[2] * k), k, "capped" if reason == "capped" else reason, d, cap,
                           direction, warn)


CONFIG_KEYS = ("mode", "stop_table", "reaction_s", "stop_margin_m", "turn_clearance_m", "turn_clearance_away_m", "turn_wz_max",
               "a_stop", "d_margin", "memory_s", "memory_range_m", "memory_confirm_frames", "memory_confirm_s", "memory_clear_lateral_m", "turn_memory_min_m",
               "turn_memory_floor_m", "turn_memory_close_s", "memory_release_s", "memory_release_margin_m", "memory_release_min_m",
               "memory_travel_gain", "cap_flip_ticks", "cap_flip_s", "walk_hold_s", "walk_hold_min_mps", "hard_floor_m",
               "hard_margin_m", "steer_pass", "steer_swept_half_m", "steer_extra_run_m", "arc_aware", "arc_lag_s", "arc_extra_half_m", "arc_wz_min")


def configure(stage: "ObstacleStage", cfg: dict | None) -> "ObstacleStage":
    """Apply a config block (robot_runtime.yaml `obstacle_stage:`) to an existing stage IN PLACE (its distance source stays). Unknown
    keys or invalid values raise ValueError before anything changes."""
    import dataclasses
    cfg = dict(cfg or {})
    unknown = sorted(set(cfg) - set(CONFIG_KEYS))
    if unknown:
        raise ValueError(f"obstacle_stage: unknown keys {unknown}")
    if cfg.get("mode") == "stopdist" and "stop_table" not in cfg:
        raise ValueError("obstacle_stage: mode stopdist needs an explicit stop_table (measured brake distances; see "
                         "config/obstacle_stopdist_example.yaml) - the class default (Isaac medians) is not conservative")
    if "stop_table" in cfg:
        cfg["stop_table"] = tuple(tuple(float(v) for v in r) for r in cfg["stop_table"])
    checked = dataclasses.replace(stage, **cfg)          # runs __post_init__ validation on a copy
    for k in cfg:
        setattr(stage, k, getattr(checked, k))
    return stage


APPROACH_D_MARGIN_M, APPROACH_HARD_FLOOR_M = 0.30, 0.20


def approach(stage) -> None:
    """G1_APPROACH=1 (operator, 2026-12-14: walk up to a table). Walking stops at about 0.45 m from the body's centre line instead of
    0.65 m; the robot then walks on 0.13 m typically, 0.28 m nine times in ten (measured), so it ends 0.17 to 0.32 m away. The longest
    measured run-on, 0.46 m, would reach the table."""
    stage.d_margin, stage.hard_floor_m = APPROACH_D_MARGIN_M, APPROACH_HARD_FLOOR_M
