"""PipelineRunner (G1): CPU end-to-end integration of pose gate, depth guard, costmap, grasp branch and scheduler.

Stdlib + numpy only. One `tick(TickInput) -> TickOutput` per control step. The runner only OUTPUTS a base velocity
command (never actuates) plus grasp candidates. Fail closed everywhere: any missing/invalid input or exception gives a
zero command and a reason code, never an unhandled exception out of `tick`.

Order: (1) pose gate, (2) forward depth -> points -> gravity align -> ground fit -> corridor clearance, costmap,
SpeedSeparationGuard cap, tighten-only command, (3) SafetyStatus (stop wins, sticky `hold_ticks`), (4) isolated grasp
branch, (5) bounded event log, (6) phase scheduler hook, (7) per-stage timing.

Pose policy: only "none" and "stale" (dropout) are tolerated until `fresh_pose` expires (the gate's max age); an
unhealthy, high-variance, jumping or non-monotonic estimate stops immediately (it is evidence the estimate is wrong,
not merely absent).
Tick stamps must be finite, strictly increasing and may not jump forward more than `max_stamp_jump_s` past the last
accepted stamp; anything else is a hard stop `bad_stamp` and LATCHES (the runner stays stopped) until an explicit
`reset()`. This is deliberate fail-closed behaviour: a forward glitch would otherwise expire the obstacle memory TTL
and restore speed. A relocalisation, a localizer restart or a clock restart MUST call `reset()`, which clears the
obstacle memory, costmap, pose gate (`gate.reset()` alone is not enough), sticky hold, pending events and stamp
history. A non-numeric/NaN stamp is not time evidence: it stops that tick but does not latch.
Guard camera: `cfg.guard_camera` selects which depth frame the obstacle/ground analysis uses. "forward" (default) is the neck
camera. "down" runs the same analysis on the down-tilted camera, for a robot that has no forward camera: the floor the
camera cannot see out to `cfg.max_range` is reported as unexplained missing ground, i.e. a drop edge, so the speed cap
shrinks to what the camera really covers. Use it with `require_lidar=True` so the Livox covers the rest of the corridor.
Depth frames must be fresh: |tick stamp - frame stamp| <= `max_depth_age_s` (forward: hard stop `depth_stale`;
down camera: the grasp branch is skipped with an event, no safety stop).
Speed envelope: the output is clamped to `max_vx/max_vy/max_wz` (defaults = config/g1_limits.yaml base_vel_max) and
the obstacle cap applies to the planar speed hypot(vx, vy) by scaling vx, vy and wz together. With a zero cap
(obstacle stop) the whole command, including wz, is zero, EXCEPT for the bounded turn-in-place exception below.
Reverse motion (vx < 0) is stopped by the runner (`reverse_unsensed`) as defence in depth: there is no rear sensor.
`SpeedSeparationGuard` alone also fails closed for a direction that never had a reading (cap 0 immediately).

Turn-in-place exception (user decision 2026-11-10). A stop whose ONLY reason is `obstacle_stop` (the soft stop from
the corridor / costmap / obstacle memory) leaves the robot unable to rotate away. When, and only when, all hold:
the pose was accepted by the gate THIS tick (no dropout hold), ground_ok, depth fresh, costmap healthy, scheduler
fine, stamps fine, no hard fault this tick and no sticky hold left over from a hard fault, and no inflated-occupied
costmap cell has a CORNER within `turn_clearance_m` of the body centre, the output is (0, 0, clamp(wz, +-turn_wz_max)), the
reason `turn_only` is added and the status stays `stop` (translation is zero). vx and vy are always 0 in this mode;
any hard fault gives all zeros incl. wz. `turn_clearance_m` (default 0.45 m) is a PLACEHOLDER: body half-width ~0.2 m
plus ~0.25 m swept-arm margin; `turn_wz_max` defaults to max_wz / 2.
RAW vs RAW (no double counting): rotating about the body centre sweeps a circle of radius ~turn_clearance_m, and the
translation inflation (`inflation_radius` = robot radius) is a different margin. So the check uses the costmap's
UN-inflated `occupied()` cells (nearest-corner distance, bounded as cell-centre distance minus half the cell
diagonal, so a cell whose corner is inside the clearance blocks the turn even if its centre is outside) and the obstacle memory's RAW remembered points (body-frame position
of the depth return, any bearing, not only the forward corridor), both measured as Euclidean distance from the body
centre. The guard distance is NOT used: it is measured to the inflated edge and includes the stop margin. An
obstacle straight ahead at raw 0.6 m stops the robot (inflated edge at 0.3 m = d_margin) yet allows the turn; one at
raw 0.35 m, or a remembered one at 0.35 m (e.g. in the camera blind zone), does not. Memory with an unusable pose
blocks the turn.

Lidar fusion (optional `TickInput.lidar`, a body-frame `LidarFrame`). The forward camera has a ~1.1 m near-field blind
zone (a 0.3 m object nearer than ~0.7 m is invisible). A fresh lidar (|stamp - frame stamp| <= `max_lidar_age_s`) adds:
its clearance is min-combined with the camera's, its points join the camera's in the SAME costmap update (so the turn
rule and the stop use the fused map), and its nearest obstacle (raw body xy) feeds the obstacle memory when nearer than
the camera's. It only TIGHTENS: ground_ok, max_blind, depth freshness and every camera requirement are unchanged.
A lidar that is present but stale/invalid is "unavailable" (event `lidar_unavailable`); with `require_lidar` that, or
a missing lidar, is a hard stop `lidar_stale`. The lidar must also OBSERVE the near field: floor returns in the corridor
at x in (0.3, 1.2) >= `lidar_min_near_ground_points` and bin coverage >= `lidar_min_near_coverage`; otherwise the
near field is unobserved (event `lidar_near_unobserved`, `TickOutput.lidar.near_observed` False) and the runner
behaves exactly as camera-only (the pre-lidar behaviour); with `require_lidar` it is a hard stop
`lidar_near_unobserved`. RESIDUAL RISK: with `require_lidar` False and a lidar that does not observe the near field, a
short obstacle inside the camera blind zone is NOT detected (the lidar never vouches "clear", it simply adds nothing).
`require_lidar=True` is the setting for hardware with a downward-looking lidar.
Self-hits: camera and lidar returns inside the robot's own body (`TickInput.self_body`, sensors/own_body: its link capsules from the
measured joints, grown by speed x latency, plus a held object) are masked before the floor-relative costmap update, `lidar_clearance`
and the camera corridor, so the robot's own arms, legs and the mug in its hand never cause an `obstacle_stop`. Without joints (no
`self_body`) the joint-free exclusion cylinders `lidar_self_radius_m` (default 0.25 m, heights 0.05..1.5 m above the ground;
PLACEHOLDERS) and `camera_self_radius_m` apply instead. An obstacle that close would already be a collision.
The lidar does NOT replace negative-obstacle (drop/hole) detection, which stays with the camera.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections import deque
from typing import Callable

import numpy as np

from humanoid_arc_bme.onboard.nav.obstacle import SpeedSeparationGuard
from humanoid_arc_bme.onboard.nav.turn_sides import radial_sides
from humanoid_arc_bme.onboard.pipeline.perception.costmap import CostmapConfig, LocalCostmap
from humanoid_arc_bme.onboard.pipeline.perception.ground import analyze_corridor, fit_ground, gravity_align
from humanoid_arc_bme.onboard.pipeline.perception.lidar import LidarFrame, lidar_clearance, self_exclusion_keep
from humanoid_arc_bme.onboard.pipeline.perception.skill_exemption import exempt_mask, rear_stop_distance
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame, GraspCandidate
from humanoid_arc_bme.onboard.validation import is_num as _is_num
from humanoid_arc_bme.onboard.pipeline.perception.pose_gate import PoseGate
from humanoid_arc_bme.onboard.pipeline.perception.obstacle_memory import ObstacleMemory, ObstacleMemoryConfig
from humanoid_arc_bme.onboard.pipeline.perception.sensing import depth_to_points
from humanoid_arc_bme.onboard.pipeline.stubs import LatestObjectMemory, NullSemantics

from humanoid_arc_bme.onboard.pipeline.runner_config import (  # noqa: F401 - re-exported: this module is the public entry point
    OK, SLOW, STOP, STAGES, ZERO, RunnerConfig, SafetyStatus, TickInput, TickOutput, _validate_cfg)


class PipelineRunner:
    def __init__(self, cfg: RunnerConfig | None = None, pose_gate: PoseGate | None = None,
                 costmap: LocalCostmap | None = None, semantics=None, memory=None, proposer=None,
                 scheduler=None, clock: Callable[[], float] = time.perf_counter):
        self.cfg = cfg or RunnerConfig()
        _validate_cfg(self.cfg)
        self.gate = pose_gate or PoseGate(max_age_s=0.5, max_pos_sigma=0.3, max_yaw_sigma=0.3, max_jump_m=0.3,
                                          max_jump_yaw=0.3)
        self.costmap = costmap or LocalCostmap(CostmapConfig())
        self.semantics = semantics if semantics is not None else NullSemantics()
        self.memory = memory if memory is not None else LatestObjectMemory()
        self.proposer = proposer
        self.scheduler = scheduler
        self._clock = clock
        self._dist = math.inf
        self._mem = ObstacleMemory(ObstacleMemoryConfig(ttl_s=self.cfg.memory_ttl_s, corridor_half_width=self.cfg.corridor_half_width, lateral_margin=self.cfg.memory_lateral_margin))
        self.guard = self._make_guard()
        self.grasp_request: str | None = None
        self._sched_fault = False
        self._hold_left = 0
        self._hard_hold_left = 0     # ticks left of a sticky hold caused by a HARD fault (blocks the turn exception)
        self._pose_ok_now = False
        self._turn_pose = None       # (x, y, yaw) of the pose accepted this tick
        self._tick = 0
        self._approach = False
        self._plane_mem = None
        self._floor_seen = None
        self._events: deque[dict] = deque(maxlen=self.cfg.max_events)
        self._timing = {s: deque(maxlen=self.cfg.timing_window) for s in STAGES}
        self._counts = {OK: 0, SLOW: 0, STOP: 0}
        self._reason_counts: dict[str, int] = {}
        self._pending: deque[dict] = deque(maxlen=self.cfg.max_events)   # events raised outside tick (scheduler hook)
        self._last_stamp: float | None = None   # last ACCEPTED tick stamp
        self._stamp_fault = False               # latched by a bad finite stamp; cleared only by reset()
        self._ev: list[dict] = []               # events of the tick in progress
        self._lidar_res = None
        self._exempt = None
        self._exempt_pose = None
        self._exempt_removed, self._rear_ok, self._rear_d = 0, False, None

    def _make_guard(self):
        return SpeedSeparationGuard(lambda d: self._dist if d > 0 else None, a_stop=self.cfg.a_stop,
                                    d_margin=self.cfg.d_margin, require_sensor=True)

    # tick reasons that do NOT make the distance itself invalid (the distance was measured; these are about the command)
    _MEASURED_OK = frozenset({"speed_capped", "obstacle_stop", "turn_only", "hold", "rear_blocked", "reverse_unsensed", "bad_command",
                              "scheduler_failed"})

    def clearance_ahead(self, now: float, max_age_s: float = 0.5) -> float | None:
        """Distance (m) to the nearest obstacle ahead as of the last accepted tick, for a consumer outside the runner (the runtime's
        obstacle stage on manual driving). inf = nothing in range; 0.0 = a MEASURED obstacle at the body (costmap/inflation, camera).
        None = no valid reading (fail closed; `clearance_why(now)` says why): not ticked yet, faulted stamps, the last tick older than
        `max_age_s`, or the last tick's distance was a fail-closed value (no depth, stale depth, no ground, costmap unhealthy, no pose, ...).
        2026-11-28 (sim c2g f1/f2): those fail-closed ticks used to return 0.0 as if measured; the runtime stage's obstacle memory then
        latched 0.0 (it only re-arms with a nearer reading and expires only after walking), so forward motion stayed blocked with the
        stack 'ok' and no reason."""
        return None if self.clearance_why(now, max_age_s) else self._dist

    def local_cells(self, max_x: float = 1.6, max_y: float = 1.5, fresh: bool = True):
        """Occupied (un-inflated) cost-map cell centres ahead as (N, 2) body-frame xy for the local avoidance (0 < x <= max_x, |y| <= max_y),
        the same cells the guard's footprint corridor reads (stale near-field cells excluded as there). None = no healthy map (never
        updated or the newest update is older than the map's max age): the caller must not steer on it AND must not treat it as free.
        fresh=True (default, the steering view of LocalAvoid) applies avoid_fresh_s; fresh=False is the UNFILTERED view (every occupied cell of the
        map memory) that the obstacle stage's swept_run needs: a stale but real cell must still count for a stop distance."""
        cm = self.costmap
        stamp = self._last_stamp
        if stamp is None or cm._latest is None or not cm.healthy(stamp):
            return None
        key = (cm._latest, max_x, max_y, self.cfg.avoid_fresh_s if fresh else 0.0)
        cache = getattr(self, "_cells_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        occ = cm.occupied()
        if fresh and self.cfg.avoid_fresh_s > 0.0:
            occ = occ & ((cm._latest - cm._last_seen) <= self.cfg.avoid_fresh_s)       # only cells seen lately: the memory smears while the robot moves
        if self.cfg.near_fresh_radius_m > 0.0:
            occ = occ & ~cm.fresh_near_mask(self.cfg.near_fresh_radius_m)
        rows = np.nonzero((cm._cx > 0) & (cm._cx <= max_x))[0]
        cols = np.nonzero(np.abs(cm._cy) <= max_y)[0]
        ii, jj = np.nonzero(occ[np.ix_(rows, cols)])
        out = np.stack([cm._cx[rows[ii]], cm._cy[cols[jj]]], axis=1) if len(ii) else np.zeros((0, 2))
        self._cells_cache = (key, out)
        return out

    def set_carry(self, on: bool) -> None:
        """An object is held (True) / not (False): the footprint corridor grows by cfg.carry_extra_half_width_m (footprint mode)."""
        self._carry = bool(on)

    def footprint_half_width(self) -> float:
        return self.cfg.footprint_half_width_m + (self.cfg.carry_extra_half_width_m if getattr(self, "_carry", False) else 0.0)

    def nearest_y(self):
        """Body y (m) of the nearest occupied cell inside the footprint corridor (mean of the cells of that row), None if there is none /
        no healthy map. Lets the obstacle stage remember WHERE a latched reading was (steer_pass)."""
        cells = self.local_cells()
        if cells is None or len(cells) == 0:
            return None
        hw = self.footprint_half_width()
        cells = cells[np.abs(cells[:, 1]) <= hw]
        if len(cells) == 0:
            return None
        x0 = cells[:, 0].min()
        return float(cells[cells[:, 0] <= x0 + 0.03, 1].mean())

    def swept_run(self, now: float, theta: float, half_width: float, max_len: float):
        """Free run (m) along body direction theta in a corridor of +-half_width, from the live cost-map cells plus the lidar's nearest hit;
        None = unknown (no valid reading, an unhealthy map, or a live source that cannot be placed sideways): the obstacle stage then keeps
        its stop. Used ONLY to let the stage pass a stop distance that the commanded direction no longer points at."""
        if self.clearance_why(now):
            return None
        cells = self.local_cells(max(1.6, max_len + 0.2), 1.5, fresh=False)      # safety path: stale-but-real cells still count
        if cells is None:
            return None
        from humanoid_arc_bme.onboard.nav.local_avoid import free_run
        parts = getattr(self, "_parts", None) or {}
        if self.cfg.camera_obstacles:                        # a camera distance has no sideways position: cannot be placed
            cam = parts.get("camera_obstacle")
            if cam == "inf" or cam is None:
                pass
            else:
                return None
        lid = parts.get("lidar")
        if lid is not None and lid != "inf":
            hit = parts.get("lidar_hit")
            if hit is None:
                return None
            cells = np.vstack([cells, np.asarray(hit[:2], dtype=float).reshape(1, 2)])
        return free_run(cells, theta, half_width, max_len)

    def turn_sides(self, now: float):
        """(left, right) RADIAL distance from the body axis to the nearest obstacle ahead on each side (nav/turn_sides), for the obstacle
        stage's turn in place: a cell beside the robot reads centimetres "ahead" in the forward corridor but is outside the swept circle.
        From the RAW (un-inflated, un-filtered) cost-map cells and the remembered obstacle, so a stale but real cell still counts, like
        `_turn_wz`. None = unknown (no valid reading, an unhealthy map, a camera distance that has no sideways position): the stage then
        keeps the forward corridor rule."""
        if self.clearance_why(now) or self.cfg.camera_obstacles:
            return None
        cm, stamp = self.costmap, self._last_stamp
        if stamp is None or not cm.healthy(stamp):
            return None
        ii, jj = np.nonzero(cm.occupied(stamp))
        xy = np.stack([cm._cx[ii], cm._cy[jj]], axis=1) if len(ii) else np.zeros((0, 2))
        if len(self._mem):
            pose = self._turn_pose
            if pose is None:
                return None
            live = [self._mem._body(it, pose) for it in self._mem._items if stamp - it[2] <= self.cfg.memory_ttl_s]
            if live:
                xy = np.vstack([xy, np.asarray(live, dtype=float).reshape(-1, 2)])
        return radial_sides(xy, cm.cfg.resolution)

    def clearance_why(self, now: float, max_age_s: float = 0.5) -> str | None:
        """Why clearance_ahead(now) is None, or None when it is a valid reading."""
        last = self._last_stamp
        if last is None:
            return "runner has not ticked"
        if self._stamp_fault:
            return "runner bad_stamp latched"
        if not (0.0 <= now - last <= max_age_s):
            return f"runner reading stale ({now - last:.2f} s)"
        return getattr(self, "_clear_why", None)

    def reset(self) -> None:
        """Supported entry after a relocalisation, localizer/clock restart or a latched `bad_stamp`. Clears the
        obstacle memory, costmap, pose gate, guard distance, sticky hold, pending events and the stamp history, so
        the next tick starts from "nothing known" and the first accepted stamp is unconstrained. Deliberately
        fail-closed: nothing is restored automatically (gate.reset() alone leaves memory/costmap/stamps stale).
        The first ticks after reset stop until pose, depth and costmap are healthy again."""
        self._mem.reset()
        self.costmap = type(self.costmap)(self.costmap.cfg)
        self.gate.reset()
        self._dist = math.inf
        self.guard = self._make_guard()
        self._hold_left = 0
        self._hard_hold_left = 0
        self._pending.clear()
        self._lidar_res = None
        self._last_stamp = None
        self._stamp_fault = False
        self._clear_why = None
        self._g_state = {"bad": 0, "good": 0, "failed": False}
        self._g_last = None
        self._approach = False
        self._exempt = None
        self._plane_mem = None
        self._floor_seen = None

    # ------------------------------------------------------------------ scheduler hook
    def _switch(self, phase: str) -> bool:
        if self.scheduler is None:
            return True
        try:
            self.scheduler.switch(phase)
            self._sched_fault = False
            return True
        except Exception as exc:  # noqa: BLE001 - any scheduler failure is a stop
            self._sched_fault = True
            self._pending.append({"event": "scheduler_failed", "phase": phase, "error": type(exc).__name__})
            return False

    def set_skill_exemption(self, ex) -> None:
        """A running skill task's exemption (pipeline/perception/skill_exemption.py), or None. Set by the stack every tick from the
        executor; cleared by reset(). Without one the runner behaves exactly as before."""
        if (ex is None) != (getattr(self, "_exempt", None) is None) or (ex is not None and ex.task_id != self._exempt.task_id):
            self._pending.append({"event": "skill_exemption", "task_id": None if ex is None else ex.task_id,
                                  "zones": 0 if ex is None else len(ex.zones), "rear_allowed": bool(ex is not None and ex.rear_allowed)})
        self._exempt = ex

    def _exempt_keep(self, pts, pose_est):
        ex = getattr(self, "_exempt", None)
        if ex is None or pose_est is None or not getattr(pose_est, "healthy", False):
            return pts
        pose = (pose_est.pose.position[0], pose_est.pose.position[1], pose_est.pose.yaw())
        keep = exempt_mask(pts, pose, ex)
        self._exempt_removed += int((~keep).sum())
        return pts[keep]

    def set_approach(self, on: bool) -> None:
        """Approach mode (the executor sets it only while walking up to an object it is about to pick): the obstacle stop
        uses the raw nearest-obstacle distance with `approach_clearance_m` and the speed is capped at
        `approach_max_speed`. It is cleared by `reset()` and whenever the caller says so; nothing else changes."""
        self._approach = bool(on)

    def start_grasp(self, label: str) -> bool:
        """Begin a grasp request: switch the scheduler to 'grasp'. On failure the request is not set and the
        runner stops (reason scheduler_failed) until a later switch succeeds."""
        if not isinstance(label, str) or not label:
            raise ValueError("label: expected a non-empty string")
        if not self._switch("grasp"):
            return False
        self.grasp_request = label
        return True

    def end_grasp(self) -> bool:
        """Clear the request and switch back to 'walk'. By design the request is cleared even when the switch
        fails; the failure persists as `scheduler_failed` (stop) on every tick until a later switch succeeds
        (call end_grasp()/start_grasp() again). There is no automatic retry."""
        self.grasp_request = None
        return self._switch("walk")

    # ------------------------------------------------------------------ tick
    def tick(self, inp) -> TickOutput:
        t_start = self._clock()
        times: dict[str, float] = {}
        events: list[dict] = list(self._pending)
        self._pending.clear()
        reasons: list[str] = []
        clearance = None
        cands: list[GraspCandidate] = []
        slow = False
        cmd = ZERO
        cmd_in = None
        stamp = math.nan
        self._pose_ok_now = False
        self._turn_pose = None
        self._ev = events
        self._lidar_res = None
        prior_hard_hold = self._hard_hold_left > 0
        try:
            self._exempt_removed, self._rear_ok, self._rear_d = 0, False, None
            self._stop_detail = None
            stamp, cmd_in = self._validate(inp, reasons)
            self._tick_stamp = stamp
            pose_est = self._stage(times, "pose", self._pose_stage, inp, stamp, reasons) if stamp == stamp else None
            cap = math.inf
            if stamp == stamp:
                clearance, cap = self._stage(times, "depth", self._depth_stage, inp, stamp, reasons, times, pose_est)
                if cmd_in is not None and not reasons:
                    tight = self._limit(cmd_in, cap)
                    ex = getattr(self, "_exempt", None)
                    if cmd_in[0] < 0.0 and ex is not None and ex.rear_allowed and self._rear_ok:
                        sp = math.hypot(cmd_in[0], cmd_in[1])           # reverse under a skill permit: rear corridor clear (lidar costmap)
                        k = min(1.0, ex.rear_speed_max / sp) if sp > 0 else 1.0
                        tight = (cmd_in[0] * k, cmd_in[1] * k, cmd_in[2] * k)
                        slow = slow or k < 1.0
                    elif cmd_in[0] < 0.0:
                        reasons.append("rear_blocked" if (ex is not None and ex.rear_allowed) else "reverse_unsensed")
                    elif tight != tuple(cmd_in):
                        slow = True
                        reasons.append("speed_capped")
                    cmd = tight
            if self._sched_fault:
                reasons.append("scheduler_failed")
            if self.grasp_request is not None:
                cands = self._stage(times, "grasp", self._grasp_stage, inp, pose_est, events)
        except Exception as exc:  # noqa: BLE001 - last line of defence: fail closed
            reasons.append(f"exception:{type(exc).__name__}")
            cmd = ZERO
        hard = [r for r in reasons if r != "speed_capped"]
        hard_fault = [r for r in hard if r != "obstacle_stop"]
        if hard:
            cmd = ZERO
        turn = None
        if hard and not hard_fault and not prior_hard_hold and cmd_in is not None:
            turn = self._turn_wz(cmd_in[2], stamp)
        if hard_fault:
            self._hard_hold_left = self.cfg.hold_ticks
        elif self._hard_hold_left > 0:
            self._hard_hold_left -= 1
        # stop wins; sticky after a stop (the current command is also zeroed during the hold)
        if hard:
            level = STOP
            self._hold_left = self.cfg.hold_ticks
            if turn is not None:
                cmd = (0.0, 0.0, turn)
                reasons.append("turn_only")
        elif self._hold_left > 0:
            level = STOP
            reasons.append("hold")
            self._hold_left -= 1
            cmd = ZERO
        else:
            level = SLOW if slow else OK
        cmd = tuple(float(c) for c in cmd)
        times["total"] = (self._clock() - t_start) * 1e3
        for k, v in times.items():
            self._timing[k].append(v)
        self._counts[level] += 1
        for r in reasons:
            self._reason_counts[r] = self._reason_counts.get(r, 0) + 1
        rec = {"tick": self._tick, "stamp": float(stamp) if stamp == stamp else None, "status": level,
               "reasons": list(reasons), "timing_ms": {k: round(float(v), 3) for k, v in times.items()}}
        events.append(rec)
        for e in events:
            self._events.append(e)
        self._tick += 1
        if stamp == stamp:                                     # this tick's distance: measured, or a fail-closed value (see clearance_ahead)
            faults = [r for r in reasons if r not in self._MEASURED_OK]
            self._clear_why = ("fail-closed: " + ", ".join(dict.fromkeys(faults))) if faults else None
        sd = getattr(self, "_stop_detail", None) if "obstacle_stop" in reasons else None
        if sd is not None:
            sd = {**sd, "turn_allowed": "turn_only" in reasons}
        return TickOutput(cmd, SafetyStatus(level, tuple(reasons)), clearance, cands, events, self._lidar_res, sd)

    def _turn_wz(self, wz: float, stamp: float) -> float | None:
        """wz for the turn-in-place exception, or None when it is not allowed. Called only when `obstacle_stop` is
        the sole stop reason. Re-checks health itself (defence in depth) and never raises."""
        try:
            if not (self._pose_ok_now and not self._sched_fault and not self._stamp_fault and math.isfinite(wz)):
                return None
            if not self.costmap.healthy(stamp):
                return None
            c = self.cfg
            cm = self.costmap
            half_diag = 0.5 * math.sqrt(2.0) * cm.cfg.resolution   # centre distance - half diagonal <= nearest corner
            near = (np.hypot(cm._cx[:, None], cm._cy[None, :]) - half_diag) <= c.turn_clearance_m
            if bool((cm.occupied(stamp) & near).any()):     # RAW occupancy, not the inflated grid
                return None
            if len(self._mem):                               # RAW remembered obstacles, any bearing, TTL respected
                pose = self._turn_pose
                if pose is None:
                    return None
                for it in self._mem._items:
                    if stamp - it[2] > c.memory_ttl_s:
                        continue
                    xb, yb = self._mem._body(it, pose)
                    if math.hypot(xb, yb) <= c.turn_clearance_m:
                        return None
            lim = c.turn_wz
            return float(max(-lim, min(lim, wz)))
        except Exception:  # noqa: BLE001 - fail closed
            return None

    def set_speed_permit(self, permit) -> None:
        """A running skill task's permit (api/skill_permit.py) or None. While it is set and unexpired (checked against each tick's
        stamp), the absolute envelope is the permit's (vx_max forward, -vx_min reverse, vy_max, wz_max), never above the hard ceilings
        and never below this config's own limits; without it the config's max_vx/max_vy/max_wz apply exactly as before."""
        self._speed_permit = permit

    def _envelope(self, stamp):
        c = self.cfg
        p = getattr(self, "_speed_permit", None)
        if p is None or (stamp == stamp and p.expired(stamp)) or p.problems():
            return c.max_vx, c.max_vx, c.max_vy, c.max_wz
        from humanoid_arc_bme.onboard.api.skill_permit import HARD_BASE_MAX, HARD_REAR_SPEED
        fwd = max(c.max_vx, min(p.vx_max, HARD_BASE_MAX[0]))
        rev = max(c.max_vx, min(-p.vx_min, HARD_REAR_SPEED)) if p.vx_min < 0 else c.max_vx
        return fwd, rev, max(c.max_vy, min(p.vy_max, HARD_BASE_MAX[1])), max(c.max_wz, min(p.wz_max, HARD_BASE_MAX[2]))

    def _limit(self, cmd, cap):
        """Clamp to the absolute envelope (the config's, or an active skill permit's), then apply the obstacle cap to the planar speed
        hypot(vx, vy) by scaling vx, vy and wz together. Never increases a component; invalid cap -> zeros; cap 0 -> zeros (incl. wz)."""
        fwd, rev, mvy, mwz = self._envelope(getattr(self, "_tick_stamp", math.nan))
        vx = max(-rev, min(fwd, cmd[0]))
        vy = max(-mvy, min(mvy, cmd[1]))
        wz = max(-mwz, min(mwz, cmd[2]))
        sp = math.hypot(vx, vy)
        if cap == cap and cap <= 0.0 and sp < 1e-9 and wz != 0.0:
            # R27: a PURE turn does not move toward the obstacle the cap is about; scaling it by a zero cap zeroed every in-place turn of a
            # Route next to a wall (the robot sat in 'turn' with [0, 0, 0]). It gets the turn-in-place rule instead: allowed only with no raw
            # costmap cell / remembered obstacle within turn_clearance_m, at most turn_wz.
            t = self._turn_wz(wz, getattr(self, "_tick_stamp", math.nan))
            return ZERO if t is None else (0.0, 0.0, t)
        if not (cap == cap) or cap <= 0.0:   # NaN, zero or negative cap
            return ZERO
        if sp > cap:
            k = cap / sp
            vx, vy, wz = vx * k, vy * k, wz * k
        return (vx, vy, wz)

    def _stage(self, times, name, fn, *args):
        t0 = self._clock()
        try:
            return fn(*args)
        finally:
            times[name] = (self._clock() - t0) * 1e3

    # ------------------------------------------------------------------ stages
    def _validate(self, inp, reasons):
        if not isinstance(inp, TickInput):
            reasons.append("bad_input")
            return math.nan, None
        if not _is_num(inp.stamp):
            reasons.append("bad_stamp")
            return math.nan, None
        st = float(inp.stamp)
        last = self._last_stamp
        if self._stamp_fault or (last is not None and (st <= last or st - last > self.cfg.max_stamp_jump_s)):
            self._stamp_fault = True      # latched: only reset() clears it; the bad stamp is NOT recorded
            reasons.append("bad_stamp")
            return math.nan, None
        self._last_stamp = st
        c = inp.command
        try:
            ok = len(c) == 3 and all(_is_num(v) for v in c)
        except TypeError:
            ok = False
        if not ok:
            reasons.append("bad_command")
            return float(inp.stamp), None
        return float(inp.stamp), tuple(float(v) for v in c)

    def _pose_stage(self, inp, stamp, reasons):
        dec = self.gate.check(inp.pose, stamp)
        if dec.accepted:
            self._pose_ok_now = True
            px, py, _ = dec.estimate.pose.position
            self._turn_pose = (px, py, dec.estimate.pose.yaw())
            return dec.estimate
        fresh = self.gate.fresh_pose(stamp)
        if dec.reason in ("none", "stale") and fresh is not None:
            return fresh                    # dropout inside the max age: hold the last accepted pose
        reasons.append(f"pose_{dec.reason}")
        return None

    def _depth_stage(self, inp, stamp, reasons, times, pose_est):
        """Returns (ClearanceResult | None, speed cap). Appends a reason on every failure (cap 0)."""
        cam = self.cfg.guard_camera
        fd = inp.forward_depth if cam == "forward" else inp.down_depth
        if fd is None:
            reasons.append(f"no_{cam}_depth")
            return None, 0.0
        if not isinstance(fd, DepthFrame):
            reasons.append("bad_depth")
            return None, 0.0
        if not (_is_num(inp.roll) and _is_num(inp.pitch)):
            reasons.append("bad_attitude")
            return None, 0.0
        c = self.cfg
        if abs(stamp - fd.stamp) > c.max_depth_age_s:
            reasons.append("depth_stale")
            return None, 0.0
        d = fd.depth
        valid_fraction = float(np.count_nonzero(~np.isnan(d) & (d > 0))) / d.size
        pts = depth_to_points(fd, max_range=c.points_max_range, stride=c.points_stride)
        aligned = gravity_align(pts, inp.roll, inp.pitch)
        self._exempt_pose = pose_est
        aligned = self._exempt_keep(aligned, pose_est)      # skill permit only: the door leaf and its jamb posts (never anything else),
                                                            # removed before the floor fit (a door filling the view must not fail it)
        plane = fit_ground(aligned, min_inlier_frac=c.approach_ground_frac) if self._approach else fit_ground(aligned)
        plane = self._plane_with_memory(plane, stamp, pose_est)
        body = self._level_body(inp)                        # the robot's own links and the held object, levelled like the points
        if body is not None:
            aligned = aligned[~body.mask(aligned)]
        elif c.camera_self_radius_m > 0.0:                  # no joints: the joint-free cylinder round the body axis (feet, legs, hands)
            aligned = aligned[self_exclusion_keep(aligned, plane, c.camera_self_radius_m)]
        cl = analyze_corridor(aligned, plane, corridor_half_width=c.corridor_half_width, max_range=c.max_range,
                              valid_fraction=valid_fraction, min_valid_fraction=c.min_valid_fraction)
        lres, laligned = self._lidar_stage(inp, stamp, reasons, plane)
        self._lidar_res = lres
        lidar_d = math.inf if lres is None else lres.distance
        # costmap: same points (gravity-aligned so z is height above the floor), plus the lidar's, stop if unhealthy
        t0 = self._clock()
        try:
            use_cam = c.camera_obstacles or self._approach
            cam_pts = aligned if use_cam else aligned[:0]                   # camera_obstacles False: the cost map holds lidar points only
            cloud = cam_pts if laligned is None else np.vstack([cam_pts, laligned])
            src = np.zeros(len(cloud), dtype=np.int8)                       # 0 camera, 1 lidar (for the stop detail)
            if laligned is not None:
                src[len(cam_pts):] = 1
            if c.costmap_floor_relative and plane is not None and len(cloud):
                # an obstacle must stand above the floor by BOTH references: the frame's fitted floor and the IMU/pelvis-referenced one
                # (a misfit of either alone - floor mostly out of view, a tilted camera - no longer lifts floor points into the band)
                cloud = np.column_stack([cloud[:, 0], cloud[:, 1], np.minimum(plane.height(cloud), cloud[:, 2])])
            if c.costmap_min_obstacle_z_m > 0.0 and len(cloud):
                keep = cloud[:, 2] >= c.costmap_min_obstacle_z_m                # R22 (a): floor-level points are not obstacles anywhere
                cloud, src = cloud[keep], src[keep]
            if c.near_body_min_z_m > 0.0 and len(cloud):
                near_low = (np.hypot(cloud[:, 0], cloud[:, 1]) <= c.near_body_radius_m) & (cloud[:, 2] < c.near_body_min_z_m)
                cloud, src = cloud[~near_low], src[~near_low]
            self.costmap.update(cloud, stamp)
            self._cm_cloud, self._cm_src = cloud, src
        except Exception:  # noqa: BLE001
            reasons.append("costmap_update_failed")
        healthy = self.costmap.healthy(stamp)
        if not healthy:
            near = 0.0
        elif c.costmap_corridor == "footprint":
            ign = self.costmap.fresh_near_mask(c.near_fresh_radius_m) if c.near_fresh_radius_m > 0.0 else None
            raw = self.costmap.nearest_raw(self.footprint_half_width(), c.max_range, ignore=ign)
            # REFERENCE POINTS (2026-11-28 nav review fix 1): camera distance_positive, lidar distance and this cost-map term are all
            # distances AHEAD from the body AXIS (body-frame x of the obstacle's nearest point / cell). The stage's d_stop and hard floor are
            # applied to that same axis distance for every source. The cost map only knows the 5 cm cell, so the cell's NEAR EDGE
            # (centre - resolution/2) is the lower bound of the real distance (never reads farther than the obstacle is). Before this fix
            # the term was also reduced by the inflation radius (0.30 m, "distance to the inflated edge"): a wall at 0.73 m read 0.43 and
            # stopped the robot there while a camera/lidar wall stopped it at 0.43 m. footprint_subtract_inflation=True restores that.
            if raw is None:
                near = None
            else:
                near = raw - 0.5 * self.costmap.cfg.resolution
                if c.footprint_subtract_inflation:
                    near -= self.costmap.cfg.inflation_radius
                near = max(0.0, near)
        else:
            near = self.costmap.nearest_obstacle(c.corridor_half_width, c.max_range)
        if self._approach and healthy:
            near = None             # approach mode: the inflated costmap distance is replaced by the raw distance below
        ex = getattr(self, "_exempt", None)
        if ex is not None and ex.rear_allowed and lres is not None and healthy:
            self._rear_d = self.costmap.sector_min_distance(-1, ex.rear_half_width_m, ex.rear_range_m, 0.15)
            self._rear_ok = self._rear_d > rear_stop_distance(ex, c.a_stop)
        if ex is not None:
            self._ev.append({"event": "skill_exempt", "task_id": ex.task_id, "removed_points": self._exempt_removed,
                             "rear_d": None if self._rear_d is None else (None if math.isinf(self._rear_d) else round(self._rear_d, 3)),
                             "rear_ok": self._rear_ok})
        cell_diag = None
        if healthy and near is not None and near < c.max_range:
            cell_diag = self._nearest_cell_diag(getattr(self, "_cm_cloud", aligned), near)   # the heights the costmap used
            self._ev.append(cell_diag)
        times["costmap"] = (self._clock() - t0) * 1e3
        if not healthy and "costmap_update_failed" not in reasons:
            reasons.append("costmap_unhealthy")
        ground_ok, grace_d = self._ground_gate(cl.ground_ok, stamp)
        if not ground_ok:
            # 2026-11-28 (sim p6): the camera floor-fit gate flapped and every flap stopped the walk (cmd 0 -> IDLE -> restart at the 0.3 m/s
            # floor = a walk-start transient, the tilt trips and the stop-and-go). With camera_obstacles False the camera no longer measures
            # drops or obstacles, so a missed floor fit must not stop the robot: it only means the plane memory (_plane_with_memory) is used.
            # The tick still reports it (ground_diag / events); approach mode and camera_obstacles True keep the old fail-closed stop.
            self._ground_soft = not (c.camera_obstacles or self._approach)
            if not self._ground_soft:
                reasons.append("ground_not_ok")
        else:
            self._ground_soft = False
        # distance: min of positive/negative clearance and the costmap's nearest cell; NaN -> 0
        # NaN is checked explicitly: min() with a NaN is order dependent and could drop it.
        dneg = self._blind_floor_ok(cl, stamp, pose_est)
        geo_parts = (cl.distance_positive, dneg)
        geo = 0.0 if any(v != v for v in geo_parts) else min(geo_parts)
        if grace_d is not None:
            geo = grace_d          # a single missed floor fit inside the hysteresis: the last good distance, shrunk by max_vx * elapsed
        if not (c.camera_obstacles or self._approach):
            geo = math.inf          # lidar + cost map only (see RunnerConfig.camera_obstacles); the floor gate above still applies
        dist = min(geo, math.inf if near is None else near)
        dist = 0.0 if lidar_d != lidar_d else min(dist, lidar_d)   # fused: lidar only tightens (min), NaN -> 0
        dist = 0.0 if dist != dist else float(dist)
        self._dist = self._remember(dist, geo, cl, stamp, pose_est, lres) if (cl.ground_ok and pose_est is not None) else dist
        if cl.ground_ok and ground_ok:
            self._g_last = (self._dist, stamp)
        def _r(v):
            return None if v is None or v != v else ("inf" if math.isinf(v) else round(float(v), 3))
        self._parts = {"camera_obstacle": _r(cl.distance_positive), "camera_drop": _r(dneg), "costmap": _r(near), "lidar": _r(lidar_d),
                       "result": _r(self._dist), "lidar_hit": None if lres is None or lres.nearest_xy is None
                       else [round(float(v), 3) for v in lres.nearest_xy], "grace": grace_d is not None}
        if self._approach:
            # stop at raw clearance `approach_clearance_m` instead of robot radius + d_margin: the guard's own formula then
            # gives cap 0 exactly there. Drops (distance_negative), the lidar and a failed costmap still stop the robot.
            self._dist = max(0.0, self._dist - (c.approach_clearance_m - c.d_margin))
        t0 = self._clock()
        cap = self.guard.speed_cap(stamp, 1)
        times["guard"] = (self._clock() - t0) * 1e3
        if (ground_ok or getattr(self, "_ground_soft", False)) and cap <= 0.0:
            reasons.append("obstacle_stop")
            # what stopped it (R27/c2g_sonic_m3: the stops could not be judged from the logs): the limiting source and its data
            # A camera term that is not part of this stop is not a candidate for "limiting": with camera_obstacles False the stop distance is
            # lidar + cost map only (geo = inf above), and a failed floor fit returns the fail-closed placeholder 0.0 (analyze_corridor
            # _closed), which is no measured drop. Both used to be reported as the limiting "camera_drop 0.0" (sim e2e m4/m6/m8: the stops
            # were the cost-map cell at 0.25 m). Such values show as None; `camera_used` and `ground_ok` say why.
            cam_used = bool(c.camera_obstacles or self._approach)
            cam_ok = cam_used and bool(cl.ground_ok)
            parts = {"camera_obstacle": cl.distance_positive if cam_ok else None, "camera_drop": dneg if cam_ok else None,
                     "costmap": near, "lidar": lidar_d, "memory": self._dist}
            num = {k: (None if v is None or v != v else (None if math.isinf(v) else round(float(v), 3))) for k, v in parts.items()}
            best = min(((v, k) for k, v in num.items() if v is not None and k != "memory"), default=(math.inf, "none"))
            lim = "memory" if num["memory"] is not None and num["memory"] < best[0] - 1e-6 else best[1]
            lidar_hit = None if lres is None or lres.nearest_xy is None else [round(float(v), 3) for v in lres.nearest_xy]
            self._stop_detail = {"event": "stop_detail", "stamp": round(float(stamp), 3), "limiting": lim, "distances": num,
                                 "cell": cell_diag, "lidar_hit": lidar_hit, "camera_used": cam_used, "ground_ok": bool(cl.ground_ok),
                                 "nearest_cell": self._nearest_cell_contract(lim, cell_diag, lidar_hit, num, pose_est)}
            self._ev.append(self._stop_detail)
        else:
            self._stop_detail = None
        if self._approach:
            cap = min(cap, c.approach_max_speed)
        return cl, (0.0 if reasons else cap)

    @staticmethod
    def _nearest_cell_contract(source, cell_diag, lidar_hit, num, pose_est) -> dict:
        """The stop's offending cell in the shape the navmap goal service reads (interface agreed 2026-11-26):
        {xy: [x, y], z: [zmin, zmax] | None, n_points: int, frame: "odom" | "body", source: the limiting source}. xy is the costmap cell
        (or the lidar hit for a lidar stop; for a camera-only stop without a cell, the point straight ahead at the camera distance),
        converted to the localizer's odom frame with this tick's pose; frame "body" when no pose was accepted."""
        z, n = None, 0
        if source == "lidar" and lidar_hit is not None:
            xy = list(lidar_hit)
        elif cell_diag is not None and cell_diag.get("cell") is not None:
            xy = list(cell_diag["cell"])
            if cell_diag.get("z_min") is not None:
                z = [cell_diag["z_min"], cell_diag["z_max"]]
            n = int(cell_diag.get("points") or 0)
        else:
            d = num.get(source)
            xy = [float(d) if d is not None else 0.0, 0.0]
        frame = "body"
        if pose_est is not None:
            try:
                R = pose_est.pose.rotation_matrix()
                yaw = math.atan2(R[1, 0], R[0, 0])
                px, py = pose_est.pose.position[0], pose_est.pose.position[1]
                c_, s_ = math.cos(yaw), math.sin(yaw)
                xy = [round(px + c_ * xy[0] - s_ * xy[1], 3), round(py + s_ * xy[0] + c_ * xy[1], 3)]
                frame = "odom"
            except Exception:  # noqa: BLE001 - diagnostic only: keep the body frame
                frame = "body"
        return {"xy": [round(float(v), 3) for v in xy], "z": z, "n_points": n, "frame": frame, "source": source}

    def _nearest_cell_diag(self, pts, near) -> dict:
        """What the guard is stopping for: the nearest occupied cell ahead in the corridor and the points in it (body frame, z = height
        above the fitted floor). For diagnosing 'phantom' obstacles (self-view, floor returns, a low object) from the run log alone."""
        c = self.cfg
        cm = self.costmap
        hw = self.footprint_half_width() if c.costmap_corridor == "footprint" else c.corridor_half_width + cm.cfg.inflation_radius
        occ = cm.occupied()
        if c.near_fresh_radius_m > 0.0:
            occ = occ & ~cm.fresh_near_mask(c.near_fresh_radius_m)
        rows = np.nonzero((cm._cx > 0) & (cm._cx <= c.max_range))[0]
        cols = np.nonzero(np.abs(cm._cy) <= hw)[0]
        sub = occ[np.ix_(rows, cols)]
        if not sub.any():
            return {"event": "nearest_cell", "guard_distance": round(float(near), 3), "cell": None}
        i, j = np.argwhere(sub)[np.argmin(np.argwhere(sub)[:, 0])]
        x, y, r = float(cm._cx[rows[i]]), float(cm._cy[cols[j]]), cm.cfg.resolution / 2
        m = (np.abs(pts[:, 0] - x) <= r) & (np.abs(pts[:, 1] - y) <= r) if len(pts) else np.zeros(0, bool)
        inside = pts[m] if len(pts) else np.zeros((0, 3))
        zs = inside[:, 2] if len(inside) else np.zeros(0)
        src = getattr(self, "_cm_src", None)
        n_lidar = int(src[m].sum()) if src is not None and len(src) == len(pts) else None
        return {"event": "nearest_cell", "guard_distance": round(float(near), 3), "cell": [round(x, 3), round(y, 3)],
                "points": int(len(inside)), "z_min": round(float(zs.min()), 3) if len(zs) else None,
                "z_max": round(float(zs.max()), 3) if len(zs) else None,
                "n_camera": None if n_lidar is None else int(len(inside)) - n_lidar, "n_lidar": n_lidar,
                "range_m": round(float(math.hypot(x, y)), 3)}

    def _blind_floor_ok(self, cl, stamp, pose_est) -> float:
        """`distance_negative`, except in approach mode when the floor up to the nearest obstacle was SEEN earlier in this
        approach: the robot only creeps forward, so a floor strip that is now inside the camera's near-field blind zone
        was visible from farther back. Without such a sighting (or without a pose) the conservative value stands."""
        c = self.cfg
        dneg, dpos = cl.distance_negative, cl.distance_positive
        xy = None if pose_est is None else pose_est.pose.position[:2]
        if not self._approach:
            self._floor_seen = None
            return dneg
        if math.isfinite(dpos) and dneg > dpos and xy is not None:
            self._floor_seen = (stamp, xy)                     # floor verified all the way to the obstacle
            return dneg
        seen = self._floor_seen
        if (dneg == 0.0 and cl.ground_ok and seen is not None and xy is not None and math.isfinite(dpos)
                and 0.0 <= stamp - seen[0] <= c.approach_plane_age_s and math.dist(xy, seen[1]) <= c.approach_plane_travel_m):
            return math.inf
        return dneg

    def _ground_gate(self, fit_ok: bool, stamp: float):
        """(ground ok for this tick, grace distance or None). Hysteresis on the floor-fit gate (sim c2g 2026-11-28: ground_not_ok flapped
        every ~0.5 s on a marginal fit): fail closed after `ground_fail_ticks` consecutive bad fits (1 = at once, the old behaviour) and
        recover only after `ground_recover_ticks` consecutive good ones. A bad tick inside the grace uses the last good distance reduced by
        max_vx * elapsed (never larger than it was). The fit thresholds themselves are unchanged."""
        c = self.cfg
        nf, nr = int(getattr(c, "ground_fail_ticks", 1)), int(getattr(c, "ground_recover_ticks", 1))
        st = self.__dict__.setdefault("_g_state", {"bad": 0, "good": 0, "failed": False})
        if fit_ok:
            st["bad"] = 0
            if st["failed"]:
                st["good"] += 1
                if st["good"] >= nr:
                    st["failed"], st["good"] = False, 0
            return not st["failed"], None
        st["bad"] += 1
        st["good"] = 0
        last = getattr(self, "_g_last", None)
        if st["failed"] or st["bad"] >= nf or last is None or not (0.0 <= stamp - last[1] <= 0.5):
            st["failed"] = True
            return False, None
        return True, max(0.0, float(last[0]) - max(c.max_vx, 0.5) * (stamp - last[1]))   # 0.5 = the hard base speed cap

    def _plane_with_memory(self, plane, stamp, pose_est):
        """Remember every good floor fit with the pose it was made at. In approach mode only, a failed fit falls back to
        that plane while it is younger than `approach_plane_age_s` and the robot is within `approach_plane_travel_m` of it:
        next to a table the floor is too small a share of the view to fit, but it has not changed. Never used outside
        approach mode, never without a pose, and cleared by reset()."""
        c = self.cfg
        xy = None if pose_est is None else pose_est.pose.position[:2]
        if plane is not None:
            self._plane_mem = (plane, stamp, xy)
            return plane
        mem = self._plane_mem
        if not (self._approach and mem is not None and xy is not None and mem[2] is not None):
            return None
        if 0.0 <= stamp - mem[1] <= c.approach_plane_age_s and math.dist(xy, mem[2]) <= c.approach_plane_travel_m:
            return mem[0]
        return None

    @staticmethod
    def _level_body(inp):
        """TickInput.self_body in the gravity-levelled frame of the points (None without one)."""
        body = getattr(inp, "self_body", None)
        return None if body is None else body.apply(lambda p: gravity_align(p, inp.roll, inp.pitch))

    def _lidar_stage(self, inp, stamp, reasons, plane):
        """Returns (LidarClearance | None, gravity-aligned lidar points | None). None = no usable lidar: an event, and
        with `require_lidar` the hard stop `lidar_stale`. With `require_lidar` an unobserved near field (too few
        floor returns) is also a hard stop `lidar_near_unobserved`; without it the camera-only behaviour (known
        blind zone) applies unchanged and the event `lidar_near_unobserved` is logged. Never raises."""
        c = self.cfg
        lf = inp.lidar
        if lf is None:
            if c.require_lidar:
                reasons.append("lidar_stale")
            return None, None
        why = None
        res = aligned = None
        if not isinstance(lf, LidarFrame):
            why = "invalid"
        elif abs(stamp - lf.stamp) > c.max_lidar_age_s:
            why = "stale"
        else:
            try:
                aligned = gravity_align(lf.points, inp.roll, inp.pitch)
                body = self._level_body(inp)
                aligned = aligned[~body.mask(aligned)] if body is not None else aligned[self_exclusion_keep(aligned, plane, c.lidar_self_radius_m)]
                aligned = self._exempt_keep(aligned, getattr(self, "_exempt_pose", None))
                res = lidar_clearance(aligned, plane, c.corridor_half_width, c.max_range, h_min=c.lidar_h_min,
                                      near_x=tuple(float(v) for v in c.lidar_near_x), min_near_points=c.lidar_min_near_ground_points,
                                      min_near_coverage=c.lidar_min_near_coverage)
                if not res.ok:
                    why = "invalid"
            except Exception:  # noqa: BLE001 - fail closed: treated as unavailable
                why = "invalid"
        if why is not None:
            self._ev.append({"event": "lidar_unavailable", "why": why})
            if c.require_lidar:
                reasons.append("lidar_stale")
            return None, None
        if not res.near_observed:
            self._ev.append({"event": "lidar_near_unobserved", "ground_points_near": res.ground_points_near,
                             "near_coverage": round(res.near_coverage, 3)})
            if c.require_lidar:
                reasons.append("lidar_near_unobserved")
        return res, aligned

    def _remember(self, meas: float, geo: float, cl, stamp: float, pose_est, lres=None) -> float:
        """Obstacle memory (fed by the camera's nearest obstacle, or the lidar's if nearer). The camera has a near-field blind zone (docs: ground.ClearanceResult.blind_until): a low
        obstacle that was seen and then leaves the view would otherwise read as "clear" and the robot would walk
        into it. The nearest obstacle seen is kept as a map-frame point and re-projected with the (gated) pose; it is
        dropped when its place is visible again and empty, when it is behind the robot or off the corridor, or after
        `memory_ttl_s`. Returns the distance to use (min of measured and remembered)."""
        c = self.cfg
        px, py, _ = pose_est.pose.position
        pose = (px, py, pose_est.pose.yaw())
        near = (geo, 0.0) if (geo < c.max_range) else None   # only depth geometry is remembered, not costmap cells
        if lres is not None and lres.nearest_xy is not None and lres.distance < min(geo, c.max_range):
            near = lres.nearest_xy                           # the lidar saw something nearer than the camera: raw body xy
        self._mem.observe(stamp, pose, near, geo, blind_until=cl.blind_until)
        remembered = self._mem.blocked_distance(stamp, pose)
        if self._approach and math.isfinite(cl.distance_positive):
            return meas      # approach mode: the camera MEASURES the obstacle (a table edge): the coarse one-point memory defers
        return min(meas, remembered)

    def _grasp_stage(self, inp, pose_est, events):
        """Isolated: never raises, never touches the safety result."""
        try:
            return self._grasp(inp, pose_est, events)
        except Exception as exc:  # noqa: BLE001
            events.append({"event": "grasp_error", "error": type(exc).__name__, "msg": str(exc)[:120]})
            return []

    def _grasp(self, inp, pose_est, events):
        dd = inp.down_depth
        if not isinstance(dd, DepthFrame):
            events.append({"event": "grasp_skipped", "reason": "no_down_depth"})
            return []
        if pose_est is None:
            events.append({"event": "grasp_skipped", "reason": "no_pose"})
            return []
        if abs(inp.stamp - dd.stamp) > self.cfg.max_depth_age_s:
            events.append({"event": "grasp_skipped", "reason": "down_depth_stale"})
            return []
        dets = self.semantics.detect(inp.rgb, dd)
        self.memory.update(dets, dd, pose_est)
        match = [d for d in dets if d.label == self.grasp_request and d.mask is not None]
        if not match:
            events.append({"event": "grasp_skipped", "reason": "target_not_detected"})
            return []
        mask = max(match, key=lambda d: d.confidence).mask
        if mask.shape != dd.depth.shape:
            events.append({"event": "grasp_skipped", "reason": "mask_shape"})
            return []
        r = self.cfg.grasp_max_range
        tgt = depth_to_points(dataclasses.replace(dd, depth=np.where(mask, dd.depth, np.nan).astype(dd.depth.dtype)),
                              max_range=r, min_range=0.05)
        rest = depth_to_points(dataclasses.replace(dd, depth=np.where(mask, np.nan, dd.depth).astype(dd.depth.dtype)),
                               max_range=r, min_range=0.05, stride=2)
        if self.proposer is None:
            events.append({"event": "grasp_skipped", "reason": "no_proposer"})
            return []
        out = list(self.proposer.propose(tgt, rest))
        events.append({"event": "grasp", "n_target_points": int(len(tgt)), "n_candidates": len(out)})
        return out

    # ------------------------------------------------------------------ report
    def report(self) -> dict:
        """JSON-serialisable summary: counts, reason counts, per-stage p50/p95/max (ms), bounded recent events."""
        timing = {}
        for k, v in self._timing.items():
            if v:
                a = np.asarray(v, dtype=np.float64)
                timing[k] = {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
                             "max": float(a.max()), "n": int(a.size)}
        return {"ticks": self._tick, "status_counts": dict(self._counts), "reason_counts": dict(self._reason_counts),
                "timing_ms": timing, "events": list(self._events), "grasp_request": self.grasp_request}


class RunnerClearance:
    """The runtime ObstacleStage's distance source from a pipeline runner (sim / camera robot): forward only, None = no valid reading,
    with `why()` for the stage's status warning. `runner` may be a callable returning the runner (late binding)."""

    def __init__(self, runner, clock, max_age_s: float = 0.5):
        self._runner, self.clock, self.max_age_s = runner, clock, max_age_s

    def _r(self):
        return self._runner() if callable(self._runner) and not hasattr(self._runner, "clearance_ahead") else self._runner

    def __call__(self, direction: int):
        return self._r().clearance_ahead(self.clock(), self.max_age_s) if direction > 0 else None

    def why(self, direction: int = 1) -> str | None:
        return self._r().clearance_why(self.clock(), self.max_age_s) if direction > 0 else "no rear sensor"

    def nearest_y(self):
        return self._r().nearest_y()

    def swept_run(self, theta: float, half_width: float, max_len: float):
        """Free run along body direction theta (see PipelineRunner.swept_run); None = unknown."""
        return self._r().swept_run(self.clock(), theta, half_width, max_len)

    def turn_sides(self):
        """(left, right) radial distance of the nearest obstacle ahead (PipelineRunner.turn_sides), or None when unknown."""
        return self._r().turn_sides(self.clock())

    def status(self) -> dict:
        """The last tick's per-source distances (which source limits; a self-hit shows as a constant near lidar / camera value)."""
        r = self._r()
        return {"process": "runner", "why": r.clearance_why(self.clock(), self.max_age_s), "parts": getattr(r, "_parts", None)}
