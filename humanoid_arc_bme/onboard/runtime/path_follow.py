"""Path-following inputs for the operator runtime.

- Curvature: (v, kappa) -> (vx, 0, v * kappa), clipped by `OperatorLimits.clip_curvature` (keeps the path, lowers speed).
- Waypoints: the navigation module named in config/robot_runtime.yaml (`nav_module`, default
  humanoid_arc_bme.onboard.nav.runtime_hook, written by the navstack agent, docs/plan/navstack.md). Its `NavSession`
  (load / start / tick / stop / status) is wrapped by `NavSessionAdapter` into the runtime's follower protocol:
  `set_waypoints(list of (x, y))`, `command(state) -> (vx, vy, wz)`, `stop()`, `status() -> dict`.
  Waypoints are relative to the robot's pose when the path starts (x forward, y left, metres). The path starts on the
  first ARMED tick in waypoint mode; a disarm stops it (re-send the waypoints to go again). Odometry is dead reckoning
  on the commanded velocity + IMU yaw (stage 1 of the navstack plan): the G1 reports no position, so the real path
  drifts; UNMEASURED until the robot (the navstack plan's stage 2 adds external pose).
  A module may instead provide `make_follower(config) -> follower` with the protocol above.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import math
import os
import threading
import time
from pathlib import Path

FIX_STALE_S = 0.5            # click-to-go walks only on a pose at most this old
FIX_JUMP_M, FIX_JUMP_RAD = 0.3, 0.4
# click-to-go speeds. The robot does NOT step below 0.3 m/s (config/robot_runtime.yaml groot.min_walk_speed: a smaller command is sent as
# idle), so navigation walks at 0.31-0.35 and needs a limits file with vx >= 0.35 (g1_limits_today.yaml); S1 still clamps downstream.
GOAL_LIMITS = {"v_fwd_max": 0.35, "v_back_max": 0.33, "v_min": 0.31, "wz_max": 0.45, "goal_pos_tol": 0.3}
# how it takes corners: heading error that makes it stop and turn (at a segment start / while tracking), and how much corners are rounded
TUNE = {"align_enter": 0.52, "rotate_min_angle": 0.52,          # 30 deg (operator 2026-12-14): less is steered while walking
        "corner_radius": 0.5,
        "min_lookahead": 0.3, "max_lookahead": 0.9, "slow_radius": 0.9,     # pure pursuit: aim point distance; turn radius below which it slows
        "walk_floor": False,                                                  # never ask for a forward speed the robot would not step at
        "start_speed": 0.0,                                                   # a walk starts at this speed, not from zero (0 = off; the page sets 0.3)
        "predict_s": 1.3}                                                     # steer from where the robot will be after its response delay
                                                                              # (robot 2026-12-14: the body starts turning 1.3 s after the command; 1.3 best in sim)
GOAL_SPEED_MAX = 0.5


def set_goal_speed(vx_limit: float = GOAL_SPEED_MAX, wz_limit: float = GOAL_SPEED_MAX, env: str | None = None) -> float:
    """Walking speed toward a goal: 0.5 m/s, or G1_GOAL_SPEED (0.31 .. 0.5) to go slower; never above the operator limits file."""
    try:
        want = float((os.environ.get("G1_GOAL_SPEED") if env is None else env) or GOAL_SPEED_MAX)
    except ValueError:
        want = 0.35                                           # unreadable ("0,5"): go slow rather than refuse to start
    if not want == want:
        want = 0.35
    v = max(GOAL_LIMITS["v_min"] + 0.01, min(GOAL_SPEED_MAX, want, vx_limit))
    GOAL_LIMITS["v_fwd_max"] = v
    GOAL_LIMITS["wz_max"] = min(0.5 if v > 0.35 else 0.45, wz_limit)
    return v


def set_goal_turn(wz: float, wz_limit: float = 0.5) -> float:
    """Fastest turn toward a goal (rad/s), 0.2 .. 0.5, never above the operator limits file. Call after set_goal_speed (which resets it)."""
    GOAL_LIMITS["wz_max"] = max(0.2, min(0.5, float(wz), float(wz_limit)))
    return GOAL_LIMITS["wz_max"]


def restore_walk_speed(path, vx_limit: float, wz_limit: float) -> str:
    """The speed and turn rate last chosen on the page (operator_runtime writes the file). G1_GOAL_SPEED wins over the file's speed."""
    try:
        saved = json.loads(Path(path).read_text())
        speed, turn = float(saved["speed"]), float(saved["turn"])
    except (OSError, ValueError, KeyError, TypeError):
        return "click-to-go sliders: none saved"
    if not os.environ.get("G1_GOAL_SPEED"):
        set_goal_speed(vx_limit, wz_limit, env=str(speed))
    set_goal_turn(turn, wz_limit)
    return f"click-to-go sliders as last set: {GOAL_LIMITS['v_fwd_max']:.2f} m/s, {GOAL_LIMITS['wz_max']:.2f} rad/s"


def set_walk_floor(on: bool) -> bool:
    TUNE["walk_floor"] = bool(on)
    return TUNE["walk_floor"]


def goal_walk_settings() -> dict:
    return {"speed": round(GOAL_LIMITS["v_fwd_max"], 3), "turn": round(GOAL_LIMITS["wz_max"], 3), "walk_floor": bool(TUNE["walk_floor"]),
            "speed_min": round(GOAL_LIMITS["v_min"] + 0.01, 3), "speed_max": GOAL_SPEED_MAX, "turn_min": 0.2, "turn_max": 0.5}


def set_steer_delay(env: str | None = None) -> float:
    """How far ahead click-to-go steers (s): 1.3, or G1_STEER_DELAY (0 .. 1.5; 0 = off). Unreadable -> off."""
    raw = (os.environ.get("G1_STEER_DELAY") if env is None else env) or "1.3"
    try:
        s = float(raw)
    except ValueError:
        s = 0.0
    TUNE["predict_s"] = min(1.5, s) if s > 0 else 0.0          # (nan and negative -> off)
    return TUNE["predict_s"]


set_goal_speed()
set_steer_delay()
if os.environ.get("G1_WALK_START") == "1":
    TUNE["start_speed"] = 0.3           # skip the ramp from zero (the robot does not step below 0.3 m/s)
if os.environ.get("G1_WALK_FLOOR") == "1":
    TUNE["walk_floor"] = True           # keep walking through turns instead of slowing below 0.3 m/s
if os.environ.get("G1_MESSAGE_HOLD") == "1":
    TUNE["slow_radius"] = 0.45          # hold the speed through gentle turns: every speed change is a new walking message
GOAL_START_S = 60.0                      # a goal not started within this is dropped
MAX_REPLANS, BLOCKED_BEFORE_REPLAN_S, REPLAN_GAP_S, VIRTUAL_TTL_S = 30, 2.0, 0.5, 15.0      # twice as quick to react since 2026-12-11
REPLAN_PERIOD_S = 0.25
PARTIAL_GAIN_M = 0.3        # a new goal's part route must end at least this much nearer to the goal than the robot is
MAP_BLOCKED_BEFORE_REPLAN_S = 1.0
HEADING_MIN_WZ = 0.2              # the final turn to a goal's heading is never asked for more slowly than this (rad/s)
TURN_GAIN, TURN_IN_PLACE_MAX = 1.3, 0.45      # turning on the spot is a bit faster than the turn slider (operator)
SETTLE_AFTER_RAD, SETTLE_S = 0.5, 0.7         # turned this far on the spot: stand this long before the first step (operator)
PIVOT_OVER = 3.0                  # walk_wz_max: a wanted turn rate this many times the walking limit is turned in place
PIVOT_AFTER_S = 0.5               # ...only when wanted that long without a break: a single tick stopped the walk every 1.5 s (2026-12-16)
PROGRESS_M, EXTEND_AT_M = 1.0, 1.5       # replans are counted since the robot last got a metre further; extend a part route this close to its end
AWAY_REPLANS = 3          # this many part routes in a row that lead away from the goal: stand and say so, do not turn round after each one (2026-12-15)
TRAVEL_FACTOR, TRAVEL_EXTRA_M = 3.0, 10.0   # a goal is dropped after walking this much more than its straight distance (exploring in circles)


def leads_away(route, here, goal) -> bool:
    """A part route that does not end at least PARTIAL_GAIN_M nearer to the goal than the robot stands."""
    return bool(getattr(route, "partial", False)) and math.dist(route[-1], goal) > math.dist(here, goal) - PARTIAL_GAIN_M


BACK_AFTER_S, BACK_S, BACK_V, MAX_BACKS = 1.5, 1.5, -0.3, 2   # boxed in (no route): after this long step back this long at this speed, this often per goal


class Route(list):
    """Planned points, the goals they lead to, and the stop generation they were planned in."""
    gen, goals, partial = 0, (), False
    heading = None                        # body yaw (rad, odom) wanted at the last goal; None = whatever the walk ends with


class NavSessionAdapter:
    goal_heading = None                   # of the goal being walked (kept across replans)
    navlog = None                         # runtime/nav_log.NavLog, set by the runtime
    def __init__(self, session, clock=time.monotonic):
        self.s, self.clock = session, clock
        self._pending = False
        self._active = False  # False after stop(): command() is zero until new waypoints (no decaying ramp on re-arm)
        self.loaded: dict | None = None
        self._odom_path: list | None = None   # the odom-frame points of a /api/goto goal (None for a start-relative path)
        self.planner = None              # (start (x, y), goal (x, y)) -> [(x, y), ...]; set by cli.py when there is a map
        self.fix: tuple | None = None    # newest external (stamp, x, y, yaw)
        self.goal_path: list | None = None
        self.goal_reason = ""
        self._relative_session = None    # the waypoint panel's own session, kept while a map goal runs
        self.gen = 0                     # bumped by every stop: a route planned before it is refused
        self.goals: list = []
        self.replans = 0
        self._away = 0
        self.blocked_fn = None           # () -> distance (m) of what stops the robot now, else None (set by cli.py)
        self.route_clear = None          # (path, extra points) -> bool (set by cli.py)
        self.lock = None                 # the runtime lock, for the replanner thread
        self.held_fn = None              # () -> the operator's HOLD input is accepted now (set by cli.py)
        self.hold_route = False          # the route is known bad and there is no other: stand
        self.partial = False             # the route ends short of the goal (the map has not got there yet)
        self._mark = None                # where the replan count last started again
        self.origin = None               # where the robot stood when the goal was sent
        self._sent: list = []            # (time, vx, wz) asked for lately
        self._walked, self._budget, self._at = 0.0, math.inf, None
        self._last_held = 0.0
        self.virtual: list = []          # (stamp, x, y): what the guard stopped for
        self._blocked_since = None
        self._planned_at = 0.0
        self._loaded_at = 0.0
        self._started = False

    # ---------------------------------------------------------------- map goals (odom frame)
    @property
    def path_pts(self):
        return self.goal_path if self.goal_path is not None else self._odom_path

    def external_pose(self, t: float, x: float, y: float, yaw: float) -> None:
        """Healthy localisation poses (runtime/mapview.MapService, under the runtime lock)."""
        if self.fix is not None and t <= self.fix[0]:
            return
        if self.goal_path is not None and self._active and self.fix is not None and t - self.fix[0] < FIX_STALE_S and (
                math.hypot(x - self.fix[1], y - self.fix[2]) > FIX_JUMP_M or abs(math.remainder(yaw - self.fix[3], 2 * math.pi)) > FIX_JUMP_RAD):
            self.stop("localisation jumped")
        self.fix = (t, float(x), float(y), float(yaw))
        self.s.external_pose(t, x, y, yaw)

    def _fresh_fix(self):
        return self.fix if self.fix is not None and -0.05 <= self.clock() - self.fix[0] <= FIX_STALE_S else None

    def plan_goal(self, goals, origin=None) -> "Route":
        """The route through the clicked goals from the present pose. Slow and side-effect free: call WITHOUT the runtime lock."""
        if self.planner is None:
            raise ValueError("no map planner (start serve with --autonomy, the lidar and DLIO)")
        gen = self.gen
        fix = self._fresh_fix()
        if fix is None:
            raise ValueError("no fresh localisation pose")
        now = self.clock()
        extra = [(x, y) for t, x, y in self.virtual if now - t <= VIRTUAL_TTL_S]
        path, at = Route([(fix[1], fix[2])]), (fix[1], fix[2])
        why, self._why = getattr(self, "_why", None) or "new goal", None
        prefer, self._prefer = getattr(self, "_prefer", None), None
        asked, t0 = [(float(g[0]), float(g[1])) for g in goals], time.perf_counter()
        try:
            for g in goals:
                kw = {} if origin is None else {"origin": origin}
                if prefer is not None:                        # a replan: stay near the route being walked
                    kw["prefer"] = prefer
                leg = self.planner(at, (float(g[0]), float(g[1])), extra, **kw)
                path += leg[1:]
                at = (float(g[0]), float(g[1]))
                if getattr(leg, "partial", False):
                    path.partial = True
                    break
        except ValueError as e:
            if self.navlog is not None:
                self.navlog.plan(why, (fix[1], fix[2], fix[3]), asked, None, str(e), 1000 * (time.perf_counter() - t0), self.replans)
            raise
        if self.navlog is not None:
            self.navlog.plan(why, (fix[1], fix[2], fix[3]), asked, path, None, 1000 * (time.perf_counter() - t0), self.replans)
        # A NEW goal's part route must lead toward it. 2026-12-11 on the robot: goal 1.5 m away, the route went the other way to the edge of
        # the seen floor and ended 1.7 m from the goal. (Replans keep exploring: going round something may lead away for a while.)
        if why == "new goal" and path.partial and math.dist(path[-1], asked[-1]) > math.dist(path[0], asked[-1]) - PARTIAL_GAIN_M:
            msg = "no way toward the goal on the floor seen so far (the only part route leads away): choose a nearer point, or look around first"
            if self.navlog is not None:
                self.navlog.plan(why, (fix[1], fix[2], fix[3]), asked, None, msg, 1000 * (time.perf_counter() - t0), self.replans)
            raise ValueError(msg)
        path.gen, path.goals = gen, [(float(g[0]), float(g[1])) for g in goals]
        return path

    def _load_route(self, path: "Route") -> None:
        from humanoid_arc_bme.onboard.nav.controllers import RegulatedPurePursuit
        from humanoid_arc_bme.onboard.nav.follower import FollowerConfig
        from humanoid_arc_bme.onboard.nav.limits import NavLimits
        from humanoid_arc_bme.onboard.nav.runtime_hook import NavSession

        gen = self.gen
        fix = self._fresh_fix()
        if fix is None:
            raise ValueError("no fresh localisation pose")
        old = self.s.follower if self._active and self.goal_path is not None and not self._pending and not self.hold_route else None
        walking = (old is not None and old.state == "TRACK" and old._last_t is not None and self.clock() - old._last_t < 0.2
                   and len(path) > 1)             # (read BEFORE stop(), which changes the state)
        if walking:                               # and only when the new route starts roughly the way the robot is heading
            err = math.atan2(path[1][1] - path[0][1], path[1][0] - path[0][0]) - fix[3]
            walking = abs((err + math.pi) % (2 * math.pi) - math.pi) < TUNE["align_enter"]
        if self._relative_session is None:
            self._relative_session = self.s
        self.s.stop()
        # the heading is localisation's, not the IMU's; turn on the spot before walking when more than 0.35 rad off
        # never ask for less than walking speed on the way to a segment's end: the robot would stand there until the timeout
        slow = GOAL_LIMITS["v_min"]
        self.s = NavSession(controller=RegulatedPurePursuit(approach_dist=0.01, min_approach_v=slow, rotate_min_angle=TUNE["rotate_min_angle"],
                                                        min_lookahead=TUNE["min_lookahead"], max_lookahead=TUNE["max_lookahead"],
                                                        regulated_min_radius=TUNE["slow_radius"]), limits=NavLimits(**GOAL_LIMITS),
                            use_imu_yaw=False,
                            config=FollowerConfig(align_enter=TUNE["align_enter"], align_exit=0.15, blocked_timeout_s=60.0, v_creep=slow))
        self.s.follower.shaper.v_start = TUNE["start_speed"]
        self.s.external_pose(*fix)
        if walking:                                       # keep walking through a replan instead of ramping up from zero again
            self.s.follower.shaper.vx, self.s.follower.shaper.wz, self.s.follower._last_t = old.shaper.vx, old.shaper.wz, old._last_t
        self.partial = getattr(path, "partial", False)
        self.loaded = self.s.load({"waypoints": [list(p) for p in path], "frame": "odom", "smoothing": "corner", "corner_radius": TUNE["corner_radius"],
                                   "goal_yaw": None if self.partial else self.goal_heading})   # a part route does not end at the goal
        self.goal_path = [list(p) for p in path]
        self._pending, self._active = True, True
        self._blocked_since, self._planned_at = None, self.clock()
        self._map_blocked_since = self._prefer = None
        if self.gen != gen:                  # STOP (lock free) landed while loading
            self._pending, self._active = False, False
            self.s.stop()

    def start_goal(self, path: "Route") -> dict:
        """Load a planned route. The robot moves only in waypoint mode, armed, with HOLD pressed."""
        if path.gen != self.gen:
            raise ValueError("stopped or cancelled while planning")
        self.gen += 1                    # a replan of the previous goal that is still running is now void
        self.virtual, self.hold_route = [], False
        self._backs, self._hold_since, self._back_until = 0, None, 0.0
        self.goal_heading = path.heading
        self._load_route(path)
        self.goals, self.replans, self.goal_reason = list(path.goals), 0, ""
        self._loaded_at, self._started = self.clock(), False
        self._last_held = self.clock()
        self._mark, self._walked, self._at = None, 0.0, None
        self._sent = []
        self.origin = (self.fix[1], self.fix[2])
        self._budget = TRAVEL_FACTOR * math.dist((self.fix[1], self.fix[2]), self.goals[-1]) + TRAVEL_EXTRA_M
        return {**self.loaded, "points": len(path)}

    def maintain(self) -> str | None:
        """Replan while a goal is being walked (bounded; approved: no new confirmation). Called ~2 Hz from its own thread."""
        gen0 = self.gen                       # any stop or newer goal / path from here on voids this replan
        now = self.clock()
        fix = self._fresh_fix()
        held = self.held_fn is None or self.held_fn()
        done = self.s.status().get("state") == "SUCCEEDED" and not self.partial
        turning = getattr(getattr(self.s, "follower", None), "state", None) == "FINAL_ALIGN"   # there already: nothing to replan
        if self.goal_path is None or not self._active or self._pending or fix is None or not held or done or turning:
            self._blocked_since = None
            return None
        d = self.blocked_fn() if self.blocked_fn is not None else None
        if d is None:
            self._blocked_since = None
        elif self._blocked_since is None:
            self._blocked_since = now
        blocked = self._blocked_since is not None and now - self._blocked_since >= BLOCKED_BEFORE_REPLAN_S
        failed = self.s.status().get("state") == "FAILED"
        extend = self.partial and (self.s.status().get("state") == "SUCCEEDED" or math.dist((fix[1], fix[2]), self.goal_path[-1]) < EXTEND_AT_M)
        pos = (fix[1], fix[2])
        if self._at is None:
            self._at, self._mark = pos, pos
        if math.dist(pos, self._at) > 0.2:                # (steps of 0.2 m: pose noise does not add up)
            self._walked, self._at = self._walked + math.dist(pos, self._at), pos
        if math.dist(pos, self._mark) > PROGRESS_M:       # getting somewhere: start the replan count again
            self._mark, self.replans, self._away = pos, 0, 0
        if self._walked > self._budget:
            self._locked_stop(f"gave up after walking {self._walked:.0f} m")
            return "gave up"
        extra = [(x, y) for t, x, y in self.virtual if now - t <= VIRTUAL_TTL_S]
        here = (fix[1], fix[2])
        goal_path = list(self.goal_path)
        remaining = goal_path[1:]
        if len(goal_path) > 2:                                        # from the end of the segment the robot is on
            def off(i):
                ax, ay = goal_path[i]
                dx, dy = goal_path[i + 1][0] - ax, goal_path[i + 1][1] - ay
                t = max(0.0, min(1.0, ((here[0] - ax) * dx + (here[1] - ay) * dy) / max(dx * dx + dy * dy, 1e-9)))
                return math.hypot(here[0] - ax - t * dx, here[1] - ay - t * dy)
            remaining = goal_path[min(range(len(goal_path) - 1), key=off) + 1:]
        in_map = self.route_clear is not None and not self.route_clear([here] + [tuple(p) for p in remaining], extra)
        # the map flickers: the route counts as blocked only when it stays so (the guard stops the robot meanwhile if something is there)
        since = getattr(self, "_map_blocked_since", None)
        self._map_blocked_since = (now if since is None else since) if in_map else None
        in_map = in_map and now - self._map_blocked_since >= MAP_BLOCKED_BEFORE_REPLAN_S
        if not (blocked or in_map or failed or extend or self.hold_route) or now - self._planned_at < REPLAN_GAP_S:
            return None
        self._planned_at = now
        if self.replans >= MAX_REPLANS:
            self._locked_stop("no way through after %d replans" % MAX_REPLANS)
            return "gave up"
        self.replans += 1
        if blocked:                                                   # remember what the guard sees, across the corridor
            c, s = math.cos(fix[3]), math.sin(fix[3])
            # only the newest wall: they piled up over a goal and fenced the robot in (robot, 2026-12-14: 14 of 23 such replans failed)
            self.virtual = []
            self.virtual += [(now, fix[1] + c * d - s * side, fix[2] + s * d + c * side) for side in (-0.15, 0.0, 0.15)]
        goals = list(self.goals)
        while len(goals) > 1 and math.dist(here, goals[0]) < 0.5:
            goals.pop(0)
        if in_map:                                  # known blocked: stand while looking for another way
            with self.lock or contextlib.nullcontext():
                if self.gen == gen0:
                    self.hold_route = True
        self._why = "blocked" if blocked else "map" if in_map else "extend" if extend else "follower failed" if failed else "waiting for a way"
        if goals == list(self.goals):
            self._prefer = [here] + [tuple(p) for p in remaining]
        try:
            route = self.plan_goal(goals, origin=self.origin)
        except ValueError as e:
            with self.lock or contextlib.nullcontext():
                if self.gen == gen0:
                    self.hold_route = True            # stand until a way is found or the operator acts
                    self.goal_reason = f"waiting: {e}"
                    # the walls remembered from guard stops must not seal the route for a minute (robot, 2026-12-14): the next try
                    # plans without them. The guard still stops the robot at anything that is really there.
                    self.virtual = []
            return "no route"
        # Replans may explore (going round something leads away for a while), but not forever: 2026-12-15 on the robot the goal was next to unseen
        # floor, every replan picked another edge of the seen floor (behind the robot, beside it), and the robot turned 150 degrees after each one.
        self._away = getattr(self, "_away", 0) + 1 if leads_away(route, here, goals[-1]) else 0
        if self._away >= AWAY_REPLANS:
            self._away = 0
            self._locked_stop("no way toward the goal on the floor seen so far (%d part routes in a row lead away): choose a nearer point, or look around first" % AWAY_REPLANS)
            return "gave up"
        with self.lock or contextlib.nullcontext():
            if self.gen != gen0 or route.gen != gen0 or not self._active:
                return None
            try:
                self._load_route(route)
            except ValueError:
                return None
            self.goals, self.goal_reason, self.hold_route = goals, "", False
        return "replanned (%s)" % ("blocked" if blocked else "map" if in_map else "extended" if extend else "follower")

    def _locked_stop(self, reason: str) -> None:
        with self.lock or contextlib.nullcontext():
            self.stop(reason)

    def start_replanner(self, period_s: float = REPLAN_PERIOD_S) -> None:
        def run():
            while True:
                time.sleep(period_s)
                try:
                    self.maintain()
                except Exception as e:  # noqa: BLE001 - navigation help only; a fault stops the goal
                    self._locked_stop(f"replanner error: {type(e).__name__}: {e}")
        threading.Thread(target=run, daemon=True, name="nav-replan").start()

    def _arrived(self) -> bool:
        """Within the goal tolerance of the LAST goal: done (a noisy pose never satisfies the follower's own 'stood still')."""
        f = self.s.follower
        if f.state == "SUCCEEDED":
            return not self.partial
        if f.state == "FINAL_ALIGN":
            return False
        if len(self.goals) == 1 and math.dist((self.fix[1], self.fix[2]), self.goals[0]) <= GOAL_LIMITS["goal_pos_tol"]:
            yaw = None if self.partial else self.goal_heading
            if yaw is not None and abs(math.remainder(self.fix[3] - yaw, 2 * math.pi)) > self.s.follower.limits.goal_yaw_tol:
                if not self._pending and f.plan is not None:       # there, but not facing the asked way: turn on the spot first
                    f.seg_i, f.state = len(f.plan.segments) - 1, "FINAL_ALIGN"
                return False
            f.state, f.reason, self.partial = "SUCCEEDED", "", False
            return True
        return False

    def set_waypoints(self, waypoints) -> dict:
        self.gen += 1
        if self._relative_session is not None:
            self.s.stop()
            self.s, self._relative_session = self._relative_session, None
        self.goal_path = None
        pts = [[float(w[0]), float(w[1])] for w in waypoints]
        if len(pts) == 1:
            pts = [[0.0, 0.0]] + pts  # a single goal: straight from the start pose
        self.loaded = self.s.load({"waypoints": pts, "frame": "start", "smoothing": "corner"})
        self._odom_path = None
        self._pending, self._active = True, True
        return self.loaded

    @property
    def has_external_pose(self) -> bool:
        return getattr(self.s, "external_fixes", 0) > 0

    def set_goal_odom(self, goals, now: float | None = None) -> dict:
        """Waypoints in the ODOM frame (the frame the map shows), e.g. a click on the map. The path runs from the current
        pose to the goals. Refused until at least one external pose fix has arrived (otherwise the goal would be followed
        against dead reckoning in a different frame)."""
        if not self.has_external_pose:
            raise PermissionError("no localizer pose yet (DLIO not running): a map goal cannot be followed")
        self.gen += 1                    # a route planned or running before this call is void; the old map goal's path must not shadow this one
        self.goal_path = None
        now = self.clock() if now is None else now
        p = self.s.odom.pose(now)
        pts = [[p.x, p.y]] + [[float(g[0]), float(g[1])] for g in goals]
        self.loaded = self.s.load({"waypoints": pts, "frame": "odom", "smoothing": "corner"})
        self._odom_path = pts
        self._pending, self._active = True, True
        return self.loaded

    def command(self, state):
        if not self._active:
            return (0.0, 0.0, 0.0)
        now = self.clock()
        if self.goal_path is not None and self._fresh_fix() is None:
            self.stop("localisation lost")                     # never walk to a map goal on dead reckoning
            return (0.0, 0.0, 0.0)
        if self.goal_path is not None:
            if self.held_fn is None or self.held_fn():
                if not self._started and now - self._loaded_at > GOAL_START_S:
                    self.stop("goal expired")
                    return (0.0, 0.0, 0.0)
                self._started, self._last_held = True, now
            else:                                             # not held: the follower does not run; a long pause drops the goal
                if now - (self._last_held if self._started else self._loaded_at) > GOAL_START_S:
                    self.stop("goal expired")
                return (0.0, 0.0, 0.0)
            while len(self.goals) > 1 and math.dist((self.fix[1], self.fix[2]), self.goals[0]) < 0.5:
                self.goals.pop(0)
            if self._arrived():
                return (0.0, 0.0, 0.0)
            if self.hold_route:
                # No way through from here (2026-12-15: boxed in, 'no route' for 27 s): step back a little (about 0.45 m), then the replan
                # looks again from there. The obstacle stage still guards the rear (the lidar's map); it may refuse, then the robot stands.
                since = getattr(self, "_hold_since", None)
                since = self._hold_since = now if since is None else since
                until = getattr(self, "_back_until", 0.0)
                if now < until:
                    self._sent.append((now, BACK_V, 0.0))
                    return (BACK_V, 0.0, 0.0)
                if now - since >= BACK_AFTER_S and getattr(self, "_backs", 0) < MAX_BACKS and str(self.goal_reason).startswith("waiting"):   # only when no route was found (not while a map-blocked replan is running)
                    self._backs = getattr(self, "_backs", 0) + 1
                    self._back_until, self._hold_since = now + BACK_S, None
                    return (BACK_V, 0.0, 0.0)
                return (0.0, 0.0, 0.0)
            self._hold_since = None
        if self._pending:
            self.s.start(now)
            self._pending = False
        if self.blocked_fn is not None and self.blocked_fn() is not None:
            self._sent = []                       # the guard is holding the robot: what was asked for is not happening
        if self.goal_path is not None and TUNE["predict_s"] > 0 and self.fix is not None:
            # the robot answers late: replay what was asked in the last predict_s onto the newest fix
            _t, x, y, yaw = self.fix
            self._sent = [(t, v, w) for t, v, w in self._sent if now - t < TUNE["predict_s"]]
            for i, (t, v, w) in enumerate(self._sent):
                dt = (self._sent[i + 1][0] if i + 1 < len(self._sent) else now) - t
                v = v if abs(v) >= 0.3 else 0.0
                x, y, yaw = x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt, yaw + w * dt
            self.s.external_pose(now, x, y, yaw)
        c = self.s.tick(now, state)
        vx, vy, wz = c.vx, c.vy, c.wz
        if self.goal_path is not None:
            if getattr(getattr(self.s, "follower", None), "state", None) == "FINAL_ALIGN" and 0.01 < abs(wz) < HEADING_MIN_WZ:
                wz = math.copysign(HEADING_MIN_WZ, wz)
            if TUNE["walk_floor"] and self.s.follower.state == "TRACK" and 0.05 < vx < GOAL_LIMITS["v_min"]:
                vx = GOAL_LIMITS["v_min"]                         # (the obstacle stage runs after this and still caps or stops it)
            limit = TUNE.get("walk_wz_max")
            if limit:
                # A bend too tight to walk at this turn rate is turned IN PLACE (then walked), instead of walking a wide arc off the
                # route; back to walking once the wanted rate is within the limit again.
                pivot = self._pivot_wanted(now, vx, wz, limit)
                if vx > 0.05:
                    if pivot:
                        vx = 0.0
                    else:                                         # the controller limits it too; steer-ahead must use what is sent
                        wz = max(-limit, min(limit, wz))
            vx, wz = self._turn_then_settle(now, vx, wz)
            self._sent.append((now, vx, wz))
        return (vx, vy, wz)

    def _turn_then_settle(self, now: float, vx: float, wz: float) -> tuple:
        """On the spot: a bit faster. After a large turn: stand SETTLE_S before the first step (it was taken from a twisted stance)."""
        dt = min(0.2, max(0.0, now - getattr(self, "_turn_t", now)))
        self._turn_t = now
        if now < getattr(self, "_settle_until", -1e9):
            return 0.0, 0.0
        if vx > 0.05:
            if getattr(self, "_turned", 0.0) >= SETTLE_AFTER_RAD:
                self._turned, self._settle_until = 0.0, now + SETTLE_S
                return 0.0, 0.0
            self._turned = 0.0
        elif abs(wz) > 0.01:
            wz = math.copysign(max(abs(wz), min(TURN_IN_PLACE_MAX, abs(wz) * TURN_GAIN)), wz)
            self._turned = getattr(self, "_turned", 0.0) + abs(wz) * dt
        return vx, wz

    def _pivot_wanted(self, now: float, vx: float, wz: float, limit: float) -> bool:
        """Stop and turn in place? Yes once the wanted turn rate stayed above PIVOT_OVER * limit for PIVOT_AFTER_S; no again when
        it is within the limit."""
        if abs(wz) > PIVOT_OVER * limit and vx > 0.05:
            since = getattr(self, "_pivot_since", None)
            since = self._pivot_since = now if since is None or now - getattr(self, "_pivot_seen", now) > 0.2 else since
            self._pivot_seen = now
            if now - since >= PIVOT_AFTER_S:
                self._pivot = True
        else:
            self._pivot_since = None
            if abs(wz) <= limit:
                self._pivot = False
        return getattr(self, "_pivot", False)

    @property
    def require_external_pose(self) -> bool:
        return bool(getattr(self.s, "require_external_pose", False))

    @require_external_pose.setter
    def require_external_pose(self, on: bool) -> None:
        if hasattr(self.s, "require_external_pose"):
            self.s.require_external_pose = bool(on)

    def stop(self, reason: str = "") -> None:
        self.partial, self.origin = False, None
        if reason and self.navlog is not None:
            self.navlog.event("stop", {"reason": reason})
        self.gen += 1
        if reason:
            self.goal_reason = reason
        self._pending, self._active = False, False
        self._odom_path = None
        self.s.stop()

    def status(self) -> dict:
        d = self.s.status()
        d.update({"loaded": self.loaded, "pending_start": self._pending, "active": self._active,
                  "goal_path_points": None if self.goal_path is None else len(self.goal_path), "goal_stopped": self.goal_reason, "replans": self.replans, "partial": self.partial})
        return d


def load_nav(module_name: str | None, config: dict | None = None, clock=time.monotonic):
    """(follower, "ok") or (None, reason)."""
    if not module_name:
        return None, "no nav_module configured"
    try:
        mod = importlib.import_module(module_name)
    except Exception as e:  # noqa: BLE001
        return None, f"cannot import {module_name}: {type(e).__name__}: {e}"
    if hasattr(mod, "NavSession"):
        f = NavSessionAdapter(mod.NavSession(), clock)
    elif hasattr(mod, "make_follower"):
        f = mod.make_follower(config or {})
    else:
        return None, f"{module_name} has neither NavSession nor make_follower()"
    for m in ("set_waypoints", "command", "status"):
        if not callable(getattr(f, m, None)):
            return None, f"{module_name} follower lacks {m}()"
    return f, "ok"
