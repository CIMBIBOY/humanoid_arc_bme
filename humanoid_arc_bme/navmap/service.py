"""Click-to-go goal service (implementer B).

A click (x, y, z in the saved map's frame "gmap") becomes a plan, and after ONE operator Confirm a chain of single-leg `Route`s that go
through the existing gateway submit path (`StackCommandService.submit`). Nothing else moves the robot.

Design rules (spec_click_to_go.md + spec_review.md "required changes", user decisions of 2026-11-26):
- F1: every leg is its own `Route` of ONE waypoint, converted to odom and submitted from the CURRENT pose, so the executor re-aims at the planned
  vertex (it fixes its line through wherever the leg started and ignores sideways error at arrival).
- Auto-replan under the one Confirm is bounded: same goal only (the snapped goal may not move > goal_move_max_m), <= max_replans, each replan must
  shorten the plan by >= progress_min_m versus the previous plan's length, one session deadline and one distance cap across ALL resubmitted routes,
  only floored Routes through the submit path, the Confirm's own `accept_relaxations` value is reused (never True if the operator declined),
  every replan is logged.
- The Confirm is REVOKED (state STOPPED / FAILED, no auto-resume) on: operator STOP (any stop we did not tag), disarm, fault, mode != ros,
  HOLD released > hold_release_s, localizer unhealthy, session deadline, distance cap, unknown executor failure.
- Our own stops carry the prefix OWN_STOP_PREFIX in the stop reason and set a flag first, so they are never mistaken for an operator STOP.
- Turn footprint: before every leg that needs a turn, the footprint at the current pose is checked against the MAP (sides/rear are blind to the
  live sensors, and the lidar is mounted inverted on the robot: nothing here assumes a vertical FOV).

Interfaces this module codes against (assumed; see navmap/INTERFACES.md of implementer A if present, adapt the thin `_Planner` calls below):
  planner.plan(start_xy, goal_xyz, dynamic_cells=(), profile=None) -> PlanResult-like with
       .ok (bool), .reason (str), .path (list[(x, y)] in gmap, first = start, last = snapped goal), .length_m, .unseen_frac (0..1, optional),
       .relaxations (list[str], optional)
  planner.turn_clear(x, y, radius_m) -> (bool, reason)         # footprint at (x, y) free in the map
  planner.map_status() -> dict                                   # loaded, map_id, name, ...
gateway: submit(cmd) -> TaskStatus, stop(why), status() -> {state, phase, message, command, safety, reasons}   (StackCommandService)
env(): dict(pose=(x, y, yaw) in odom or None, pose_healthy, held, mode, armed, fault, min_walk_mps)
t_gmap_odom(): (x, y, yaw) or None  (None = no accepted relocalisation: goals refused); identity in the sim.
"""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from humanoid_arc_bme.onboard.command.types import ROUTE_MAX_LENGTH_M, Route

log = logging.getLogger(__name__)

OWN_STOP_PREFIX = "navmap:"          # every stop the service itself issues starts with this (never an operator STOP)

IDLE, PLANNED, RUNNING, SUCCEEDED, FAILED, STOPPED = "IDLE", "PLANNED", "RUNNING", "SUCCEEDED", "FAILED", "STOPPED"
TERMINAL = (SUCCEEDED, FAILED, STOPPED)
NOLEG = "<no leg left>"
SWAP_DECLINED = "<swap declined>"    # _next_leg(swap=True): the executor did not take the new route in place; the caller does the old stop + submit


def _isnum(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


@dataclass(frozen=True)
class GoalConfig:
    plan_ttl_s: float = 30.0
    max_replans: int = 3
    progress_min_m: float = 0.5            # a replan with NO new blocked cells must be shorter than the REMAINING previous plan by this much
    detour_max_m: float = 1.5              # a replan after a real obstacle was painted (or an off-path replan) may be at most this much LONGER than the remaining plan
    goal_move_max_m: float = 0.30          # replans may not move the snapped goal further than this from the confirmed one
    session_deadline_cap_s: float = 600.0
    distance_cap_m: float = 60.0           # min(this, distance_cap_factor * initial length)
    distance_cap_factor: float = 2.0
    blocked_s: float = 3.0                 # runner stop this long -> replan (fires before the executor's 10 s blocked_s)
    stuck_progress_m: float = 0.20
    blocked_disc_m: float = 0.35           # a runner stop blocks at most a disc of this radius around the reported nearest cell
    blocked_max_cells: int = 40            # ... and at most this many cells per stop
    plan_heading_stub_m: float = 0.0       # >0 (sim 0.5, 2026-11-29): a REPLAN starts with a stub of this length along the robot's heading and plans from its end, so the first leg does not
                                           # point anywhere relative to where the robot faces (p44/p45: head_err 0.2-1.5 rad, swaps declined at 0.9-1.5). The planner itself still takes only a position.
    plan_heading_min_rad: float = 0.35     # no stub when the goal bearing is already within this of the heading
    evidence_min_hits: int = 0             # >0 (sim 3, 2026-11-30): replans paint WORLD-FRAME EVIDENCE cells (navmap/evidence.py: seen >= this many times over >= evidence_min_span_s, dropped evidence_memory_s after the last sighting) instead of raw live cost-map cells. 0 = off
    evidence_min_span_s: float = 0.4
    evidence_max_yaw_rate: float = 0.25   # rad/s: no evidence is collected while the robot turns faster than this (the cost map smears)
    evidence_route_clear_m: float = 0.0    # >0 (sim 0.45, needs evidence_min_hits): confirmed obstacle evidence within this distance of the route in force, within evidence_route_ahead_m ahead, REPLANS NOW (the planner paints the evidence and routes around it); this is the planner's way of avoiding, local avoidance is only a trim. 0 = off
    evidence_route_ahead_m: float = 2.5
    evidence_route_min_cells: int = 2
    evidence_detour_max_m: float = 6.0     # a replan caused by confirmed evidence on the route may be this much LONGER than what is left of the old route (the old route is known to be blocked, so a longer way round is accepted at once); only a absurd detour is refused
    evidence_route_gap_s: float = 2.0      # at most one such replan per this many seconds
    evidence_memory_s: float = 20.0
    replan_live_radius_m: float = 3.0      # around the fresh live cost-map cells within this distance of the robot (not stored; the obstacle stays on the map only as long as it is seen)
    replan_live_max: int = 2500
    replan_live_map_margin_m: float = 0.25  # a live cell within this distance of an obstacle the MAP already has is not painted again (p50: live wall cells thickened the walls and closed every route: 'narrow passage'); 0 = paint all
    blocked_ttl_s: float = 20.0            # blocked cells expire after this long ...
    blocked_far_m: float = 1.5             # ... or when the robot is farther than this from them
    start_footprint_m: float = 0.40        # never block cells this close to the robot
    doorway_guard_m: float = 0.60          # never block cells this close to a narrow passage of the plan without repeated stops
    moved_min_m: float = 0.30              # the "replan must be shorter" rule applies only after the robot moved this far since the previous plan
    retry_wait_s: float = 3.0
    max_retries: int = 2
    persist_stops: int = 3                 # same-cause stops at the same place ...
    persist_window_s: float = 15.0         # ... within this window fail the session as a persistent obstacle
    persist_radius_m: float = 0.5
    walk_deadband_m: float = 0.05          # walked_m counts displacement between ANCHOR poses; the anchor moves only after the pose left it by this much
    stuck_window_s: float = 15.0
    turn_timeout_s: float = 20.0
    off_path_m: float = 0.35
    smooth_radius_m: float = 0.0           # >0 (sim 1.0, 2026-11-30): round the corners of the route sent to the executor with arcs of this radius (navmap/smooth.py); shrunk on short legs, kept only where the map says the rounded route is free. 0 = sharp polyline (old behaviour)
    smooth_arc_step_rad: float = 0.3       # a route point every this many radians along an arc
    hold_release_s: float = 1.0
    chunk_max_m: float = 25.0              # one leg longer than this is cut (Route limit 30 m is measured from the current pose)
    min_leg_m: float = 0.05                # the executor ignores waypoints closer than this
    turn_first_rad: float = 0.35           # executor servo turn_first_rad: a leg needing less than this is not a turn
    footprint_radius_m: float = 0.30
    tol_sonic_m: float = 0.45              # goal tolerance when min_walk_mps > 0
    tol_wbc_m: float = 0.15                # when min_walk_mps == 0 (Decoupled WBC)
    arrival_margin_m: float = 0.10        # live arrival on the last leg: within tol_m - this -> brake and succeed
    final_approach_max_m: float = 0.80     # arrival 0.30..0.60 m off: one final-approach replan
    floor_missing_corridor: tuple = (1.0, 0.6)   # (ahead, width) m written as DROP after a ground_not_ok stop
    floor_reasons: tuple = ("ground_not_ok", "drop", "negative_obstacle")
    log_max: int = 200
    # SMOOTH path (default): the whole planned polyline goes to the executor ONCE as Route(continuous=True) (pure pursuit, no brake / turn at the
    # vertices, no final-approach hop). False = the old leg-by-leg Routes. autonomy.yaml nav: smooth_path
    smooth_path: bool = True
    route_max_points: int = 20             # Route limit (command.types.ROUTE_MAX_POINTS): a longer polyline is submitted in chunks
    carrot_m: float = 0.7                  # executor path_lookahead_m: the initial-turn / turn-footprint check looks this far along the path
    # EARLY REPLAN (default 0 = off): the executor's local avoidance (nav/local_avoid.py) reports state "boxed" = steering alone cannot clear
    # what is ahead. After this many seconds of it (the robot still walking, no runner stop) the service replans like a blocked stop (the
    # reported cell is painted as a blocked cell) instead of waiting for a runner stop + blocked_s. Same replan caps / persistent-stop rules.
    # The same timer also covers a STAGE-level stop: the obstacle stage cut the walk to zero (reason stopdist / blocked / hold, status `stage_cut`)
    # while the executor wants to walk. That stop is invisible to the runner-stop rule above (safety stays not-stop), so without this the executor's
    # no-motion watchdog ended the task before any replan (Isaac p21).
    avoid_replan_s: float = 0.0
    # SEAMLESS REPLAN (default off): a replan while the executor is walking the continuous path (phase path, translation commanded, no turn, no
    # gate) swaps the new polyline INTO the running walk (executor.update_route): no stop, no brake, no settle gate. The executor declines (robot not
    # walking, heading error to the new carrot > its path_swap_max_err_rad, new route too far from the robot, permit mode differs): the old stop +
    # submit follows. Every give-up rule (max_replans, persistent obstacle, no progress, floor-missing, caps, deadline) is unchanged and halts the
    # robot first. Event `replan_swap` carries the reason (the replan trigger).
    seamless_replan: bool = False
    # Heading error to the first carrot above which the service checks the map for room to turn in place before a continuous route. 0 = turn_first_rad
    # (old). Keep equal to the executor's start-turn threshold (path_start_turn_rad_wide, or path_start_turn_rad): a smaller value refuses routes the
    # executor would simply walk (it turns only above its own threshold).
    start_turn_rad: float = 0.0
    # 0 = off (old): "no room to turn here" fails the route. > 0 (sim 1.2): when the turn is needed but the map has no room, and the heading error to
    # the first carrot is at most this, the continuous route is submitted with no_turn (the executor walks the error off with the diagonal + wz).
    # Must stay below the executor's path_hard_dir_err_rad (1.3), where the walk itself turns in place.
    no_room_walk_off_rad: float = 0.0

    @classmethod
    def from_autonomy(cls, path=None) -> "GoalConfig":
        """GoalConfig with the `nav:` section of config/autonomy.yaml applied (unknown / missing keys keep the defaults)."""
        import dataclasses
        import yaml
        from humanoid_arc_bme.onboard.paths import CONFIG_DIR
        try:
            with open(path or (CONFIG_DIR / "autonomy.yaml")) as f:
                nav = (yaml.safe_load(f) or {}).get("nav") or {}
        except OSError:
            nav = {}
        names = {f_.name for f_ in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in nav.items() if k in names})


@dataclass
class Session:
    id: str
    goal: tuple                    # (x, y, z) as clicked, gmap
    snapped: tuple                 # (x, y) snapped goal of the first plan, gmap
    path: list                     # current plan, gmap, first = start
    length0_m: float
    accept: bool
    created: float
    expires: float                 # PLANNED: TTL; RUNNING: session deadline
    state: str = PLANNED
    confirmed_at: float | None = None
    deadline: float | None = None
    distance_cap_m: float = 0.0
    walked_m: float = 0.0          # robust distance travelled: anchor to anchor, immune to localizer jitter (drives the distance cap)
    raw_path_m: float = 0.0        # sum of every pose step (jitter integrates): logging only, never used for decisions
    anchor: tuple | None = None
    replans: int = 0
    retries: int = 0
    retry_until: float | None = None
    plan_pose: tuple | None = None          # odom pose when the plan in force was made
    dyn_stamp: list = field(default_factory=list)   # (time, x, y) of the pose-independent blocked cells, parallel to `dynamic`
    stop_hist: list = field(default_factory=list)   # (time, x, y, cause) of runner stops
    doorways: list = field(default_factory=list)    # gmap centres of narrow passages of the plans (static-map passable)
    prev_len_m: float = 0.0        # length of the plan in force (progress rule baseline)
    route_k: int = 0               # smooth mode: index of the path segment the robot is on when the current Route was cut
    ev_route_t: float = -1e9                         # last evidence-on-route replan (debounce)
    route_odom: list = field(default_factory=list)   # smooth mode: the polyline in force in odom (first = where it started)
    leg_idx: int = 0               # index of the path vertex the current leg heads for
    leg_target_odom: tuple | None = None
    leg_start_odom: tuple | None = None
    leg_t0: float = 0.0
    leg_phase: str = ""
    chunked: bool = False
    leg_best_rem: float = math.inf
    leg_best_t: float = 0.0
    unseen_frac: float = 0.0
    dynamic: list = field(default_factory=list)      # gmap cells (x, y, why) added as lethal for replans
    reason: str = ""
    blocked_since: float | None = None
    avoid_since: float | None = None
    held_lost_since: float | None = None
    last_pose: tuple | None = None
    profile: str = ""
    tol_m: float = 0.30
    relaxations: list = field(default_factory=list)


class GoalService:
    def __init__(self, gateway, planner, env: Callable[[], dict], t_gmap_odom: Callable[[], tuple | None] = lambda: (0.0, 0.0, 0.0),
                 cfg: GoalConfig | None = None, clock: Callable[[], float] = time.monotonic,
                 dynamic_cells: Callable[[], list] | None = None) -> None:
        self.gw, self.planner, self.env, self.t_fn = gateway, planner, env, t_gmap_odom
        self.cfg = cfg or GoalConfig()
        self.clock = clock
        self.evidence = None
        self._ev_t = -1e9
        self.dynamic_cells = dynamic_cells     # () -> gmap cells [(x, y)] of the runner costmap copied under the loop lock with the same tick's pose
        self.s: Session | None = None
        self.events: deque = deque(maxlen=self.cfg.log_max)
        self._lock = threading.RLock()
        self._own_stop = False
        self._thread: threading.Thread | None = None
        self._run = False

    # ------------------------------------------------------------------ frames
    def _t(self) -> tuple | None:
        t = self.t_fn()
        return None if t is None else tuple(float(v) for v in t)

    @staticmethod
    def _g2o(p, t):
        """gmap point -> odom. T_gmap_odom (tx, ty, th): p_gmap = R(th) p_odom + (tx, ty)."""
        c, s_ = math.cos(t[2]), math.sin(t[2])
        dx, dy = p[0] - t[0], p[1] - t[1]
        return (c * dx + s_ * dy, -s_ * dx + c * dy)

    @staticmethod
    def _o2g(p, t):
        c, s_ = math.cos(t[2]), math.sin(t[2])
        return (t[0] + c * p[0] - s_ * p[1], t[1] + s_ * p[0] + c * p[1])

    # ------------------------------------------------------------------ log
    def _ev(self, kind: str, **kw) -> None:
        e = {"t": round(self.clock(), 2), "kind": kind, "session": self.s.id if self.s else None, **kw}
        self.events.append(e)
        log.warning("navmap %s %s", kind, kw)

    # ------------------------------------------------------------------ set goal
    def set_goal(self, x: float, y: float, z: float = 0.0) -> dict:
        with self._lock:
            now = self.clock()
            if self.s is not None and self.s.state == RUNNING:
                return self._refuse("a goal is already running: cancel it first")
            if not all(math.isfinite(v) for v in (x, y, z)):
                return self._refuse("goal is not a finite point")
            ms = self.planner.map_status()
            if not ms.get("loaded"):
                return self._refuse("no map loaded")
            e = self.env()
            if e.get("pose") is None or not e.get("pose_healthy", False):
                return self._refuse("no healthy pose")
            t = self._t()
            if t is None:
                return self._refuse("robot not placed on the map (relocalise first)")
            if e.get("fault"):
                return self._refuse(f"robot fault: {e['fault']}")
            if not e.get("armed", False):
                return self._refuse("robot is not armed")
            if e.get("mode", "ros") != "ros":
                return self._refuse(f"input mode is {e.get('mode')}, not ros")
            st = self.gw.status()
            if st.get("state") == "running":
                return self._refuse("robot is busy with another command")
            start_g = self._o2g(e["pose"][:2], t)
            plan = self._plan(start_g, (x, y, z), [], e)
            if not plan.ok:
                return self._refuse(plan.reason or "no path")
            tol, prof = self._profile(e)
            length = float(plan.length_m)
            self.evidence = None                                           # a new session starts with no remembered sightings
            self.s = Session(id=uuid.uuid4().hex[:12], goal=(x, y, z), snapped=tuple(plan.path[-1][:2]), path=[tuple(p[:2]) for p in plan.path],
                             length0_m=length, accept=False, created=now, expires=now + self.cfg.plan_ttl_s, prev_len_m=length,
                             unseen_frac=float(getattr(plan, "unseen_frac", 0.0) or 0.0), tol_m=tol, profile=prof,
                             relaxations=list(getattr(plan, "relaxations", []) or []) or self._relax_text(e))
            self._note_doorways(self.s, plan)
            self._ev("planned", length=round(length, 2), legs=len(self.s.path) - 1, unseen=round(self.s.unseen_frac, 2))
            return {"accepted": True, **self._plan_view()}

    def _relax_text(self, e) -> list:
        if e.get("min_walk_mps", 0.0) > 0:
            return [f"walk at SONIC's minimum walking speed ({e['min_walk_mps']:g} m/s, above the global S1 cap) for this goal only; "
                    "the obstacle guard and the stop are unchanged"]
        return []

    def _plan_view(self) -> dict:
        s = self.s
        c = self.cfg
        deadline = min(c.session_deadline_cap_s, 2.0 * s.length0_m / 0.3 + 90.0)
        return {"id": s.id, "path": [list(p) for p in s.path], "length_m": round(s.length0_m, 2), "legs": len(s.path) - 1,
                "unseen_frac": round(s.unseen_frac, 3), "profile": s.profile, "goal_tolerance_m": s.tol_m,
                "relaxations": s.relaxations, "confirm_with": {"id": s.id, "accept_relaxations": bool(s.relaxations)},
                "limits": {"max_replans": c.max_replans, "deadline_s": round(deadline), "distance_cap_m": round(self._dist_cap(s.length0_m), 1)},
                "expires_in_s": c.plan_ttl_s}

    def _track_walk(self, s: Session, pose: tuple) -> None:
        """Anchor-based progress: jitter of a standing robot never leaves the deadband around the anchor, so it adds nothing;
        real motion adds the anchor-to-anchor distance (the undercount is at most one deadband). A pose jump >= 1 m in one tick
        (relocalisation) re-anchors without counting."""
        if s.last_pose is not None:
            step = math.dist(pose, s.last_pose)
            if step < 1.0:
                s.raw_path_m += step
            else:
                s.anchor = pose
        s.last_pose = pose
        if s.anchor is None:
            s.anchor = pose
            return
        d = math.dist(pose, s.anchor)
        if d >= self.cfg.walk_deadband_m:
            s.walked_m += d
            s.anchor = pose

    def _dist_cap(self, length: float) -> float:
        return min(self.cfg.distance_cap_m, self.cfg.distance_cap_factor * length)

    def _profile(self, e) -> tuple:
        if e.get("min_walk_mps", 0.0) > 0:
            return self.cfg.tol_sonic_m, "sonic"
        return self.cfg.tol_wbc_m, "wbc (<= 0.15 m goal, <= 0.2 m/s)"

    def _plan(self, start_g, goal_xyz, dynamic, e):
        prof = {"min_leg_m": 0.5 if e.get("min_walk_mps", 0.0) > 0 else 0.2, "min_walk_mps": e.get("min_walk_mps", 0.0)}
        return self.planner.plan(start_g, goal_xyz, dynamic_cells=list(dynamic), profile=prof)

    def _refuse(self, reason: str) -> dict:
        self._ev("refused", reason=reason)
        return {"accepted": False, "reason": reason}

    # ------------------------------------------------------------------ confirm
    def confirm(self, plan_id: str, accept_relaxations: bool) -> dict:
        with self._lock:
            s, now = self.s, self.clock()
            if s is None or s.id != plan_id or s.state != PLANNED:
                return {"started": False, "reason": "no pending plan with that id"}
            if now >= s.expires:
                s.state, s.reason = STOPPED, "plan expired before Confirm"
                return {"started": False, "reason": s.reason}
            e = self.env()
            if e.get("min_walk_mps", 0.0) > 0 and not accept_relaxations:
                return {"started": False, "reason": "walking needs SONIC's minimum speed: accept the relaxations at Confirm"}
            why = self._revoke_reason(e, now, None)
            if why:
                return {"started": False, "reason": why}
            s.accept = bool(accept_relaxations)
            s.confirmed_at, s.state = now, RUNNING
            s.deadline = now + min(self.cfg.session_deadline_cap_s, 2.0 * s.length0_m / 0.3 + 90.0)
            s.distance_cap_m = self._dist_cap(s.length0_m)
            s.last_pose = s.anchor = s.plan_pose = tuple(e["pose"][:2])
            s.leg_idx = 0
            s.route_k = 0
            self._ev("confirmed", accept=s.accept, deadline_s=round(s.deadline - now), distance_cap_m=round(s.distance_cap_m, 1))
            err = self._next_leg(e, now)
            if err == NOLEG:
                self._end(SUCCEEDED, "already at the goal")
            elif err:
                self._end(FAILED, err)
                return {"started": False, "reason": err}
            return {"started": True, "id": s.id, "state": s.state}

    # ------------------------------------------------------------------ cancel
    def cancel(self, why: str = "cancel") -> dict:
        with self._lock:
            if self.s is None or self.s.state in TERMINAL:
                if self.s is not None and self.s.state == PLANNED:
                    pass
                return {"ok": True, "state": self.s.state if self.s else IDLE}
            if self.s.state == PLANNED:
                self.s.state, self.s.reason = STOPPED, "cancelled"
                return {"ok": True, "state": STOPPED}
            self._end(STOPPED, f"cancelled by the operator ({why})", stop=True)
            return {"ok": True, "state": STOPPED}

    # ------------------------------------------------------------------ legs
    def _next_leg(self, e, now, swap: bool = False, why: str = "") -> str:
        """Submit the next leg as its own Route from the CURRENT pose. Returns an error string or ''. swap (smooth mode only): hand the route to
        the running walk (executor.update_route); SWAP_DECLINED when it is not taken (nothing changed, the caller stops + submits)."""
        s, c = self.s, self.cfg
        t = self._t()
        if t is None:
            return "relocalisation lost"
        x, y, yaw = e["pose"]
        if c.smooth_path and e.get("min_walk_mps", 0.0) > 0:
            return self._next_route(e, now, t, swap, why)
        if swap:
            return SWAP_DECLINED
        while s.leg_idx < len(s.path) - 1:
            s.leg_idx += 1
            vtx_o = self._g2o(s.path[s.leg_idx], t)
            if math.dist((x, y), vtx_o) >= c.min_leg_m:
                break
        else:
            return NOLEG                                # no leg left: arrival is judged by the caller
        d = math.dist((x, y), vtx_o)
        s.chunked = d > c.chunk_max_m
        if s.chunked:
            k = c.chunk_max_m / d
            vtx_o = (x + (vtx_o[0] - x) * k, y + (vtx_o[1] - y) * k)
            s.leg_idx -= 1                              # the same vertex is re-targeted after this chunk
        bearing = math.atan2(vtx_o[1] - y, vtx_o[0] - x)
        if abs(_wrap(bearing - yaw)) > c.turn_first_rad:
            ok, why = self.planner.turn_clear(*self._o2g((x, y), t), c.footprint_radius_m)
            if not ok:
                return f"no room to turn here: {why}"
        res = self.gw.submit(Route((vtx_o,), "map", relax=s.accept))
        if res.state == "failed":
            return f"submit refused: {res.message}"
        s.leg_target_odom, s.leg_start_odom = vtx_o, (x, y)
        s.leg_t0, s.leg_phase, s.leg_best_rem, s.leg_best_t = now, "turn", math.inf, now
        self._ev("leg", idx=s.leg_idx, to=[round(v, 2) for v in vtx_o], dist=round(d, 2))
        return ""

    def _next_route(self, e, now, t, swap: bool = False, why: str = "") -> str:
        """SMOOTH mode: submit the rest of the planned polyline (from the CURRENT pose) as ONE continuous Route; cut only at chunk_max_m /
        route_max_points. Returns an error string, NOLEG or ''."""
        s, c = self.s, self.cfg
        x, y, yaw = e["pose"]
        pg = self._o2g((x, y), t)
        segs = range(s.route_k, len(s.path) - 1)
        if not segs:
            return NOLEG
        k = min(segs, key=lambda i: _seg_dist(pg, s.path[i], s.path[i + 1]))
        pts, cum, cut = [], 0.0, False
        prev, j = (x, y), k + 1
        while j < len(s.path):
            v = self._g2o(s.path[j], t)
            d = math.dist(prev, v)
            if not pts and d < c.min_leg_m:
                j += 1
                continue                                  # a vertex we are already at
            if cum + d > c.chunk_max_m:
                f = (c.chunk_max_m - cum) / d
                pts.append((prev[0] + (v[0] - prev[0]) * f, prev[1] + (v[1] - prev[1]) * f))
                cut, k = True, j - 1
                break
            if len(pts) >= c.route_max_points:
                cut, k = True, j - 1
                break
            pts.append(v)
            cum += d
            prev, j = v, j + 1
        if not pts:
            return NOLEG
        s.chunked = cut
        s.route_k = k
        s.leg_idx = j if cut else len(s.path) - 1
        pts = self._round_route(x, y, pts, t)
        poly = [(x, y)] + pts
        carrot, acc = pts[-1], 0.0
        for a, b in zip(poly, poly[1:]):
            d = math.dist(a, b)
            if acc + d >= c.carrot_m:
                f = (c.carrot_m - acc) / max(d, 1e-9)
                carrot = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
                break
            acc += d
        bearing = math.atan2(carrot[1] - y, carrot[0] - x)
        herr = abs(_wrap(bearing - yaw))
        if swap:                                          # the running walk takes the polyline as it is: no turn, no gate, no stop
            ok, bad = self.gw.update_route(Route(tuple(pts), "map", relax=s.accept, continuous=True), why, (x, y))
            if not ok:
                self._ev("replan_swap_declined", reason=why, why=bad, head_err=round(herr, 2))
                return SWAP_DECLINED
            s.route_odom = poly
            s.leg_target_odom, s.leg_start_odom = pts[-1], (x, y)
            s.leg_t0, s.leg_phase, s.leg_best_rem, s.leg_best_t = now, "path", math.inf, now
            self._ev("replan_swap", reason=why, pts=len(pts), to=[round(v, 2) for v in pts[-1]], dist=round(cum, 2), chunked=cut, head_err=round(herr, 2))
            return ""
        no_turn = False
        if herr > (c.start_turn_rad if c.start_turn_rad > 0.0 else c.turn_first_rad):
            ok, why_t = self.planner.turn_clear(*pg, c.footprint_radius_m)
            if not ok:
                if 0.0 < herr <= c.no_room_walk_off_rad:
                    no_turn = True                        # no room to turn in place: the executor walks the heading error off instead
                    self._ev("turn_walk_off", head_err=round(herr, 2), why=why_t)
                else:
                    return f"no room to turn here: {why_t}"
        res = self.gw.submit(Route(tuple(pts), "map", relax=s.accept, continuous=True, no_turn=no_turn))
        if res.state == "failed":
            return f"submit refused: {res.message}"
        s.route_odom = poly
        s.leg_target_odom, s.leg_start_odom = pts[-1], (x, y)
        s.leg_t0, s.leg_phase, s.leg_best_rem, s.leg_best_t = now, "turn", math.inf, now
        self._ev("route", pts=len(pts), to=[round(v, 2) for v in pts[-1]], dist=round(cum, 2), chunked=cut)
        return ""

    def _round_route(self, x, y, pts, t):
        """corner rounding of the route points (odom) before they go to the executor; never raises (a failure keeps the sharp polyline)."""
        c = self.cfg
        seg_free = getattr(self.planner, "segment_free", None)
        if c.smooth_radius_m <= 0.0 or seg_free is None or len(pts) < 2:
            return pts
        try:
            from humanoid_arc_bme.navmap.smooth import round_corners
            free = lambda a, b: bool(seg_free(self._o2g(a, t), self._o2g(b, t)))
            out = round_corners([(x, y)] + list(pts), c.smooth_radius_m, free, c.smooth_arc_step_rad, max_points=c.route_max_points)[1:]
            return out if out and len(out) <= c.route_max_points and math.dist(out[-1], pts[-1]) < 1e-6 else pts
        except Exception:
            return pts

    def _route_rem(self, pose) -> float:
        """smooth mode: path length still ahead (projection on the polyline in force + the part beyond a chunk)."""
        s = self.s
        poly = s.route_odom
        i = min(range(len(poly) - 1), key=lambda n: _seg_dist(pose, poly[n], poly[n + 1]))
        a, b = poly[i], poly[i + 1]
        L2 = max((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2, 1e-12)
        tt = max(0.0, min(1.0, ((pose[0] - a[0]) * (b[0] - a[0]) + (pose[1] - a[1]) * (b[1] - a[1])) / L2))
        proj = (a[0] + tt * (b[0] - a[0]), a[1] + tt * (b[1] - a[1]))
        rem = math.dist(pose, proj) + math.dist(proj, b) + sum(math.dist(p, q) for p, q in zip(poly[i + 1:], poly[i + 2:]))
        if s.chunked:
            rem += sum(math.dist(p, q) for p, q in zip(s.path[s.route_k + 1:], s.path[s.route_k + 2:]))
        return rem

    def _remaining(self, e, t) -> float:
        s = self.s
        x, y = e["pose"][:2]
        if self.cfg.smooth_path and len(s.route_odom) >= 2:
            return self._route_rem((x, y))
        rem = math.dist((x, y), self._g2o(s.path[min(s.leg_idx, len(s.path) - 1)], t))
        for a, b in zip(s.path[s.leg_idx:], s.path[s.leg_idx + 1:]):
            rem += math.dist(a, b)
        return rem

    def _remaining_prev_m(self, e, t) -> float:
        """Length of the plan in force that is still ahead of the robot, from the CURRENT pose (the replan starts there, so it is the
        like-for-like baseline; the old rule compared it with the TOTAL length of the plan made at the start)."""
        s = self.s
        try:
            return float(self._remaining(e, t))
        except Exception:   # noqa: BLE001 - never raise from a replan; fall back to the total (the old, stricter-or-equal baseline)
            return float(s.prev_len_m)

    # ------------------------------------------------------------------ revoke checks
    def _revoke_reason(self, e, now, s) -> str:
        if e.get("fault"):
            return f"fault: {e['fault']}"
        if not e.get("armed", False):
            return "disarmed"
        if e.get("mode", "ros") != "ros":
            return f"input mode changed to {e.get('mode')}"
        if e.get("pose") is None or not e.get("pose_healthy", False):
            return "localizer unhealthy"
        if self._t() is None:
            return "relocalisation lost"
        return ""

    # ------------------------------------------------------------------ supervisor tick
    def tick(self) -> None:
        with self._lock:
            s = self.s
            if s is None or s.state in TERMINAL:
                return
            now = self.clock()
            if s.state == PLANNED:
                if now >= s.expires:
                    s.state, s.reason = STOPPED, "plan expired"
                return
            e = self.env()
            why = self._revoke_reason(e, now, s)
            if why:
                try:
                    gmsg = str(self.gw.status().get("message", "") or "")
                except Exception:   # noqa: BLE001 - the status is only for the wording
                    gmsg = ""
                if gmsg and not gmsg.startswith(OWN_STOP_PREFIX):
                    why = gmsg if (why == "disarmed" and gmsg.startswith("disarmed")) else (why if gmsg in why else f"{why}: {gmsg}")
                self._end(STOPPED, why, stop=True)
                return
            if e.get("held", True):
                s.held_lost_since = None
            else:
                s.held_lost_since = s.held_lost_since if s.held_lost_since is not None else now
                if now - s.held_lost_since > self.cfg.hold_release_s:
                    self._end(STOPPED, "HOLD released", stop=True)
                    return
            pose = tuple(e["pose"][:2])
            self._track_walk(s, pose)
            self._observe_evidence(now, pose, e["pose"][2])
            if now > s.deadline:
                self._end(FAILED, "session deadline reached", stop=True)
                return
            if s.leg_idx >= len(s.path) - 1 and not s.chunked:
                # LIVE ARRIVAL (sim p2, 2026-11-28): the robot stood 0.2 m from the goal on its last leg and kept stepping around it until the
                # distance cap ended the task as FAILED, because arrival was only judged after a leg finished. On the last leg, being inside the
                # goal tolerance minus arrival_margin_m (the IDLE brake carries ~0.1-0.2 m) is arrival: brake and succeed.
                gx, gy = self._o2g(pose[:2], self._t())
                d_goal = math.dist((gx, gy), s.snapped)
                if d_goal <= s.tol_m - self.cfg.arrival_margin_m:
                    self._end(SUCCEEDED, f"arrived {d_goal:.2f} m from the goal (live)", stop=True)
                    return
            if s.walked_m > s.distance_cap_m:
                self._end(FAILED, f"distance cap {s.distance_cap_m:.0f} m reached", stop=True)
                return
            if s.retry_until is not None:                 # waiting to retry the same plan (a stop that was not followed by motion)
                if now < s.retry_until:
                    return
                s.retry_until = None
                s.leg_idx = 0
                s.route_k = 0
                self._ev("retry", n=s.retries, pose=[round(v, 2) for v in pose])
                err = self._next_leg(e, now)
                if err == NOLEG:
                    self._end(FAILED, "retry: no leg left")
                elif err:
                    self._end(FAILED, err, stop=True)
                return
            st = self.gw.status()
            state, msg = st.get("state"), str(st.get("message", ""))
            s.leg_phase = st.get("phase", "") or s.leg_phase
            if state == "succeeded":
                self._leg_done(e, now, msg)
                return
            if state == "failed":
                if msg.startswith(OWN_STOP_PREFIX):
                    return
                if msg.startswith("blocked"):
                    self._replan(e, now, "blocked", stop_info=self._stop_info(st))
                elif msg.startswith("timed out"):
                    self._replan(e, now, "stuck")
                else:
                    self._end(STOPPED, f"stopped from outside: {msg or 'operator stop'}")   # an operator STOP or an unknown failure never auto-resumes
                return
            if state != "running":
                self._end(STOPPED, f"executor {state}: not ours to resume")
                return
            # running: blocked / floor-missing / stuck / off-path
            reasons = tuple(st.get("reasons", ()))
            if s.leg_phase == "stop_settle":
                # the executor brakes at the leg end (zero command) and waits for the pose to settle: the robot is decelerating on purpose, so
                # this is neither a stop to replan on, nor a stuck leg (the clock restarts when the next leg starts), nor off-path
                s.blocked_since = None
                s.leg_best_t = now
                return
            guard = st.get("guard") if isinstance(st.get("guard"), dict) else {}
            if self._evidence_on_route(e, now):
                return
            av = st.get("avoid") if isinstance(st.get("avoid"), dict) else None
            sc = st.get("stage_cut") if isinstance(st.get("stage_cut"), dict) else None
            if (self.cfg.avoid_replan_s > 0.0 and s.leg_phase in ("path", "go") and st.get("safety") != "stop"
                    and ((av is not None and av.get("state") == "boxed") or (sc is not None and _isnum(sc.get("cut_s")) and sc["cut_s"] > 0.0))):
                boxed = av is not None and av.get("state") == "boxed"
                s.avoid_since = s.avoid_since if s.avoid_since is not None else now
                if now - s.avoid_since >= self.cfg.avoid_replan_s and (boxed or sc["cut_s"] >= self.cfg.avoid_replan_s):
                    s.avoid_since = None
                    cell = av.get("cell") if (boxed and av is not None) else None
                    if cell is None and sc is not None:
                        cell = sc.get("cell")
                    info = None
                    if isinstance(cell, (list, tuple)) and len(cell) >= 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in cell[:2]):
                        info = {"xy": (float(cell[0]), float(cell[1])), "frame": "odom", "n_points": None, "z": None, "source": "costmap", "guard": None}
                    if boxed:
                        self._ev("avoid_early_replan", boxed_s=av.get("boxed_s"), run=av.get("run"), cell=cell)
                        self._replan(e, now, "blocked", reasons=("avoid_boxed",), detail="local avoidance cannot clear it", stop_info=info)
                    else:
                        self._ev("stage_cut_early_replan", cut_s=sc.get("cut_s"), reason=sc.get("reason"), cell=cell)
                        self._replan(e, now, "blocked", reasons=("stage_cut:" + str(sc.get("reason")),),
                                     detail="the obstacle stage held the walk at zero", stop_info=info)
                    return
            else:
                s.avoid_since = None
            turn_only = any("turn_only" in r for r in reasons) and s.leg_phase == "turn" and guard.get("turn_allowed", True) is not False
            if st.get("safety") == "stop" and not turn_only:
                s.blocked_since = s.blocked_since if s.blocked_since is not None else now
                if now - s.blocked_since >= self.cfg.blocked_s:
                    floor = any(any(k in r for k in self.cfg.floor_reasons) for r in reasons)
                    self._replan(e, now, "floor-missing" if floor else "blocked", reasons=reasons, stop_info=self._stop_info(st))
                    return
            else:
                s.blocked_since = None
            t = self._t()
            rem = self._remaining(e, t)
            if rem < s.leg_best_rem - self.cfg.stuck_progress_m:
                s.leg_best_rem, s.leg_best_t = rem, now
            limit = self.cfg.turn_timeout_s if s.leg_phase == "turn" else self.cfg.stuck_window_s
            if now - s.leg_best_t > limit and st.get("safety") != "stop" and e.get("held", True):
                self._replan(e, now, "stuck")
                return
            if self.cfg.smooth_path and len(s.route_odom) >= 2 and s.leg_phase == "path":
                poly = s.route_odom
                if min(_seg_dist(pose, a, b) for a, b in zip(poly, poly[1:])) > self.cfg.off_path_m:
                    self._replan(e, now, "off-path")
            elif s.leg_start_odom is not None and s.leg_target_odom is not None and s.leg_phase == "go":
                lat = _lateral(pose, s.leg_start_odom, s.leg_target_odom)
                if lat > self.cfg.off_path_m:
                    self._replan(e, now, "off-path")

    def _leg_done(self, e, now, msg: str = "") -> None:
        """The executor reports SUCCEEDED only after it has braked and the pose has settled, so e["pose"] here IS the settled pose: the next leg
        starts from it (from rest, with a turn) and the goal tolerance / final-approach rule are judged on it."""
        s = self.s
        t = self._t()
        self._ev("leg_done", idx=s.leg_idx, pose=[round(v, 2) for v in e["pose"][:2]], executor=msg)
        if s.leg_idx < len(s.path) - 1 or s.chunked:
            err = self._next_leg(e, now)
            if err and err != NOLEG:
                self._end(FAILED, err, stop=True)
                return
            if not err:
                return
        gx, gy = self._o2g(e["pose"][:2], t)
        dist = math.dist((gx, gy), s.snapped)
        if dist <= s.tol_m:
            self._end(SUCCEEDED, f"arrived {dist:.2f} m from the goal")
        elif dist <= self.cfg.final_approach_max_m and not (self.cfg.smooth_path and s.route_odom):   # smooth: no final-approach hop
            self._replan(e, now, "arrival", detail=f"{dist:.2f} m off")
        else:
            self._end(FAILED, f"arrived {dist:.2f} m from the goal")

    # ------------------------------------------------------------------ replan
    def _stop_info(self, st: dict):
        """nearest_cell reported with the runner stop: {xy: [x, y], z: [lo, hi], n_points: n, frame: "odom"|"gmap"} (odom by default); None if absent."""
        guard = st.get("guard") if isinstance(st.get("guard"), dict) else None
        nc = st.get("nearest_cell") or (guard or {}).get("nearest_cell")
        if isinstance(nc, dict):
            xy = nc.get("xy")
            if xy is not None and len(xy) >= 2 and all(math.isfinite(float(v)) for v in xy[:2]):
                return {"xy": (float(xy[0]), float(xy[1])), "frame": nc.get("frame", "odom"), "n_points": nc.get("n_points"), "z": nc.get("z"),
                        "source": nc.get("source"), "guard": guard}
        if guard is not None:
            return {"xy": None, "guard": guard}
        return None

    def _stop_xy_odom(self, info, e):
        """reported cell in odom ('body' frame = a tick without an accepted pose: rotate by the pose yaw), or None."""
        if not info or info.get("xy") is None:
            return None
        x, y = info["xy"]
        if info["frame"] == "body":
            px, py, yaw = e["pose"]
            return (px + math.cos(yaw) * x - math.sin(yaw) * y, py + math.sin(yaw) * x + math.cos(yaw) * y)
        return (x, y)

    def _is_jamb(self, info, gpos) -> bool:
        """the stop is a doorway jamb inside the guard footprint: reported cell within doorway_guard_m of a narrow passage centre, source an
        obstacle sensor, z up to 1 m. The map already has that wall: no cells are added."""
        if not info or info.get("xy") is None or info.get("source") not in ("camera_obstacle", "costmap", "lidar"):
            return False
        z = info.get("z")
        if z is not None and max(z) > 1.0:
            return False
        return any(math.dist(gpos, d) <= self.cfg.doorway_guard_m for d in self.s.doorways)

    def _note_doorways(self, s, plan) -> None:
        for n in getattr(plan, "narrow", None) or []:
            try:
                s.doorways.append((float(n["centre"][0]), float(n["centre"][1])))
            except Exception:   # noqa: BLE001
                pass

    @staticmethod
    def _stop_is_live(info) -> bool:
        """False when the stop reported no LIVE evidence of an obstacle at the cell: the limiting source is the memory (stop_detail
        limiting=memory), no live source (camera_obstacle / camera_drop / costmap / lidar) has a finite distance in the guard detail, or the
        reported costmap cell holds zero points this frame. Painting a lethal disc there would wall off a place nothing currently sees
        (n1#0 / n2#1: limiting memory 0.289 with camera 0.903, n_points 0). A report without a source / guard detail (older producers)
        stays 'live' as before; the stop itself (robot halted) is never affected, only what the PLANNER is told to avoid."""
        guard = info.get("guard") if isinstance(info.get("guard"), dict) else None
        src = info.get("source") or (guard or {}).get("limiting")
        if "memory" in (info.get("source"), (guard or {}).get("limiting")) or src == "none":
            return False
        if guard is not None and isinstance(guard.get("distances"), dict):
            live = [v for k, v in guard["distances"].items() if k != "memory" and v is not None]
            if not live:
                return False
        n = info.get("n_points")
        if src == "costmap" and n is not None and n == 0:
            return False
        return True

    def _blocked_cells(self, e, now, info, t, cause, gpos) -> list:
        """The cells a runner stop adds: a disc (blocked_disc_m) around the reported cell (else around the nearest costmap cell ahead of the
        robot), at most blocked_max_cells, never inside the start footprint, never in a doorway the map passes unless the stop repeated there."""
        s, c = self.s, self.cfg
        rx, ry = self._o2g(e["pose"][:2], t)
        if info is not None and not self._stop_is_live(info):
            self._ev("blocked_cells_skipped", why="stop came from memory / no live points", source=info.get("source"))
            return []
        if info is not None and info.get("xy") is not None:
            cx, cy = info["xy"] if info["frame"] == "gmap" else self._o2g(self._stop_xy_odom(info, e), t)
            cand = [(cx + i * 0.1, cy + j * 0.1) for i in range(-4, 5) for j in range(-4, 5) if math.hypot(i * 0.1, j * 0.1) <= c.blocked_disc_m + 1e-9]
            cand.sort(key=lambda p: math.dist(p, (cx, cy)))
        elif info is None and self.dynamic_cells is not None:
            try:
                raw = [(float(a), float(b)) for a, b in self.dynamic_cells()]
            except Exception:   # noqa: BLE001 - a failed costmap copy must not crash the supervisor
                log.exception("dynamic cell copy failed")
                return []
            if not raw:
                return []
            cx, cy = min(raw, key=lambda p: math.dist(p, (rx, ry)))
            cand = sorted((p for p in raw if math.dist(p, (cx, cy)) <= c.blocked_disc_m), key=lambda p: math.dist(p, (cx, cy)))
        else:
            return []
        repeats = sum(1 for (_, x, y, k) in s.stop_hist if k == cause and math.dist((x, y), gpos) <= c.persist_radius_m)
        out = []
        limit = c.blocked_max_cells
        for p in cand:
            if math.dist(p, (rx, ry)) < c.start_footprint_m:
                continue
            if repeats < 2 and any(math.dist(p, d) <= c.doorway_guard_m for d in s.doorways):
                continue
            out.append(p)
            if len(out) >= limit:
                break
        return out

    def _plan_heading(self, start_g, gyaw, goal_xyz, dynamic, e):
        """_plan, but from a point `plan_heading_stub_m` ahead along the heading when the goal is not roughly ahead (falls back to the plain plan when the stub point
        is not plannable); the returned path always starts at `start_g`."""
        c = self.cfg
        L = c.plan_heading_stub_m
        if L <= 0.0 or gyaw is None:
            return self._plan(start_g, goal_xyz, dynamic, e)
        bearing = math.atan2(goal_xyz[1] - start_g[1], goal_xyz[0] - start_g[0])
        if abs(_wrap(bearing - gyaw)) <= c.plan_heading_min_rad or math.dist(start_g, goal_xyz[:2]) <= 2.0 * L:
            return self._plan(start_g, goal_xyz, dynamic, e)
        sp = (start_g[0] + L * math.cos(gyaw), start_g[1] + L * math.sin(gyaw))
        try:
            plan = self._plan(sp, goal_xyz, dynamic, e)
        except Exception:   # noqa: BLE001
            plan = None
        if plan is None or not plan.ok:
            return self._plan(start_g, goal_xyz, dynamic, e)
        plan.path = [tuple(start_g)] + [tuple(q) for q in plan.path]
        plan.length_m = float(plan.length_m) + L
        self._ev("plan_heading_stub", stub=[round(sp[0], 2), round(sp[1], 2)], length=round(plan.length_m, 2))
        return plan

    def _evidence_on_route(self, e, now) -> bool:
        """confirmed obstacle evidence on the route ahead -> replan now (True when it did). Never raises."""
        s, c = self.s, self.cfg
        if c.evidence_route_clear_m <= 0.0 or c.evidence_min_hits <= 0 or self.evidence is None or s.leg_phase != "path":
            return False
        poly = s.route_odom
        if len(poly) < 2 or now - s.ev_route_t < c.evidence_route_gap_s:
            return False
        try:
            t = self._t()
            x, y = e["pose"][:2]
            cum = [0.0]
            for a, b in zip(poly, poly[1:]):
                cum.append(cum[-1] + math.dist(a, b))

            def near(pt):
                best = (math.inf, 0.0)
                for i, (a, b) in enumerate(zip(poly, poly[1:])):
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    L2 = dx * dx + dy * dy
                    u = 0.0 if L2 <= 1e-12 else max(0.0, min(1.0, ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / L2))
                    d = math.hypot(pt[0] - a[0] - u * dx, pt[1] - a[1] - u * dy)
                    if d < best[0]:
                        best = (d, cum[i] + u * (cum[i + 1] - cum[i]))
                return best
            s_rob = near((x, y))[1]
            hits = []
            for q in self.evidence.confirmed(now):
                d, sq = near(self._g2o(q, t))
                if d <= c.evidence_route_clear_m and 0.0 <= sq - s_rob <= c.evidence_route_ahead_m:
                    hits.append(q)
            if len(hits) < c.evidence_route_min_cells:
                return False
            s.ev_route_t = now
            self._ev("evidence_on_route", n=len(hits), at=[round(hits[0][0], 2), round(hits[0][1], 2)])
            self._replan(e, now, "blocked", reasons=("evidence_on_route",), detail="confirmed obstacle on the route ahead")
            return True
        except Exception:   # noqa: BLE001 - an aid, never a reason to stop the task
            return False

    def _observe_evidence(self, now, pose, yaw=None) -> None:
        """feed the world-frame evidence layer from the runner's cost map (<= 5 Hz, cells near the robot, not on the map's own obstacles). Never raises."""
        c = self.cfg
        if c.evidence_min_hits <= 0 or self.dynamic_cells is None or now - self._ev_t < 0.2:
            return
        prev = getattr(self, "_ev_prev", None)
        self._ev_prev = (now, yaw)
        if prev is not None and yaw is not None and prev[1] is not None and now > prev[0]:
            rate = abs(math.atan2(math.sin(yaw - prev[1]), math.cos(yaw - prev[1]))) / (now - prev[0])
            if rate > c.evidence_max_yaw_rate:
                self._ev_t = now                                   # the cost-map cells are projected with the current pose: while the robot turns fast they smear (p73: arcs of cells 0.4 m off the box)
                return
        self._ev_t = now
        try:
            from humanoid_arc_bme.navmap.evidence import ObstacleEvidence
            if self.evidence is None:
                self.evidence = ObstacleEvidence(min_hits=c.evidence_min_hits, min_span_s=c.evidence_min_span_s, memory_s=c.evidence_memory_s)
            rg = self._o2g(pose[:2], self._t())
            near = [q for q in ((float(a), float(b)) for a, b in self.dynamic_cells())
                    if c.start_footprint_m <= math.dist(q, rg) <= c.replan_live_radius_m]
            if c.replan_live_map_margin_m > 0.0 and hasattr(self.planner, "turn_clear"):
                near = [q for q in near if bool(self.planner.turn_clear(q[0], q[1], c.replan_live_map_margin_m)[0])]
            self.evidence.observe(near, now)
        except Exception:   # noqa: BLE001 - evidence is an aid, never a reason to stop the task
            return

    def _live_cells(self, start_g) -> list:
        """Confirmed obstacle EVIDENCE (navmap/evidence.py) as extra (x, y, "live") planner cells for ONE plan. [] when the layer is off. Never raises."""
        c = self.cfg
        if c.evidence_min_hits <= 0 or self.evidence is None:
            return []
        try:
            ev = [q for q in self.evidence.confirmed(self.clock()) if math.dist(q, start_g) >= c.start_footprint_m]
        except Exception:   # noqa: BLE001
            return []
        ev.sort(key=lambda q: math.dist(q, start_g))
        return [(a, b, "live") for a, b in ev[:c.replan_live_max]]

    def _prune_blocked(self, now, rxy_g) -> None:
        s, c = self.s, self.cfg
        keep, stamps = [], []
        for cell, st in zip(s.dynamic, s.dyn_stamp):
            if cell[2] == "blocked" and st is not None and (now - st[0] > c.blocked_ttl_s or math.dist(cell[:2], rxy_g) > c.blocked_far_m):
                continue
            keep.append(cell); stamps.append(st)
        s.dynamic, s.dyn_stamp = keep, stamps

    def _replan(self, e, now, trigger: str, reasons: tuple = (), detail: str = "", stop_info=None) -> None:
        s, c = self.s, self.cfg
        swap = self._swap_ok(e, trigger)
        if not swap:
            self._stop_own(f"replan: {trigger}")

        def halt() -> None:
            """Every exit of this replan that does not hand over a new route leaves the robot stopped, as the old code did (stop first)."""
            nonlocal swap
            if swap:
                swap = False
                self._stop_own(f"replan: {trigger}")

        t0 = self._t()
        if trigger in ("blocked", "floor-missing") and t0 is not None:
            if stop_info and stop_info.get("xy") is not None:
                gpos = stop_info["xy"] if stop_info["frame"] == "gmap" else self._o2g(self._stop_xy_odom(stop_info, e), t0)
            else:
                gpos = self._o2g(e["pose"][:2], t0)
            jamb = self._is_jamb(stop_info, gpos)
            if jamb:
                detail = (detail + "; " if detail else "") + "jamb in footprint"
            cause = tuple(sorted(str(r) for r in reasons)) or trigger
            s.stop_hist = [h for h in s.stop_hist if now - h[0] <= c.persist_window_s]
            n_same = 1 + sum(1 for (_, x, y, k) in s.stop_hist if k == cause and math.dist((x, y), gpos) <= c.persist_radius_m)
            if n_same >= c.persist_stops:
                self._ev("persistent_obstacle", at=[round(gpos[0], 2), round(gpos[1], 2)], stops=n_same, cause=list(reasons))
                self._end(FAILED, f"persistent obstacle at ({gpos[0]:.2f}, {gpos[1]:.2f}): {n_same} stops within {c.persist_window_s:.0f} s", stop=True)
                return
            cause_for_cells = cause
        else:
            gpos, cause_for_cells, jamb = None, None, False
        if s.replans >= c.max_replans:
            halt()
            self._end(FAILED, f"replan cap ({c.max_replans}) reached after {trigger}")
            return
        t = self._t()
        pose_o = e["pose"]
        x, y, yaw = pose_o
        added = []
        self._prune_blocked(now, self._o2g((x, y), t))
        if trigger == "blocked" and not jamb:
            added = [(a, b, "blocked") for a, b in self._blocked_cells(e, now, stop_info, t, cause_for_cells, gpos)]
        elif trigger == "floor-missing":
            ahead, width = c.floor_missing_corridor
            gx, gy = self._o2g((x, y), t)
            gyaw = yaw + t[2]
            cs, sn = math.cos(gyaw), math.sin(gyaw)
            n_a, n_w, step = int(ahead / 0.1), int(width / 0.1), 0.1
            for i in range(1, n_a + 1):
                for j in range(-(n_w // 2), n_w // 2 + 1):
                    added.append((gx + cs * i * step - sn * j * step, gy + sn * i * step + cs * j * step, "drop"))
        if gpos is not None:
            s.stop_hist.append((now, gpos[0], gpos[1], cause_for_cells))
        moved = math.dist((x, y), s.plan_pose) if s.plan_pose is not None else math.inf
        s.dynamic.extend(added)
        s.dyn_stamp.extend([(now,)] * len(added))
        start_g = self._o2g((x, y), t)
        live = self._live_cells(start_g)
        if live:
            hits = {self.evidence._key(a, b): self.evidence.d.get(self.evidence._key(a, b), [0])[0] for a, b, _ in live[:120]} if self.evidence else {}
            self._ev("replan_live_cells", n=len(live), trigger=trigger, pose=[round(start_g[0], 2), round(start_g[1], 2)],
                     cells=[[round(a, 2), round(b, 2), hits.get(self.evidence._key(a, b), 0)] for a, b, _ in live[:120]])
        gyaw = yaw + t[2]
        plan = self._plan_heading(start_g, gyaw, s.goal, list(s.dynamic) + live, e)
        if not plan.ok and added and moved < c.moved_min_m:
            # a stop without motion must not close the way (a doorway): drop what this stop added and plan on the map again
            n = len(added)
            del s.dynamic[-n:], s.dyn_stamp[-n:]
            self._ev("blocked_cells_dropped", n=n, why=plan.reason)
            added = []
            plan = self._plan_heading(start_g, gyaw, s.goal, list(s.dynamic) + live, e)
        rec = dict(trigger=trigger, detail=detail, pose=[round(x, 2), round(y, 2)], old_len=round(s.prev_len_m, 2), added_cells=len(added),
                   n=s.replans + 1, reasons=list(reasons), guard=(stop_info or {}).get("guard"), jamb=bool(jamb))
        if not plan.ok:
            halt()
            self._ev("replan_failed", why=plan.reason, **rec)
            self._end(FAILED, f"no path after {trigger}: {plan.reason}")
            return
        if math.dist(plan.path[-1][:2], s.snapped) > c.goal_move_max_m:
            halt()
            self._ev("replan_failed", why="goal moved", **rec)
            self._end(FAILED, "replan would move the goal")
            return
        new_len = float(plan.length_m)
        rem_prev = min(float(s.prev_len_m), self._remaining_prev_m(e, t)) if t is not None else float(s.prev_len_m)
        # Progress rule (2026-11-28 nav review: 3.73 vs 3.27, 4.23 vs 3.19: ANY detour failed against the previous TOTAL length). Baseline =
        # what is left of the previous plan from here. A replan that painted a real obstacle (or follows an off-path drift) is a detour:
        # allowed up to detour_max_m longer than that. A replan with nothing new on the map (a memory-only stop, a stuck retry, the same
        # path again) must still be shorter by progress_min_m, else it is the same loop. max_replans / distance caps / persistent-stop stay.
        near_door = gpos is not None and any(math.dist(gpos, d) <= c.doorway_guard_m for d in s.doorways)
        mem_only = trigger == "blocked" and stop_info is not None and not self._stop_is_live(stop_info)
        # jamb / near_door: a stop in a doorway the map passes - nothing is painted there, the same route through it is expected
        detour = bool(added) or trigger == "off-path" or jamb or near_door
        by_evidence = "evidence_on_route" in tuple(reasons)
        limit = rem_prev + (c.evidence_detour_max_m if by_evidence else c.detour_max_m) if (detour or by_evidence) else rem_prev - c.progress_min_m
        if new_len > limit and trigger != "arrival":
            if (moved < c.moved_min_m or mem_only) and s.retries < c.max_retries:      # a memory-only stop: wait (the memory may release), then retry
                halt()
                s.retries += 1
                s.retry_until = now + c.retry_wait_s
                self._ev("replan_retry_wait", new_len=round(new_len, 2), moved=round(moved, 2), **rec)
                return
            halt()
            self._ev("replan_failed", why="no progress", new_len=round(new_len, 2), remaining_prev=round(rem_prev, 2), **rec)
            self._end(FAILED, f"no progress (replan {new_len:.2f} m vs {rem_prev:.2f} m left of the previous plan, {s.prev_len_m:.2f} m total)")
            return
        s.replans += 1
        s.retries, s.retry_until = 0, None
        s.plan_pose = (x, y)
        self._note_doorways(s, plan)
        s.path = [tuple(p[:2]) for p in plan.path]
        s.prev_len_m = new_len
        s.leg_idx = 0
        s.route_k = 0
        s.blocked_since = None
        s.avoid_since = None
        self._ev("replan", new_len=round(new_len, 2), permit="fresh (minted by the executor on submit)", **rec)
        err = self._next_leg(e, now, swap=True, why=trigger) if swap else self._next_leg(e, now)
        if err == SWAP_DECLINED:
            halt()
            err = self._next_leg(e, now)
        if err == NOLEG:
            halt()
            ok = math.dist(self._o2g(e["pose"][:2], t), s.snapped) <= s.tol_m
            self._end(SUCCEEDED if ok else FAILED, "replanned path has no leg left")
        elif err:
            self._end(FAILED, err, stop=True)

    def _swap_ok(self, e, trigger: str) -> bool:
        """May this replan hand its route to the running walk instead of stop + submit? Only with seamless_replan, the smooth path, a gateway that
        can swap, the path phase, and the executor's own say-so (walking, not turning, not gated). Never for the arrival replan."""
        c, s = self.cfg, self.s
        if not (c.seamless_replan and c.smooth_path and e.get("min_walk_mps", 0.0) > 0 and trigger not in ("arrival", "floor-missing") and s.leg_phase == "path"):
            return False
        fn, can = getattr(self.gw, "update_route", None), getattr(self.gw, "can_swap_route", None)
        if fn is None or can is None:
            return False
        try:
            return can() == ""
        except Exception:   # noqa: BLE001 - never raise from a replan: the old stop + submit stays available
            return False

    # ------------------------------------------------------------------ own stop / end
    def _stop_own(self, why: str) -> None:
        self._own_stop = True
        try:
            self.gw.stop(OWN_STOP_PREFIX + " " + why)
        finally:
            self._own_stop = False

    def _end(self, state: str, reason: str, stop: bool = False) -> None:
        s = self.s
        if stop:
            self._stop_own(reason)
        s.state, s.reason = state, reason
        self._ev("end", state=state, reason=reason, walked=round(s.walked_m, 2), raw_path=round(s.raw_path_m, 2), replans=s.replans)

    # ------------------------------------------------------------------ views
    def status(self) -> dict:
        with self._lock:
            s = self.s
            out: dict[str, Any] = {"state": s.state if s else IDLE, "map": self.planner.map_status(), "events": list(self.events)[-20:]}
            if s is not None:
                out.update({"id": s.id, "goal": list(s.goal), "path": [list(p) for p in s.path], "reason": s.reason, "replans": s.replans,
                            "walked_m": round(s.walked_m, 2), "raw_path_m": round(s.raw_path_m, 2), "leg": s.leg_idx, "legs": len(s.path) - 1, "phase": s.leg_phase,
                            "unseen_frac": round(s.unseen_frac, 3), "profile": s.profile, "tolerance_m": s.tol_m,
                            "limits": {"max_replans": self.cfg.max_replans, "distance_cap_m": round(s.distance_cap_m, 1),
                                       "deadline_in_s": None if s.deadline is None else round(max(0.0, s.deadline - self.clock()), 1)}})
            return out

    # ------------------------------------------------------------------ thread
    def start(self, hz: float = 10.0) -> None:
        if self._thread is not None:
            return
        self._run = True

        def loop():
            while self._run:
                try:
                    self.tick()
                except Exception:   # noqa: BLE001 - fail closed: end the session and stop
                    log.exception("goal service tick failed")
                    try:
                        with self._lock:
                            if self.s is not None and self.s.state == RUNNING:
                                self._end(FAILED, "internal error", stop=True)
                    except Exception:   # noqa: BLE001
                        log.exception("stop after tick failure failed")
                time.sleep(1.0 / hz)

        self._thread = threading.Thread(target=loop, name="navmap-goal", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._run = False


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _seg_dist(p, a, b) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _lateral(p, a, b) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy)
    if n < 1e-6:
        return 0.0
    return abs(-(p[0] - a[0]) * dy / n + (p[1] - a[1]) * dx / n)
