"""TaskExecutor: one typed operator command in, base velocity and arm targets out, tick by tick.

    Move / Turn   body servo to a goal fixed in the map frame at submission (DLIO / localizer pose)
    Pick          resolve the named object in the CURRENT scene -> turn toward it and walk to a stand-off ->
                  stand still -> choose a grasp -> ArmPickPlace (pick skill on the skill contract)
    Place         ArmPickPlace (place skill) at a point in front / left / right of the body, then the arm returns to rest
    OpenDoor      the door skill (skills/door.py) on the operator's door task: handle from the newest depth frame, plan, walk, grasp,
                  pull or push, release, retreat; only with a DoorRunner configured. Its own aborts end in its safe fallback (hand
                  open, arm back to SONIC's default); STOP opens the hand and holds the arm where it is
    Fetch         "bring me the red mug": remember where the operator stands (P0); search (turn in steps, closed loop on the measured
                  yaw, one dwell per heading, k-of-n confirmation in the object memory) unless the object is already known; then the
                  Pick path (walk to a stand-off, grasp); walk back to handover_standoff_m short of P0 facing it; hold the object out
                  (hand closed) until the operator pulls it (contact hook) or says Release; open, wait, arm home. Every phase has a
                  timeout and a failure code (fail_code); the object is never released on a timeout
    Release       the operator takes the object offered at the hand-over (also after a "no one took it" ended the Fetch)
    Stop          always accepted, cancels everything, base zero; a held object stays held
    Status        describes what is visible; changes nothing

The executor only OUTPUTS a desired base command: the pipeline runner tightens it (obstacle caps, stops) and S1 clamps it.
Rules that keep it safe by construction: the base never reverses (no rear sensor) and a lateral goal is reached by turning
toward it; a command is refused while another runs (say stop first); a missing pose, a safety stop that lasts, a lost
target or a failed skill ends the command as FAILED with a reason and leaves the base at zero; the arm holds its last
targets on any failure (opening the hand would drop a held object).
"""

from __future__ import annotations

import dataclasses
import functools
import math
import uuid
import traceback
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from humanoid_arc_bme.onboard.command.resolve import matching, resolve_pick, summarize
from humanoid_arc_bme.onboard.command.types import (ROUTE_MAX_LENGTH_M, Command, Fetch, Move, OpenDoor, Pick, Place, Reject, Release, Route, Status,
                                                    Stop, Turn)
from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS
from humanoid_arc_bme.onboard.perception.object_memory import MemoryConfig, ObjectMemory
from humanoid_arc_bme.onboard.pipeline.interfaces import GraspCandidate, Pose
from humanoid_arc_bme.onboard.task.arm_task import ArmPickPlace, ArmTargets
from humanoid_arc_bme.onboard.task.motion import ServoLimits, Slew, go_to_point, turn_to, wrap
from humanoid_arc_bme.onboard.validation import is_num

# Longest a single phase may take before the command fails with a reason (the arm phases have their own skill timeouts).
# "search": one heading (wait to stand still + dwell); the whole sweep is bounded by search_timeout_s, the hand-over wait by handover_timeout_s.
PHASE_TIMEOUT_S = {"stop_settle": 10.0, "turn": 60.0, "go": 240.0, "path": 400.0, "approach": 240.0, "settle": 20.0, "plan": 15.0,
                   "search": 30.0, "present": 30.0, "release": 30.0, "rest": 30.0}
WALKING_COMMANDS = ("Move", "Pick", "Route", "Fetch")      # the commands that walk the base with the pick / servo machinery
# Fetch stage shown to the operator (TaskStatus.phase) for each internal phase; "turn" and "go" depend on the leg (search turn or the way back).
FETCH_STAGE = {"search": "searching", "approach": "going", "settle": "picking", "plan": "picking", "grasp": "picking", "grasp_obj": "picking",
               "return": "returning", "backoff": "returning", "present": "handing over", "handover": "handing over", "release": "handing over",
               "open_wait": "handing over", "rest": "arm home", "home": "arm home"}
IDLE, RUNNING, SUCCEEDED, FAILED = "idle", "running", "succeeded", "failed"
ZERO = (0.0, 0.0, 0.0)
ZERO_CMD = ZERO


@functools.lru_cache(maxsize=1)
def _vocabulary():
    from humanoid_arc_bme.onboard.command.vocabulary import load_vocabulary

    return load_vocabulary()


def grasp_spec(label: str, pos: tuple):
    """pick_object's ObjectSpec for a vocabulary object at `pos` (its nominal shape and size from config/vocabulary.yaml), None if unknown."""
    from humanoid_arc_bme.onboard.skills.pick_object import ObjectSpec

    v = _vocabulary().objects.get(label)
    if v is None:
        return None
    if v.shape == "cylinder":
        return ObjectSpec("cylinder", pos, radius_m=float(v.radius_m), height_m=float(v.height_m))
    return ObjectSpec("box", pos, size_m=tuple(float(x) for x in v.size_m))


@dataclass(frozen=True)
class ExecutorConfig:
    servo: ServoLimits = field(default_factory=ServoLimits)
    # Where the object's centre must stand in the body frame before the arm starts: inside the arm's measured reachable
    # workspace (IK sweep of the URDF: at pelvis height the tool reaches ~0.30 m ahead, y 0..0.30 on the arm's side). The
    # y sign follows the arm side. UNVERIFIED on the robot: a crouch (GR00T height command) would extend the reach.
    reach_x_m: float = 0.25
    reach_y_m: float = 0.05
    max_lateral_m: float = 0.12         # docking: sideways error above this at the final spot fails the pick
    dock_entry_m: float = 0.6           # docking: square up this far before the final spot, in free space, then drive straight in
    reach_tol_m: float = 0.04
    reach_z_range: tuple = (-0.10, 0.12)  # object centre height relative to the pelvis that a standing pick can reach
    object_radius_m: float = 0.04       # the camera sees the near surface; the grasp point is this much deeper
    still_s: float = 0.6                # base must stand still this long before the arm moves
    still_speed_mps: float = 0.03
    grasp_wait_s: float = 2.0           # wait this long for grasp candidates, then use the geometric default
    lost_target_s: float = 4.0          # approach: object unseen this long -> failed
    blocked_s: float = 10.0             # runner stop this long -> failed
    no_pose_s: float = 2.0
    match_radius_m: float = 0.15        # re-detections within this of the target's predicted position are "the same object"
    place_side_step_m: float = 0.11     # "left" / "right" shift the place point this far sideways from the pick spot (inside the arm's reach)
    max_standoff_walk_m: float = 3.0
    palm_to_pinch_m: float = 0.06       # grasp candidate (hand base) -> pinch point along the approach axis (HandSpec.palm_standoff)
    grasp_gate_m: float = 0.08          # a candidate whose pinch point is farther than this from the object centre is ignored
    pelvis_height_m: float = 0.78       # pelvis above the ground while standing (UNMEASURED): perception is ground-referenced, the arm pelvis-referenced
    # Gait floor for SONIC (it steps in place below ~0.3 m/s). 0 = off (vendor controller, the old behaviour). When > 0 a Move walks at
    # 0 or >= this speed, computed HERE (the stack, the guard and the stop logic see the speed really sent; keep the controller's own
    # min_walk_speed at 0), stops `stop_lead_m` before the goal (stopping distance at the floor), and needs an operator-confirmed nav
    # permit because the global S1 cap (0.2 m/s) is below it.
    min_walk_mps: float = 0.0
    stop_lead_m: float = 0.12
    # Arrival under SONIC (Isaac gait test gait_a, 2026-11-27: IDLE at once stops in 1.0-1.3 s / 13-28 cm, a speed-0 or ramped command takes
    # 2.0-2.4 s / 20-72 cm). "idle": at the arrival point the command goes to zero AT ONCE (TaskOutput.brake -> runtime.brake(): the ramp
    # is reset, the planner adapter sends IDLE next tick). "ramp": the runtime's deceleration ramp (the old behaviour).
    arrival_brake: str = "idle"
    # Stop lead by walking speed for IDLE braking: (speed m/s, distance m), linear in between, clamped at the ends. Defaults = the Isaac
    # gait_a N=1 numbers (0.30 -> 0.13, 0.40 -> 0.14, 0.50 -> 0.28); overwrite with the real robot's A3 test (stopwatch and tape).
    # Empty = stop_lead_m for every speed.
    stop_lead_table: tuple = ((0.30, 0.084), (0.40, 0.131), (0.50, 0.187))   # Isaac gait_summary medians (N=3), IDLE braking
    # Actual / commanded walking speed under SONIC (gait_summary: 0.3 -> 0.23, 0.4 -> 0.31-0.38, 0.5 -> 0.42-0.46): ETAs and deadlines use it
    speed_gain_table: tuple = ((0.30, 0.77), (0.40, 0.85), (0.50, 0.92))
    # Closed-loop in-place turn on the LOCALIZER heading (gait_summary: open-loop turns end 9-21 deg short, the last degrees creep, the yaw
    # is not held at rest): done within turn_tol_rad; within turn_creep_tol_rad and no progress (< 1 deg) for turn_creep_s it is
    # accepted (creep); a turn that does not converge in turn_timeout_s fails. Before each walking leg the heading is re-checked and a
    # turn is inserted when it is off by more than leg_heading_tol_rad.
    turn_tol_rad: float = 0.087
    turn_creep_tol_rad: float = 0.175
    turn_creep_s: float = 1.5
    # 2026-11-29 (sim p10/p13): SONIC's facing reference leads the robot by up to ~0.35 rad during a 0.3 rad/s turn and the pose estimate lags, so a turn
    # that stops at turn_tol_rad overshoots another 15-27 deg while the robot stands, and the walk starts with a large heading error. The turn ends
    # this early: turn_tol_rad + min(turn_anticipate_max_rad, turn_anticipate_s * |wz|). 0 = off (the old stop at turn_tol_rad)
    turn_anticipate_s: float = 0.0
    turn_anticipate_max_rad: float = 0.35
    turn_timeout_s: float = 20.0
    leg_heading_tol_rad: float = 0.15
    # Feed-forward on the floored line-following heading (rad, + = left): SONIC drifts ~4 deg to the RIGHT at 0.4 m/s in Isaac; the real
    # robot's A6 test sets it. 0 = off.
    heading_bias_rad: float = 0.0
    # Optional slow final segment: the last slow_segment_m of a floored leg at slow_segment_mps (< min_walk_mps). 0 = off (default:
    # SONIC's actual speed at 0.2 m/s is about half the command, at 0.15 / 0.10 it steps in place).
    slow_segment_mps: float = 0.0
    slow_segment_m: float = 0.30
    # After the last leg the task reports SUCCEEDED only once the robot has settled: smoothed pose speed below settle_speed_mps for settle_s
    # (or after settle_timeout_s, reported). The goal service then judges the arrival on the settled pose.
    settle_speed_mps: float = 0.05
    settle_s: float = 1.0
    settle_timeout_s: float = 3.0
    # Which arm skill a Pick / Place uses: "arm_task" (task/arm_task.py, the old path, default) or "pick_object" (skills/pick_object.py:
    # palm-first side grasp of a cup/bottle/can, two-hand box lift, reach headroom, carry with grip checks, place, same abort pattern).
    pick_skill: str = "arm_task"
    gap_max_offset_m: float = 0.30      # doorway centring: only gaps whose centre is within this of the body axis (else: not our doorway)
    gap_max_bias_rad: float = 0.25      # heading bias toward the gap centre at most this
    gap_lookahead_m: float = 0.8
    line_lookahead_m: float = 0.6       # floored Moves: cross-track lookahead of the line-following heading law (0.4 until 2026-11-28)
    # Cap on the cross-track part of the heading reference. Sim p1 (2026-11-28): with lookahead 0.4 a cross-track of only 0.15 m gave atan(0.15/0.4)
    # = 0.36 rad > turn_first_rad (0.35), so the robot STOPPED AND TURNED IN PLACE (vx 0, wz +-0.3) every time it was 15 cm off the line, again and
    # again, instead of walking back onto it. With the cap the line term alone can never trigger a turn; only a real heading error does.
    line_ct_max_rad: float = 0.25
    line_ki: float = 1.0                # rad / (m s): integral of the cross-track error (SONIC's steady sideways drift)
    line_int_max_rad: float = 0.35
    # R27 (SONIC click-to-go): the Route/Move 'turn' phase. With the gait floor on, an in-place turn commands at least this yaw rate (the
    # old 0.05 rad/s deadband floor is a "tiny command" to SONIC; SONIC turned fine at 0.3 rad/s in the nav scenarios). 0 = old behaviour.
    min_turn_wz: float = 0.0
    # SETTLE GATE after a turn (2026-11-28 command audit: a walk started while the IMU still turned at 1-4 rad/s, the walk then fell apart).
    # A floored leg starts only after the IMU yaw rate (TaskObservation.yaw_rate; without it the localizer yaw difference) stayed below
    # settle_gate_yaw_rate rad/s for settle_gate_hold_s AND the heading error to the leg heading is within settle_gate_heading_tol_rad.
    # Bounded by settle_gate_timeout_s: then the task FAILS with the reason (it never walks on silently). settle_gate_hold_s 0 = off.
    settle_gate_hold_s: float = 0.5
    settle_gate_yaw_rate: float = 0.2
    settle_gate_heading_tol_rad: float = 0.175
    settle_gate_timeout_s: float = 6.0
    # MINIMUM WALK HOLD (same audit): for walk_hold_s after a floored leg started walking, the leg does not switch to a turn in place (a
    # SOFT cause: a heading error above servo.turn_first_rad mid-leg); it keeps walking with the yaw command. A heading error above
    # walk_hold_hard_err_rad is a HARD cause: turn at once. Arrival, stop / cancel, blocked and every operator cause are never held.
    walk_hold_s: float = 1.5
    walk_hold_hard_err_rad: float = 0.8
    # SMOOTH PATH FOLLOWING (Route(continuous=True), floored walking only; the nav service submits the whole planned polyline once). Pure
    # pursuit: the carrot is the point path_lookahead_m ahead of the robot's projection on the polyline (clamped to the end). The base is
    # commanded toward the carrot at min_walk_mps; corners are rounded by the lookahead, no brake / settle / turn at a waypoint.
    path_lookahead_m: float = 0.7
    path_start_turn_rad: float = 0.5     # only an initial heading error to the first carrot above this is turned in place first
    path_resume_err_rad: float = 0.45    # after a HARD in-place turn (> walk_hold_hard_err_rad) walking resumes below this (+ settle gate)
    path_final_hold_m: float = 0.4       # within this of the end the steering is frozen on the last segment (no swinging around the goal)
    # SONIC takes a movement direction independent of facing: command (vx, vy) toward the carrot (body frame, vx > 0 always: lateral only
    # together with forward), turn the body toward the travel direction via wz. The obstacle guard corridor is along body x, so the command
    # direction is clamped to +-path_diag_max_rad of the body axis; beyond that the body turns (wz) while still walking, above
    # walk_hold_hard_err_rad in place.
    path_hard_dir_err_rad: float = 1.3   # backstop: the heading error to the carrot itself above this turns in place too (see path_face)
    path_diagonal: bool = True
    path_diag_max_rad: float = 0.2       # ~11 deg (user 2026-11-30: forward + yaw, only a SMALL angle between walk direction and facing; was 0.61 = 35 deg)
    # WIDER DIAGONAL (2026-11-29, EVIDENCE.md item 2; default = off). The diagonal limit is a function of the walk state, not a constant: it is
    # path_diag_max_rad, and rises (ramped at path_diag_wide_rate rad/s, falls at twice that) up to path_diag_wide_rad ONLY while the walk is
    # established (a translation was commanded for >= path_diag_wide_after_s without a break) AND the yaw-rate command is small
    # (|wz| <= path_diag_wide_wz), so a big lateral share is never stacked on a big yaw rate or on the first steps after a start. Never above what
    # the permit's vy envelope allows at the walking speed (asin(vy_max / speed)). NOT verified on the real robot: gantry test first.
    path_diag_wide_rad: float = 0.2      # = path_diag_max_rad: off (user 2026-11-30 set both to 0.2, c360536; this default had stayed 0.61 = wide diagonal ON)
    path_diag_wide_after_s: float = 1.0
    path_diag_wide_wz: float = 0.2
    path_diag_wide_rate: float = 0.5
    # Initial heading error above which a continuous route turns IN PLACE before walking. None = path_start_turn_rad (old). A larger value (sim 1.2)
    # walks the error off with the diagonal + wz instead (never above path_hard_dir_err_rad - 0.1, where the walk itself would turn in place).
    path_start_turn_rad_wide: float | None = None
    # SEAMLESS ROUTE SWAP (update_route): a new polyline replaces the running one without stop / brake / gate when the robot is walking the path
    # (not turning, not gated), the heading error to the new carrot is at most path_swap_max_err_rad, and the new route's first point is within
    # path_swap_max_dist_m of the robot. Otherwise update_route declines and the goal service does the old stop + submit.
    path_swap_max_err_rad: float = 0.8
    path_swap_max_dist_m: float = 0.5
    path_gate_skip_s: float = 0.0        # 2026-11-29: > 0 (sim 1.0): a new route submitted within this long of a translation command (a replan while walking) starts
                                         # without the settle gate, so the walk is not interrupted; 0 = always gate (old). A standing start is always gated
    path_k_yaw: float = 0.0              # 2026-11-29: heading gain (1/s) of the path walk; 0 = servo.k_yaw (1.5). sim p18 command logs: with 1.5 the yaw/vy command swept
                                         # +0.3 <-> -0.3 every ~1.5 s (a limit cycle: SONIC's facing response lags ~1 s) and the tilt peaks (20-29 deg) sat at its ends
    path_hard_turn: bool = True          # 2026-11-29: False = NEVER stop for a large heading error mid-route (keep walking, wz at its cap, the diagonal
                                         # walk covers up to path_diag_max_rad); sim p19: each hard turn + the settle gate afterwards stood the robot still for
                                         # up to 6 s while it kept lurching. The start turn (path_start_turn_rad) is unchanged
    path_vy_max_mps: float = 0.3         # permit vy envelope for the path walk (capped by the walk profile / HARD_BASE_MAX); 0 = no lateral
    # LOCAL AVOIDANCE (nav/local_avoid.py; default OFF): the path walk steers around occupied cost-map cells ahead (heading bias + the
    # diagonal vy, bounded) BEFORE the obstacle stage's stop distance; SONIC cannot walk slower than 0.3 m/s, so this is steering only.
    # Needs TaskObservation.cells (the stack passes them when enabled). Never commands a stop; the hard stops are untouched.
    avoid_enabled: bool = False
    avoid_lookahead_m: float = 2.0
    avoid_half_width_m: float = 0.40
    avoid_max_bias_rad: float = 0.6
    avoid_rate_rps: float = 0.8
    avoid_release_rps: float = 0.4
    avoid_hold_s: float = 1.5
    avoid_confirm_s: float = 0.3     # (v2: was 0.15) a cell must be seen this long before a side is latched
    avoid_clear_lateral_m: float = 0.52   # v2: body centre keeps this from the obstacle edge (body half width 0.27 + margin 0.25)
    avoid_pass_margin_m: float = 0.30     # v2: the obstacle counts as passed when this far behind the body centre
    avoid_release_s: float = 0.4          # v2: the side latch is released this long after nothing is left to pass
    avoid_stop_margin_m: float = 0.35     # v2: the sideways shift is planned over (distance to the obstacle - this)
    avoid_view_half_y_m: float = 1.5      # v2: half width of the cell view; a cluster reaching its edge counts as blocked on that side
    avoid_gap_ahead_m: float = 1.0        # free width beside a side is measured over the cluster plus this much beyond it (AvoidConfig.gap_ahead_m)
    avoid_yaw_share: float = 0.5     # the body yaws by this share of the bias; the rest is walked as the diagonal (vy). A full-bias yaw plus the path's
                                     # own heading error would exceed walk_hold_hard_err_rad and stop the walk for an in-place turn
    # No-motion watchdog (R27): a turn/go command nonzero for this long while the localizer pose moved < no_motion_m and turned
    # < no_motion_rad fails the task with the reason (guard output included). 0 = off.
    no_motion_s: float = 6.0
    no_motion_m: float = 0.05
    no_motion_rad: float = 0.08
    # While the obstacle stage cuts the walk to zero for an obstacle (note_stage), the no-motion deadline is no_motion_s + this, so the goal service's
    # early replan (nav avoid_replan_s) fires first. 0 = off (current behaviour). The watchdog still fires for a robot that stands still for other reasons.
    no_motion_stage_cut_extra_s: float = 0.0
    # FETCH. Search: turn in place in steps of search_step_deg until search_total_deg are covered, dwell still at every heading.
    search_step_deg: float = 40.0         # the head camera sees ~69 deg: 40 deg leaves ~30 deg of overlap between two headings
    search_total_deg: float = 360.0
    search_dwell_s: float = 1.0           # still at each heading: 5 perception frames at 5 Hz, enough for 3 of 5 (memory.k / memory.n)
    search_timeout_s: float = 300.0       # the whole sweep: 9 headings, each turn takes ~12 s when only 25% of the yaw command is delivered
    # Hand-over: stop handover_standoff_m short of the operator (P0) on the way back, facing P0; hold the object out at handover_tool_m.
    # Back-off after the pick (operator decision 2026-12-11): docked, the pelvis is 0.11-0.17 m from the table and the guard refuses an in-place
    # turn with anything within turn_clearance_m (0.45), so the return starts with a straight walk back of fetch_backoff_m (>= 0.45 - 0.11),
    # along the path the robot just came in on. Reverse is allowed by the runner only under the rear exemption: a fresh lidar costmap with a
    # clear rear corridor (skill_exemption.py); otherwise it stays stopped (reverse_unsensed / rear_blocked) and the leg fails with the reason.
    fetch_backoff_m: float = 0.40
    held_mask_margin_m: float = 0.03     # own-body mask of the held object: grown by this (wrist turns after the grasp, size spread)
    fetch_backoff_mps: float = 0.30       # SONIC's gait floor (min_walk_mps); the runner caps it at the exemption's rear_speed_max
    fetch_backoff_timeout_s: float = 8.0
    handover_standoff_m: float = 0.6      # arm reach (~0.3 m) + room for the operator's hand, and the operator keeps a person-sized gap
    handover_tool_m: tuple = (0.32, 0.18, 0.20)   # wrist, pelvis frame: ahead, sideways toward the holding arm, above the pelvis (chest height); IK-reachable
    handover_timeout_s: float = 60.0      # then FAILED "no one took it", the object stays held
    handover_open_s: float = 1.0          # after the hand opened: wait before the arm moves away, so the fingers are clear of the object
    arm_still_rad: float = 0.002          # arm joint targets that change by less than this per tick count as settled (IK noise is ~1e-4)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    pick_arm_error_m: float = 0.08     # pick_object aborts when the arm stays this far off for 1 s (PickConfig.ik_err_abort_m)
    pick_reach_tol_m: float = 0.03     # pick_object: the hand counts as at a pose within this (PickConfig.reach_tol_m)
    pick_max_radius_m: float = 0.045   # pick_object refuses wider cylinders (one hand): PickConfig.max_radius_m (sim overlay only relaxes it, for a bowl under the grasp assist)
    pick_align_tol_m: float = 0.01     # pick_object closes only with the hand this close to the grasp pose (PickConfig.close_align_tol_m)
    pick_table_lift: bool = False      # pick_object: lift the hand past the table edge before reaching (and back the same way)
    pick_plan_in_thread: bool = True
    pick_grasp_style: str = "top"              # pick_object: "top" (validated under SONIC in Isaac 2026-12-11) | "side". The stand-off comes
                                               # from pick_object.STANCE_M for the style, the object's shape and size from config/vocabulary.yaml
    pick_waist_pitch_tracked: bool = False     # SONIC holds the waist pitch itself (PickConfig.waist_pitch_tracked); True for a controller that tracks it

    def __post_init__(self):
        if not is_num(self.min_walk_mps) or self.min_walk_mps < 0 or not is_num(self.stop_lead_m) or self.stop_lead_m <= 0:
            raise ValueError("min_walk_mps must be >= 0 and stop_lead_m > 0")
        if self.arrival_brake not in ("idle", "ramp"):
            raise ValueError("arrival_brake: idle | ramp")
        tab = tuple(tuple(float(v) for v in row) for row in self.stop_lead_table)
        if any(len(r) != 2 or not (r[0] > 0 and 0 <= r[1] <= 1.0) for r in tab) or list(tab) != sorted(tab):
            raise ValueError("stop_lead_table: ((speed > 0, lead 0..1 m), ...) sorted by speed")
        object.__setattr__(self, "stop_lead_table", tab)
        gt = tuple(tuple(float(v) for v in row) for row in self.speed_gain_table)
        if any(len(r) != 2 or not (r[0] > 0 and 0 < r[1] <= 1.5) for r in gt) or list(gt) != sorted(gt):
            raise ValueError("speed_gain_table: ((speed > 0, gain 0..1.5], ...) sorted by speed")
        object.__setattr__(self, "speed_gain_table", gt)
        if not (all(is_num(v) for v in (self.path_diag_wide_rad, self.path_diag_wide_after_s, self.path_diag_wide_wz, self.path_diag_wide_rate,
                                         self.path_swap_max_err_rad, self.path_swap_max_dist_m, self.path_diag_max_rad))
                and 0.0 < self.path_diag_max_rad <= self.path_diag_wide_rad <= 1.0 and 0.0 <= self.path_diag_wide_after_s <= 10.0
                and 0.0 <= self.path_diag_wide_wz <= 0.5 and 0.05 <= self.path_diag_wide_rate <= 2.0
                and 0.0 < self.path_swap_max_err_rad <= self.path_hard_dir_err_rad and 0.0 < self.path_swap_max_dist_m <= 3.0):
            raise ValueError("path_diag_max_rad <= path_diag_wide_rad <= 1.0, path_diag_wide_after_s 0..10, path_diag_wide_wz 0..0.5, "
                             "path_diag_wide_rate 0.05..2, path_swap_max_err_rad (0, path_hard_dir_err_rad], path_swap_max_dist_m (0, 3]")
        if self.path_start_turn_rad_wide is not None and not (is_num(self.path_start_turn_rad_wide)
                                                              and self.path_start_turn_rad <= self.path_start_turn_rad_wide <= 1.5):
            raise ValueError("path_start_turn_rad_wide: None or path_start_turn_rad .. 1.5")
        if not (is_num(self.path_gate_skip_s) and 0.0 <= self.path_gate_skip_s <= 5.0):
            raise ValueError("path_gate_skip_s 0..5")
        if not (is_num(self.path_k_yaw) and 0.0 <= self.path_k_yaw <= 5.0):
            raise ValueError("path_k_yaw 0..5")
        if not (is_num(self.turn_anticipate_s) and 0.0 <= self.turn_anticipate_s <= 3.0 and is_num(self.turn_anticipate_max_rad) and 0.0 <= self.turn_anticipate_max_rad <= 0.6):
            raise ValueError("turn_anticipate_s 0..3, turn_anticipate_max_rad 0..0.6")
        if not (0 < self.turn_tol_rad <= self.turn_creep_tol_rad and self.turn_timeout_s > 0 and self.leg_heading_tol_rad > 0):
            raise ValueError("turn_tol_rad <= turn_creep_tol_rad, turn_timeout_s and leg_heading_tol_rad > 0")
        if not (is_num(self.heading_bias_rad) and abs(self.heading_bias_rad) <= 0.2):
            raise ValueError("heading_bias_rad: |bias| <= 0.2 rad")
        if not (is_num(self.slow_segment_mps) and 0.0 <= self.slow_segment_mps and (self.slow_segment_mps == 0.0 or self.slow_segment_mps < self.min_walk_mps)):
            raise ValueError("slow_segment_mps: 0 (off) or below min_walk_mps")
        if not (is_num(self.settle_gate_hold_s) and 0.0 <= self.settle_gate_hold_s <= 5.0 and is_num(self.settle_gate_yaw_rate)
                and 0.0 < self.settle_gate_yaw_rate <= 1.0 and is_num(self.settle_gate_heading_tol_rad) and 0.0 < self.settle_gate_heading_tol_rad <= 0.5
                and is_num(self.settle_gate_timeout_s) and self.settle_gate_timeout_s > self.settle_gate_hold_s
                and is_num(self.walk_hold_s) and 0.0 <= self.walk_hold_s <= 5.0 and is_num(self.walk_hold_hard_err_rad)
                and 0.0 < self.walk_hold_hard_err_rad <= 1.57):
            raise ValueError("settle_gate_hold_s 0..5 (0 = off), settle_gate_yaw_rate (0, 1], settle_gate_heading_tol_rad (0, 0.5], "
                             "settle_gate_timeout_s > hold, walk_hold_s 0..5, walk_hold_hard_err_rad (0, 1.57]")
        if self.pick_grasp_style not in ("top", "side"):
            raise ValueError(f"pick_grasp_style: 'top' or 'side', not {self.pick_grasp_style!r}")
        if self.pick_skill not in ("arm_task", "pick_object"):
            raise ValueError("pick_skill: arm_task | pick_object")
        if not isinstance(self.avoid_enabled, bool):
            raise ValueError("avoid_enabled: bool")
        from humanoid_arc_bme.onboard.nav.local_avoid import AvoidConfig
        if not (is_num(self.avoid_yaw_share) and 0.0 <= self.avoid_yaw_share <= 1.0):
            raise ValueError("avoid_yaw_share 0..1")
        self.avoid_config()                                                   # validates the ranges
        if not (is_num(self.no_motion_stage_cut_extra_s) and 0.0 <= self.no_motion_stage_cut_extra_s <= 60.0):
            raise ValueError("no_motion_stage_cut_extra_s 0..60 (0 = off)")
        if not (len(self.handover_tool_m) == 3 and all(is_num(v) for v in self.handover_tool_m) and self.handover_tool_m[0] > 0
                and self.handover_tool_m[1] > 0 and self.search_step_deg <= 90.0 and self.search_step_deg <= self.search_total_deg):
            raise ValueError("handover_tool_m: (ahead > 0, sideways > 0, up), search_step_deg <= 90 and <= search_total_deg")
        for n in ("search_step_deg", "search_total_deg", "search_dwell_s", "search_timeout_s", "handover_standoff_m", "handover_timeout_s",
                  "fetch_backoff_mps", "fetch_backoff_timeout_s",
                  "handover_open_s", "arm_still_rad"):
            if not is_num(getattr(self, n)) or getattr(self, n) <= 0:
                raise ValueError(f"{n}: must be a finite number > 0")
        for n in ("reach_x_m", "reach_y_m", "dock_entry_m", "max_lateral_m", "reach_tol_m", "object_radius_m", "still_s", "still_speed_mps", "grasp_wait_s",
                  "lost_target_s", "blocked_s", "no_pose_s", "match_radius_m", "place_side_step_m", "max_standoff_walk_m", "pelvis_height_m", "palm_to_pinch_m", "grasp_gate_m"):
            if not is_num(getattr(self, n)) or getattr(self, n) <= 0:
                raise ValueError(f"{n}: must be a finite number > 0")

    def avoid_config(self, enabled: bool | None = None):
        from humanoid_arc_bme.onboard.nav.local_avoid import AvoidConfig
        return AvoidConfig(
            enabled=self.avoid_enabled if enabled is None else enabled, lookahead_m=self.avoid_lookahead_m, half_width_m=self.avoid_half_width_m,
            max_bias_rad=self.avoid_max_bias_rad, rate_rps=self.avoid_rate_rps, release_rps=self.avoid_release_rps,
            hold_s=self.avoid_hold_s, confirm_s=self.avoid_confirm_s, diag_max_rad=self.path_diag_max_rad, clear_lateral_m=self.avoid_clear_lateral_m,
            pass_margin_m=self.avoid_pass_margin_m, release_s=self.avoid_release_s, stop_margin_m=self.avoid_stop_margin_m,
            view_half_y_m=self.avoid_view_half_y_m, gap_ahead_m=self.avoid_gap_ahead_m)


@dataclass(frozen=True)
class TaskObservation:
    stamp: float
    pose: tuple[float, float, float] | None      # (x, y, yaw) of the body in the map frame; None = no usable pose
    scene: Sequence[object] = ()                 # perception.SceneObject-like: label, color, position_body, range_m, confidence
    joints: dict | None = None                   # measured joints by name (waist, arms, hands); None if unknown
    base_speed: float = 0.0                      # measured or commanded planar speed, m/s
    safety_stop: bool = False                    # the pipeline runner's stop level this tick
    safe: bool = True                            # estop clear and safety ok (False: no arm motion)
    grasp_candidates: Sequence[GraspCandidate] = ()
    depth: object | None = None                  # newest DepthFrame (the door skill's handle detection); None = none
    roll: float = 0.0                            # IMU, rad (the door skill's tilt abort)
    pitch: float = 0.0
    held: bool = True                            # operator HOLD pressed (the door skill pauses while released)
    pose_est: object | None = None               # the localizer's LocalizerEstimate (DLIO) behind `pose`, for the door skill's pelvis pose
    gap_y: float | None = None                   # lateral offset (body y) of a doorway-like gap ahead (costmap.gap_ahead), or None
    yaw_rate: float | None = None                # IMU yaw rate (gyro z, rad/s) of a fresh state; None = unknown (the settle gate uses the pose)
    cells: object | None = None                  # (N, 2) body-frame xy of the occupied cost-map cells ahead (local avoidance); None = no healthy map
    scene_stamp: float | None = None             # stamp of the perception frame `scene` comes from (the object memory counts frames); None = unknown


@dataclass(frozen=True)
class TaskStatus:
    state: str = IDLE            # idle | running | succeeded | failed
    phase: str = ""
    message: str = ""
    command: str = ""


@dataclass(frozen=True)
class TaskOutput:
    base: tuple[float, float, float]
    arm: ArmTargets | None               # None: the arm is not being commanded (planner default)
    status: TaskStatus
    want_grasp: str | None = None        # label the pipeline runner should run its grasp branch for
    approach: bool = False               # a pick or place is running next to its table: the runner uses its close-range mode
    info: str = ""                       # answer to a Status command / event text
    posture: tuple | None = None         # (planner mode, height) lowered posture requested by a pick (squat), None = standing
    brake: bool = False                  # arrival: zero the runtime's command ramp NOW (the planner adapter sends IDLE next tick)


def _missing_joints(obs) -> str:
    """Reason text when the measured arm / hand joints are incomplete (an arm task needs every one), else ''."""
    if obs.joints is None:
        return "joint feedback unavailable: no arm motion"
    missing = [n for n in UPPER_BODY_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS if n not in obs.joints]
    return f"joint feedback incomplete (missing {missing[0]} and {len(missing) - 1} more): no arm motion" if missing else ""


def default_grasp(obj, cfg: ExecutorConfig) -> Pose:
    """Geometric fallback: a horizontal approach along body +x to the object centre (near surface + radius), hand
    orientation = identity (fingers forward). The scripted baseline, used when the proposer gives nothing executable."""
    x, y, z = obj.position_body
    d = math.hypot(x, y) or 1.0
    return Pose((x + cfg.object_radius_m * x / d, y + cfg.object_radius_m * y / d, z))


def choose_grasp(candidates: Sequence[GraspCandidate], centre_body, palm_to_pinch_m: float, gate_m: float) -> Pose | None:
    """Best-scoring candidate whose pinch point lies within `gate_m` of the believed object centre (`centre_body`),
    returned as the TOOL pose in the body frame. The proposer's pose is the hand base; the IK tool point is the pinch
    point, `palm_to_pinch_m` further along the approach axis (HandSpec.palm_standoff; the real Dex3 value is an open
    calibration item)."""
    best_pose = None
    for c in sorted(candidates, key=lambda c: -c.score):
        a = c.pose.rotation_matrix()[:, 0]
        tip = tuple(float(p + palm_to_pinch_m * ai) for p, ai in zip(c.pose.position, a))
        if math.dist(tip, centre_body) <= gate_m:
            best_pose = Pose(tip, c.pose.quat)
            break
    return best_pose


@dataclass
class _Fetch:
    """State of the running Fetch command."""

    cmd: Fetch
    p0: tuple                       # (x, y, yaw) in the map frame where the command was accepted: the operator stands here
    t0: float                       # search start stamp
    yaw0: float                     # heading at the start of the sweep (headings are yaw0 + i * step)
    searching: bool = True
    heading: int = 0                # index i of the heading being looked at
    dwell_t0: float | None = None   # stamp the dwell at this heading began (standing still); None = turning or settling
    returning: bool = False         # on the way back to the operator (the turn / go legs are then "returning", not "searching")
    release: bool = False           # a Release command arrived at the hand-over
    wait_t0: float | None = None    # stamp the wait for the operator began


class TaskExecutor:
    def __init__(self, arm: ArmPickPlace | None = None, cfg: ExecutorConfig | None = None, clock: Callable[[], float] | None = None,
                 door=None, walk_profile=None, pull_detector: Callable[[], bool] | None = None):
        self.cfg = cfg or ExecutorConfig()
        if self.cfg.pick_skill == "pick_object" and self.cfg.pick_grasp_style == "top":
            from humanoid_arc_bme.onboard.skills.pick_object import warm_pockets

            # the grasp pockets of every vocabulary object, solved once in the background now: a solve takes seconds, a plan only looks them up
            self._pocket_warm = warm_pockets([grasp_spec(k, (0.0, 0.0, 0.0)) for k in _vocabulary().objects])
        self.arm = arm
        self.door = door               # skills.door_runner.DoorRunner, or None: "open the door" is refused
        self.walk_profile = walk_profile   # S1 profile (Limits) for gait-floor walking under a nav permit; None: the door runner's profile
        self._door_skill = None
        self._door_permit = None
        self._door_residue = False     # a stopped door task left the arm held at the door (refuse walking until disarm)
        self._door_cmd = self._door_task = None
        self._carry = None             # skills.pick_object.PickObjectSkill holding an object (pick_skill "pick_object"), or None
        self.carry_alert = ""          # "" or the carry event of this tick (slip_warn, stop, abort_holding, ...): for the status / log
        self._carry_stop_sent = False
        self._obj_skill = None         # the one running a pick (grasp_obj) or a place (place_obj)
        self._door_refined = False
        self.memory = ObjectMemory(self.cfg.memory)   # what the camera has seen, in the map frame (Fetch resolves its target here)
        self.pull_detector = pull_detector            # hand-over: a callable returning True when the operator pulls the object; None = Release command only
        self.fail_code = ""                           # machine-readable reason of the last Fetch failure ("not_found", "no_one_took_it", "failed_<stage>")
        self._presented = False                       # the held object is out at the hand-over pose (Release is accepted)
        self._quiet_since: float | None = None        # since when the base and the arm have been still (base_still)
        self._prev_arm: tuple | None = None
        self._now = 0.0
        self.slew = Slew(self.cfg.servo)
        self._clear()
        self.status = TaskStatus()
        self._arm_targets: ArmTargets | None = None   # streamed while the arm holds something or moves
        self._pick_z = math.nan                       # height of the last grasp: objects are put back at this height
        self._info = ""
        self.last_error = ""
        self._last_pose = None
        self._site = None                              # (x, y, yaw) where the last pick/place ended: close-range mode persists nearby

    # ------------------------------------------------------------------ submit
    def _clear(self) -> None:
        self._steps: list[tuple] = []
        self._phase = ""
        self._t_phase = 0.0
        self._target = None            # (label, color, map position (x, y, z))
        self._grasp = None
        self._blocked_since = None
        self._nopose_since = None
        self._still_since = None
        self._lost_since = None
        self._want_grasp = None
        self._cmd_text = ""
        self._arm_started = False
        self._place_side = "front"
        self._side = "left"
        self._dock = "entry"
        self._dock_bearing = None
        self._pp = None                # smooth path state
        self._fx: _Fetch | None = None

    @property
    def floor_active(self) -> bool:
        return self.cfg.min_walk_mps > 0.0 and self._cmd_text == "Move" and self.busy()

    @property
    def base_still(self) -> bool:
        """True while the base command was zero, the base measured still and the arm targets unchanged for still_s. The compute rule: heavy
        GPU models (the detector) are admitted only while this is true, so SONIC's loop is not starved while the robot moves; the Fetch
        search looks only at the dwell points, which are exactly these moments."""
        return self._quiet_since is not None and self._now - self._quiet_since >= self.cfg.still_s

    def apply_floor(self, base) -> tuple:
        """Tighten-only after the guard: a translation below the floor becomes 0 (SONIC would step in place)."""
        f = self.cfg.min_walk_mps
        if f <= 0.0 or self._cmd_text not in WALKING_COMMANDS:
            return tuple(base)
        sp = math.hypot(base[0], base[1])
        return (0.0, 0.0, base[2]) if 0.0 < sp < f - 1e-9 else tuple(base)

    def busy(self) -> bool:
        return self.status.state == RUNNING

    def submit(self, cmd: Command, obs: TaskObservation) -> TaskStatus:
        """Accept or refuse `cmd`. Stop is always accepted. Everything else is refused while busy."""
        if isinstance(cmd, Stop):
            self.stop("operator stop")
            return self.status
        if isinstance(cmd, Reject):
            return self._refuse(cmd.reason, "reject")
        if isinstance(cmd, Status):
            self._info = summarize(list(obs.scene))
            return self.status
        if isinstance(cmd, Release):
            return self._start_release(obs)
        if self.busy():
            return self._refuse(f"busy ({self.status.phase}): say stop first", type(cmd).__name__)
        if self._door_residue and isinstance(cmd, (Move, Turn, Pick, Place, Fetch, Route)):
            return self._refuse("the arm is still held where the door task stopped: disarm first (the arm returns to SONIC's default)",
                                type(cmd).__name__)
        if obs.pose is None and isinstance(cmd, (Move, Turn, Pick, Fetch, OpenDoor, Route)):
            return self._refuse("no pose estimate yet", type(cmd).__name__)
        self._clear()
        self.slew.reset()
        name = type(cmd).__name__
        try:
            if isinstance(cmd, Move):
                return self._start_move(cmd, obs)
            if isinstance(cmd, Turn):
                x, y, yaw = obs.pose
                self._steps = [("turn", wrap(yaw + cmd.angle_rad))]
                return self._begin(name, "turn")
            if isinstance(cmd, Pick):
                return self._start_pick(cmd, obs)
            if isinstance(cmd, Fetch):
                return self._start_fetch(cmd, obs)
            if isinstance(cmd, Place):
                return self._start_place(cmd, obs)
            if isinstance(cmd, OpenDoor):
                return self._start_door(cmd, obs)
            if isinstance(cmd, Route):
                return self._start_route(cmd, obs)
        except Exception as exc:  # noqa: BLE001 - a bad internal state must never crash the control loop
            self.stop(f"internal error: {type(exc).__name__}")
            return self._finish(FAILED, f"internal error: {type(exc).__name__}: {exc}")
        return self._refuse("unsupported command", name)

    def _refuse(self, why: str, name: str) -> TaskStatus:
        if not self.busy():
            self.status = TaskStatus(FAILED, "", why, name)
        return TaskStatus(FAILED, "", why, name)

    def _begin(self, name: str, phase: str) -> TaskStatus:
        self._cmd_text = name
        self._phase = phase
        self._nm = None
        self.status = TaskStatus(RUNNING, phase if self._fx is None else self._stage(), "", name)
        return self.status

    def _gait_setup(self, cmd, obs, dist: float, name: str) -> str:
        """SONIC gait floor (min_walk_mps > 0): needs the operator's accept_relaxations (a nav permit, forward only, expiring) when the floor is
        above the global cap; sets the servo limits for this command. Returns a refusal reason or ""."""
        f = self.cfg.min_walk_mps
        self._nav_permit = None
        self._servo_lim = self.cfg.servo
        if f <= 0.0:
            return ""
        relax = bool(getattr(cmd, "relax", False))
        diag = bool(getattr(cmd, "continuous", False)) and self.cfg.path_diagonal
        profile = self.walk_profile if self.walk_profile is not None else (getattr(self.door, "profile_limits", None) if self.door is not None else None)
        if f > self.cfg.servo.vx_max + 1e-9 and not relax:
            return (f"walking needs SONIC's minimum {f:.2f} m/s, above the {self.cfg.servo.vx_max:.2f} m/s cap: accept the relaxations at "
                    "Confirm")
        if relax:
            if profile is None or profile.base_vel_max[0] < f:
                return "no walking profile configured (autonomy.yaml executor.walk_profile or door.limits_profile)"
            from humanoid_arc_bme.onboard.api.skill_permit import SkillPermit
            self._nav_permit = SkillPermit(uuid.uuid4().hex[:12], "nav", f"{name} {dist:.2f} m at {f:.2f} m/s", profile, 0.0, f,
                                           min(profile.base_vel_max[1], self.cfg.path_vy_max_mps) if diag else 0.0,
                                           min(profile.base_vel_max[2], self.cfg.servo.wz_max), obs.stamp, min(600.0, 2.0 * dist / self.actual_speed(f) + 90.0))
        self._servo_lim = dataclasses.replace(self.cfg.servo, vx_max=max(self.cfg.servo.vx_max, f),
                                              pos_tol=max(self.cfg.servo.pos_tol, self.cfg.stop_lead_m))
        return ""

    @staticmethod
    def _interp(tab, x: float) -> float:
        if x <= tab[0][0]:
            return tab[0][1]
        for (x0, y0), (x1, y1) in zip(tab, tab[1:]):
            if x <= x1:
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return tab[-1][1]

    def actual_speed(self, cmd: float) -> float:
        """Expected actual speed for a commanded walking speed (speed_gain_table; gain 1 without a table)."""
        return cmd * (self._interp(self.cfg.speed_gain_table, cmd) if self.cfg.speed_gain_table else 1.0)

    def stop_lead(self, speed: float) -> float:
        """Stopping distance at `speed` for the configured brake: the table (linear, clamped), or stop_lead_m without one."""
        tab = self.cfg.stop_lead_table
        if not tab:
            return self.cfg.stop_lead_m
        if speed <= tab[0][0]:
            return tab[0][1]
        for (v0, d0), (v1, d1) in zip(tab, tab[1:]):
            if speed <= v1:
                return d0 + (d1 - d0) * (speed - v0) / (v1 - v0)
        return tab[-1][1]

    def _floor(self, want) -> tuple:
        f = min(self.cfg.min_walk_mps, self.cfg.slow_segment_mps) if getattr(self, "_slow_now", False) else self.cfg.min_walk_mps
        sp = math.hypot(want[0], want[1])
        if f > 0.0 and sp > 1e-9:
            return (want[0] * max(1.0, f / sp), want[1] * max(1.0, f / sp), want[2])
        return tuple(want)

    def _start_route(self, cmd: Route, obs) -> TaskStatus:
        """Waypoints as legs: turn in place to the next point, then a floored line-following leg (along-track arrival) - the same law as
        "go forward", so a route works at SONIC's minimum walk (the runtime waypoint follower runs under the 0.2 m/s cap and cannot)."""
        x, y, yaw = obs.pose
        c, s_ = math.cos(yaw), math.sin(yaw)
        pts = [(x + c * px - s_ * py, y + s_ * px + c * py) if cmd.frame == "start" else (px, py) for px, py in cmd.waypoints]
        if getattr(cmd, "continuous", False) and self.cfg.min_walk_mps > 0.0:
            return self._start_path(cmd, pts, obs)
        length, prev, steps = 0.0, (x, y), []
        for p in pts:
            d = math.dist(prev, p)
            if d < 0.05:
                continue
            bearing = math.atan2(p[1] - prev[1], p[0] - prev[0])
            steps += [("turn", bearing), ("go", p, bearing)]
            length += d
            prev = p
        if not steps:
            return self._refuse("route: every waypoint is where the robot already is", "Route")
        if length > ROUTE_MAX_LENGTH_M:
            return self._refuse(f"route {length:.1f} m is longer than {ROUTE_MAX_LENGTH_M:.0f} m", "Route")
        why = self._gait_setup(cmd, obs, length, "Route")
        if why:
            return self._refuse(why, "Route")
        self._steps = steps
        return self._begin("Route", "turn")

    @staticmethod
    def _poly_cum(poly) -> list:
        cum = [0.0]
        for a, b in zip(poly, poly[1:]):
            cum.append(cum[-1] + math.dist(a, b))
        return cum

    @staticmethod
    def _poly_point(poly, cum, s_):
        """(point, segment heading) at arc length s_ (clamped to the polyline)."""
        s_ = max(0.0, min(cum[-1], s_))
        i = 0
        while i < len(poly) - 2 and cum[i + 1] < s_:
            i += 1
        a, b = poly[i], poly[i + 1]
        L = max(cum[i + 1] - cum[i], 1e-9)
        t = (s_ - cum[i]) / L
        return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t), math.atan2(b[1] - a[1], b[0] - a[0])

    def _start_path(self, cmd: Route, pts, obs) -> TaskStatus:
        """One continuous polyline walk: [optional initial turn] + ("path", poly). No brake at the intermediate points."""
        x, y, yaw = obs.pose
        poly = [(x, y)]
        for p in pts:
            if math.dist(poly[-1], p) >= 0.05:
                poly.append(p)
        if len(poly) < 2:
            return self._refuse("route: every waypoint is where the robot already is", "Route")
        cum = self._poly_cum(poly)
        if cum[-1] > ROUTE_MAX_LENGTH_M:
            return self._refuse(f"route {cum[-1]:.1f} m is longer than {ROUTE_MAX_LENGTH_M:.0f} m", "Route")
        why = self._gait_setup(cmd, obs, cum[-1], "Route")
        if why:
            return self._refuse(why, "Route")
        carrot, _ = self._poly_point(poly, cum, self.cfg.path_lookahead_m)
        bearing = math.atan2(carrot[1] - y, carrot[0] - x)
        self._steps = [("path", poly)]
        if abs(wrap(bearing - yaw)) > self._start_turn_limit(cmd):
            self._steps.insert(0, ("turn", bearing))
            return self._begin("Route", "turn")
        return self._begin("Route", "path")

    def _start_turn_limit(self, cmd=None) -> float:
        """Heading error to the first carrot above which a continuous route turns in place before it walks. path_start_turn_rad, or the wider
        path_start_turn_rad_wide (the diagonal + wz walk the error off); a Route with no_turn (the goal service found no room to turn) takes the
        widest the walk itself still handles. Never above path_hard_dir_err_rad - 0.1: beyond that the walk would turn in place at once anyway."""
        c = self.cfg
        lim = c.path_start_turn_rad if c.path_start_turn_rad_wide is None else c.path_start_turn_rad_wide
        if getattr(cmd, "no_turn", False):
            lim = max(lim, c.path_hard_dir_err_rad - 0.1)
        return min(lim, max(c.path_start_turn_rad, c.path_hard_dir_err_rad - 0.1))

    @staticmethod
    def _dist_to_poly(p, poly) -> float:
        best = math.inf
        for a, b in zip(poly, poly[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2))
            best = min(best, math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy))
        return best

    def can_swap_route(self) -> str:
        """"" when update_route may be tried (a continuous path walk is RUNNING: translation is being commanded, no turn in place, no settle gate),
        else the reason it may not. A standstill (turn / gate / zero command) is never swapped: the goal service does the old stop + submit."""
        if not self.busy():
            return "not running"
        if self._cmd_text != "Route" or self._phase != "path" or len(self._steps) != 1 or self._steps[0][0] != "path":
            return "not a continuous path walk"
        pp = self._pp
        if pp is None or pp.get("poly") is not self._steps[0][1]:
            return "no path state"
        if pp["turning"]:
            return "turning in place"
        if pp["gate"]:
            return "settle gate"
        if self._walk_run_s <= 0.0:
            return "not walking"
        return ""

    def update_route(self, cmd: Route, obs, why: str = "", anchor=None) -> tuple:
        """SEAMLESS ROUTE SWAP: replace the polyline of the running continuous path walk by `cmd` (a continuous Route) with no stop, no brake and
        no settle gate. The robot is re-projected onto the new polyline (it starts at the robot's pose, like a fresh submit, so the robot is on its
        first segment), the cross-track integral restarts, the facing reference, yaw filter / slew and the diagonal ramp carry over, the avoidance latch
        is kept unless the avoided cell is far from the new route (then it is released and decays), and a NEW nav permit is minted for the new length
        (the runtime swaps permits inside one call: no gap). Returns (True, "") or (False, reason) with nothing changed: the caller then does the old
        stop + submit. `anchor` = the odom xy the new route was planned from; it must be within path_swap_max_dist_m of the robot."""
        try:
            cfg = self.cfg
            r = self.can_swap_route()
            if r:
                return False, r
            if obs.pose is None:
                return False, "no pose"
            if not (isinstance(cmd, Route) and cmd.continuous):
                return False, "not a continuous route"
            if bool(cmd.relax) != (getattr(self, "_nav_permit", None) is not None):
                return False, "permit mode differs"
            x, y, yaw = obs.pose
            if anchor is not None and math.dist((x, y), tuple(anchor[:2])) > cfg.path_swap_max_dist_m:
                return False, f"route planned {math.dist((x, y), tuple(anchor[:2])):.2f} m from the robot"
            c, s_ = math.cos(yaw), math.sin(yaw)
            pts = [(x + c * px - s_ * py, y + s_ * px + c * py) if cmd.frame == "start" else (px, py) for px, py in cmd.waypoints]
            poly = [(x, y)]
            for p in pts:
                if math.dist(poly[-1], p) >= 0.05:
                    poly.append(p)
            if len(poly) < 2:
                return False, "no waypoint ahead"
            cum = self._poly_cum(poly)
            if cum[-1] > ROUTE_MAX_LENGTH_M:
                return False, "route too long"
            carrot, _ = self._poly_point(poly, cum, cfg.path_lookahead_m)
            err = abs(wrap(math.atan2(carrot[1] - y, carrot[0] - x) - yaw))
            if err > cfg.path_swap_max_err_rad:
                return False, f"heading error {err:.2f} rad to the new carrot"
            old_permit, old_lim = getattr(self, "_nav_permit", None), getattr(self, "_servo_lim", None)
            bad = self._gait_setup(cmd, obs, cum[-1], "Route")
            if bad:
                self._nav_permit, self._servo_lim = old_permit, old_lim
                return False, bad
            old = self._pp
            pp = {"poly": poly, "cum": cum, "k": 0, "ct_int": 0.0, "turning": False, "gate": False, "face": old["face"],
                  "diag": old.get("diag", cfg.path_diag_max_rad), "wz_last": old.get("wz_last", 0.0)}
            av, st = getattr(self, "_avoid", None), self.avoid_status
            released = False
            if av is not None and av.side != 0:
                cell = st.get("cell") if isinstance(st, dict) else None
                if cell is None or self._dist_to_poly(cell, poly) > cfg.avoid_clear_lateral_m + 0.3:
                    av.release()                                     # the new route no longer passes what was being avoided
                    released = True
            self._pp = pp
            self._steps = [("path", poly)]
            self._t_phase = obs.stamp
            self.swaps += 1
            self.last_swap = {"t": round(float(obs.stamp), 3), "why": str(why), "n": self.swaps, "pts": len(poly) - 1, "len_m": round(cum[-1], 2),
                              "head_err": round(err, 3), "avoid_released": released}
            return True, ""
        except Exception as exc:  # noqa: BLE001 - a failed swap is a declined swap (the old route keeps running or the caller falls back)
            return False, f"internal error: {type(exc).__name__}"

    def _start_move(self, cmd: Move, obs) -> TaskStatus:
        if cmd.forward_m < 0:
            return self._refuse("backward motion is disabled: there is no rear sensor", "Move")
        why = self._gait_setup(cmd, obs, abs(cmd.forward_m) + abs(cmd.left_m), "Move")
        if why:
            return self._refuse(why, "Move")
        x, y, yaw = obs.pose
        if cmd.forward_m > 0 and cmd.left_m != 0:
            return self._refuse("one direction at a time", "Move")
        if cmd.forward_m > 0:
            goal = (x + cmd.forward_m * math.cos(yaw), y + cmd.forward_m * math.sin(yaw))
            self._steps = [("go", goal, yaw)]
        else:   # lateral: turn toward the side, then walk forward (the travel direction stays inside the sensed corridor)
            side = 1.0 if cmd.left_m > 0 else -1.0
            yaw2 = wrap(yaw + side * math.pi / 2)
            d = abs(cmd.left_m)
            goal = (x + d * math.cos(yaw2), y + d * math.sin(yaw2))
            self._steps = [("turn", yaw2), ("go", goal, yaw2)]
        return self._begin("Move", self._steps[0][0])

    def _pick_blocked(self, obs) -> str:
        """Why a pick (or a fetch) cannot start now, or ""."""
        if self.arm is None:
            return "this robot has no arm configured"
        why = _missing_joints(obs)
        if why:
            return why
        if self.arm.holding or self._carry is not None:
            return "already holding an object: place it first"
        return ""

    def _begin_pick(self, cmd: Pick | Fetch, hit, obs) -> str:
        """Set up the walk to a stand-off and the grasp for `hit` (an object in `obs.pose`'s body frame: seen now or remembered).
        Returns the reason the pick cannot be done, or "" when `_steps` and the target are set."""
        zc = hit.position_body[2] - self.cfg.pelvis_height_m
        lo, hi = self.cfg.reach_z_range
        if not lo <= zc <= hi:
            return f"the {hit.color} {hit.label} is {zc:+.2f} m from pelvis height: out of reach for a standing pick"
        self._side = "right" if self.cfg.pick_skill == "pick_object" else ("left" if hit.position_body[1] >= 0.0 else "right")
        self._dock = "entry"
        self._dock_bearing = None
        self._target = (hit.label, hit.color, self._centre_map(obs.pose, hit))
        why = self._gait_setup(cmd, obs, math.hypot(hit.position_body[0], hit.position_body[1]) + self.cfg.dock_entry_m, "Pick docking")
        if why:
            return why
        self._steps = [("approach",)]
        return ""

    def _start_pick(self, cmd: Pick, obs) -> TaskStatus:
        why = self._pick_blocked(obs)
        if why:
            return self._refuse(why, "Pick")
        hit = resolve_pick(cmd, list(obs.scene))
        if isinstance(hit, Reject):
            return self._refuse(hit.reason, "Pick")
        why = self._begin_pick(cmd, hit, obs)
        if why:
            return self._refuse(why, "Pick")
        return self._begin("Pick", "approach")

    # ------------------------------------------------------------------ fetch
    def _start_fetch(self, cmd: Fetch, obs) -> TaskStatus:
        """Remember where the operator stands, then pick the object from the memory when it is known, else look for it first."""
        why = self._pick_blocked(obs)
        if why:
            return self._refuse(why, "Fetch")
        self.fail_code = ""
        self._observe(obs)                                  # the newest frame counts
        fx = _Fetch(cmd, tuple(obs.pose), obs.stamp, obs.pose[2])
        known = self.memory.as_scene(obs.stamp, obs.pose)
        if not matching(cmd, known):
            self._fx = fx
            self._steps = [("search",)]
            return self._begin("Fetch", "search")
        hit = resolve_pick(cmd, known)
        if isinstance(hit, Reject):
            return self._refuse(hit.reason, "Fetch")
        why = self._begin_pick(cmd, hit, obs)
        if why:
            return self._refuse(why, "Fetch")
        fx.searching = False
        self._fx = fx
        return self._begin("Fetch", "approach")

    def _fetch_tail(self) -> list:
        """The steps after the grasp (appended by the docking when the pick belongs to a Fetch)."""
        return [("return",), ("present",), ("handover",), *self._release_steps()]

    def _release_steps(self) -> list:
        """Open the hand, wait, go home: through the arm's recorded rest pose (arm_task) or SONIC's default posture (pick_object)."""
        return [("release",), ("open_wait",), ("rest",) if self.cfg.pick_skill == "arm_task" else ("home",)]

    def _start_release(self, obs) -> TaskStatus:
        """Release at the hand-over: during the wait it tells the Fetch the operator has the object; on its own (after a Fetch that ended
        "no one took it", or a STOP at the hand-over) it opens the hand that still holds the offered object. Nothing else is released."""
        if self.busy():
            if self._fx is not None and self._phase == "handover":
                self._fx.release = True
                return self.status
            return self._refuse(f"busy ({self.status.phase}): the object is released only at the hand-over", "Release")
        if not (self._presented and self.arm is not None and self.arm.holding):
            return self._refuse("nothing is being offered: release opens the hand only at the hand-over", "Release")
        why = _missing_joints(obs)
        if why:
            return self._refuse(why, "Release")
        self._clear()
        self.slew.reset()
        self._steps = self._release_steps()
        return self._begin("Release", "release")

    def _start_place(self, cmd: Place, obs) -> TaskStatus:
        if self._carry is not None:
            return self._start_place_obj(cmd, obs)
        if self.arm is None or not self.arm.holding:
            return self._refuse("nothing is held", "Place")
        why = _missing_joints(obs)
        if why:
            return self._refuse(why, "Place")
        self._place_side = cmd.side
        self._steps = [("settle",), ("place",), ("rest",)]
        return self._begin("Place", "settle")

    # ------------------------------------------------------------------ pick_object (cfg.pick_skill == "pick_object")
    def _posture_now(self):
        sk = self._obj_skill if self._obj_skill is not None else self._carry
        return None if sk is None else getattr(sk, "posture", None)

    def _reach(self) -> tuple:
        """Where the object's centre must stand in the body frame (x ahead, |y| on the arm side) before the arm moves."""
        if self.cfg.pick_skill == "pick_object":
            from humanoid_arc_bme.onboard.skills.pick_object import STANCE_M

            return STANCE_M[self.cfg.pick_grasp_style]
        return self.cfg.reach_x_m, self.cfg.reach_y_m

    def _obj_obs(self, obs):
        from humanoid_arc_bme.onboard.skills.door import DoorObservation

        return DoorObservation(obs.stamp, obs.pose, obs.joints, obs.roll, obs.pitch, stop=not obs.safe, base_speed=obs.base_speed)

    def _object_spec(self):
        from humanoid_arc_bme.onboard.skills.pick_object import ObjectSpec

        label, color, pos = self._target
        return grasp_spec(label, tuple(pos))

    def _table_under(self, obs, spec):
        """(table height, near edge ahead) for the arm's path: seen in the depth picture, else the object's underside, edge unknown."""
        if not self.cfg.pick_table_lift or obs.pose is None or spec.kind != "cylinder":
            return None, None
        x, y, yaw = obs.pose
        dx, dy, z = spec.center[0] - x, spec.center[1] - y, spec.center[2]
        bx, by = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
        try:
            from humanoid_arc_bme.onboard.perception.table import find_table
            seen = find_table(obs.depth, bx, by, z)
        except Exception:  # noqa: BLE001 - no table seen: the object's underside is the table
            self.last_error, seen = traceback.format_exc(), None
        self.table_seen = seen
        return seen if seen is not None else (z - 0.5 * spec.height_m, None)

    def _p_grasp_obj(self, obs, dt):
        from humanoid_arc_bme.onboard.skills.pick_object import PickConfig, PickObjectSkill
        from humanoid_arc_bme.onboard.manipulation.kinematics import default_limits

        if self._obj_skill is None:
            spec = self._object_spec()
            if spec is None:
                self._finish(FAILED, f"no grasp for a {self._target[0]} (known: {', '.join(_vocabulary().objects)})")
                return ZERO, None
            table_z, table_edge = self._table_under(obs, spec)
            self._obj_skill = PickObjectSkill(spec, PickConfig(carry=True, plan_in_thread=self.cfg.pick_plan_in_thread, ik_err_abort_m=self.cfg.pick_arm_error_m, reach_tol_m=self.cfg.pick_reach_tol_m, close_align_tol_m=self.cfg.pick_align_tol_m, max_radius_m=self.cfg.pick_max_radius_m, table_z_m=table_z, table_edge_m=table_edge, grasp_style=self.cfg.pick_grasp_style,
                                                               waist_pitch_tracked=self.cfg.pick_waist_pitch_tracked,
                                                               pelvis_height_m=self.cfg.pelvis_height_m), default_limits())
            st = self._obj_skill.start(obs.stamp, self._obj_obs(obs))
        else:
            st = self._obj_skill.step(obs.stamp, self._obj_obs(obs), paused=not obs.held)
        self._arm_targets = st.arm
        if st.status == "failed":
            sk, self._obj_skill = self._obj_skill, None
            if sk.phase in ("lift", "carry", "place", "close"):
                self._finish(FAILED, f"pick failed while holding: {st.reason}")       # arms held, hand closed: the object stays held
            else:
                self._finish(FAILED, f"pick failed: {st.reason}")
            return ZERO, st.arm
        if self._obj_skill.phase == "carry":
            self._carry, self._obj_skill = self._obj_skill, None
            self._next(obs)
        else:
            self.status = TaskStatus(RUNNING, f"grasp:{st.phase}" + (":paused" if not obs.held else ""), "", "Pick")
        return ZERO, st.arm

    def _step_carry(self, obs) -> None:
        st = self._carry.step(obs.stamp, self._obj_obs(obs), paused=not obs.held)
        self._arm_targets = st.arm
        self.carry_alert = ""
        if st.status == "running" and st.info.get("request_walk_stop"):
            # slip warning (skills/pick_safety.py): the object starts to slide out. Stop any walk NOW (base zero, arms and the object are held),
            # keep carrying; the operator decides (put it down / disarm). One stop per warning episode.
            self.carry_alert = str(st.info.get("event", "slip_warn"))
            if self.busy() and not self._carry_stop_sent:
                self._carry_stop_sent = True
                self.stop(f"carry: {self.carry_alert} (drift {st.info.get('drift')}): walking stopped, object held")
        elif st.status == "running":
            self._carry_stop_sent = False
        if st.status == "failed":
            self.carry_alert = str(st.info.get("event", "dropped"))
            self._carry = None
            if self.busy():
                self.stop(f"object lost while carrying: {st.reason}")
            self.status = TaskStatus(FAILED, "", f"object lost while carrying: {st.reason}", self.status.command)
            self._arm_targets = st.arm

    def _start_place_obj(self, cmd: Place, obs) -> TaskStatus:
        if obs.pose is None:
            return self._refuse("no pose estimate yet", "Place")
        sgn = -1.0                                   # the right hand carries (one-hand grasp); a box is centred
        shift = {"front": 0.0, "left": 1.0, "right": -1.0}[cmd.side] * self.cfg.place_side_step_m
        z = self._carry.obj.center[2]
        rx, ry = self._reach()
        body = (rx, (sgn * ry if not self._carry.two_hand else 0.0) + shift, z)
        goal = self._to_map(obs.pose, body)
        why = self._carry.place_at(obs.stamp, goal)
        if why:
            return self._refuse(why, "Place")
        self._obj_skill, self._carry = self._carry, None
        self._steps = [("place_obj",)]
        return self._begin("Place", "place_obj")

    def _p_place_obj(self, obs, dt):
        st = self._obj_skill.step(obs.stamp, self._obj_obs(obs), paused=not obs.held)
        self._arm_targets = st.arm
        if st.status == "succeeded":
            self._obj_skill = None
            self._arm_targets = None                 # the arm is home: back to the planner
            self._next(obs)
        elif st.status == "failed":
            sk, self._obj_skill = self._obj_skill, None
            if sk.phase in ("place",):               # still holding: keep carrying (the operator may try again or disarm)
                self._finish(FAILED, f"place failed while holding: {st.reason}")
            else:
                self._finish(FAILED, f"place failed: {st.reason}")
        else:
            self.status = TaskStatus(RUNNING, f"place:{st.phase}", "", "Place")
        return ZERO, st.arm

    # ------------------------------------------------------------------ door (skills/door.py via skills/door_runner.py)
    def _door_pose(self, obs):
        """(DoorObservation-ready planar pelvis pose, pelvis z, why) from the localizer estimate (DLIO), or (None, None, why) when it is
        missing, unhealthy or older than the skill's no_pose_s. Falls back to obs.pose when no estimate is attached (tests, old frames)."""
        est = obs.pose_est
        if est is None:
            return (obs.pose, None, "") if obs.pose is not None else (None, None, "no pose")
        waist = [float((obs.joints or {}).get(n, 0.0)) for n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")]
        pp = self.door.pelvis_pose(est, waist)
        if pp is None or not pp.healthy:
            return None, None, "localizer unhealthy"
        if obs.stamp - pp.stamp > self.door.cfg_cached().no_pose_s:
            return None, None, f"localizer pose {obs.stamp - pp.stamp:.2f} s old"
        return pp.planar(), pp.z, ""

    def _door_obs(self, obs, pose, z, stop=False):
        return self.door.observation(obs.stamp, pose, obs.joints, obs.roll, obs.pitch, stop=stop, pelvis_z=z, base_speed=obs.base_speed)

    def _start_door(self, cmd: OpenDoor, obs) -> TaskStatus:
        if self.door is None:
            return self._refuse("no door task configured (autonomy.yaml door:)", "OpenDoor")
        if self._door_residue:
            return self._refuse("the arm is still held where the last door task stopped: disarm (the arm returns to SONIC's default), "
                                "then try again", "OpenDoor")
        why = _missing_joints(obs)
        if why:
            return self._refuse(why, "OpenDoor")
        if (self.arm is not None and self.arm.holding) or self._carry is not None:
            return self._refuse("holding an object: place it first", "OpenDoor")
        try:
            task = self.door.task()
        except Exception as exc:  # noqa: BLE001 - a bad task file is a refusal with its reason
            return self._refuse(f"door task: {exc}", "OpenDoor")
        if cmd.mode is not None and cmd.mode != task.mode:
            return self._refuse(f"the door task '{task.name}' says {task.mode}, the sentence says {cmd.mode}: fix the task file or the sentence",
                                "OpenDoor")
        if task.mode == "pull" and cmd.relax and not cmd.rear_clear_m:
            return self._refuse("a pull walks backwards: say 'pull the door open, rear clear <N> meters' after checking the space behind "
                                "the robot, and accept the relaxations at Confirm", "OpenDoor")
        pose, z, why = self._door_pose(obs)
        if pose is None:
            return self._refuse(f"no usable pose for the door skill ({why})", "OpenDoor")
        self._door_cmd, self._door_task, self._door_permit, self._door_refined = cmd, task, None, False
        handle, hint = self.door.find_handle(obs.depth, pose, z, obs.joints, task)
        if handle is None and self.door.cfg_cached().look_waist_pitch_rad != 0.0 and obs.joints is not None:
            self._door_look_from = dict(obs.joints)
            self._steps = [("door_look",)]
            self.door.record("look", {"why": hint})
            return self._begin("OpenDoor", "door_look")
        if handle is None:
            return self._refuse(hint, "OpenDoor")
        return self._start_door_skill(obs, pose, z, handle)

    def _start_door_skill(self, obs, pose, z, handle) -> TaskStatus:
        cmd, task = self._door_cmd, self._door_task
        rear = bool(cmd.relax and task.mode == "pull" and cmd.rear_clear_m)
        skill = self.door.new_skill(task, relax=cmd.relax, allow_reverse=rear)
        st = skill.start(obs.stamp, self._door_obs(obs, pose, z), handle)
        self.door.record("start", {"task": task.name, "mode": task.mode, "dry_run": self.door.dry_run, "relax": cmd.relax,
                                   "rear_clear_m": cmd.rear_clear_m, "handle_source": getattr(handle, "source", "camera"),
                                   "handle": {"center": list(map(float, handle.center)), "axis": list(map(float, handle.axis)),
                                              "normal": list(map(float, handle.plane_normal))},
                                   "hinge": None if skill.geo is None else list(map(float, skill.geo.hinge)), "status": st.status, "reason": st.reason})
        if st.status != "running":
            return self._finish_or_refuse(st.reason)
        self._door_skill = skill
        self._steps = [("door",)]
        if self._phase == "door_look":
            self._phase, self._t_phase = "door", obs.stamp
            self.status = TaskStatus(RUNNING, "door:plan", "", "OpenDoor")
            return self.status
        return self._begin("OpenDoor", "door")

    def _finish_or_refuse(self, why: str) -> TaskStatus:
        hint = ""
        if "needs reverse walking" in why:
            hint = " (a pull walks backwards: say 'pull the door open, rear clear <N> meters' and accept the relaxations at Confirm)"
        elif "minimum walking command" in why:
            hint = " (accept the door relaxations at Confirm to use the door speed profile)"
        if self.busy():
            self._arm_targets = None
            return self._finish(FAILED, f"door: {why}{hint}")
        return self._refuse(why + hint, "OpenDoor")

    def _p_door_look(self, obs, dt):
        """No handle in view: lean the torso back (waist pitch) to tilt the head camera up, wait, look again."""
        cfg = self.door.cfg_cached()
        j = self._door_look_from
        from humanoid_arc_bme.onboard.g1_layout import UPPER_BODY_JOINTS as UB
        body = [float(j[n]) for n in UB]
        body[2] = cfg.look_waist_pitch_rad
        self._arm_targets = None if self.door.dry_run else ArmTargets(tuple(body), tuple(float(j[n]) for n in LEFT_HAND_JOINTS),
                                                                     tuple(float(j[n]) for n in RIGHT_HAND_JOINTS))
        if not obs.held or obs.stamp - self._t_phase < cfg.look_s:
            return ZERO, self._arm_targets
        pose, z, why = self._door_pose(obs)
        if pose is None:
            self._arm_targets = None
            self._finish(FAILED, f"door: no usable pose ({why})")
            return ZERO, None
        handle, hint = self.door.find_handle(obs.depth, pose, z, obs.joints, self._door_task)
        if handle is None:
            self._arm_targets = None                     # back to SONIC's posture
            self._finish(FAILED, f"door: {hint}")
            return ZERO, None
        self._start_door_skill(obs, pose, z, handle)
        return ZERO, self._arm_targets

    def _p_door(self, obs, dt):
        skill = self._door_skill
        pose, z, why = self._door_pose(obs)
        dobs = self._door_obs(obs, pose, z, stop=not obs.safe)
        handle = None
        if skill.phase == "settle" and not self._door_refined and pose is not None:
            self._door_refined = True                   # second look at the stance (if the bar is in view there)
            handle, _ = self.door.find_handle(obs.depth, pose, z, obs.joints, self._door_task, quiet=True)
        st = skill.step(obs.stamp, dobs, paused=not obs.held, handle=handle)
        from humanoid_arc_bme.onboard.skills.door_runner import step_record
        self.door.record("step", {"t": obs.stamp, "pose_note": why, "runner_stop": bool(obs.safety_stop), **step_record(st)})
        if self._door_cmd.relax and self._door_permit is None and skill.phase not in ("plan",) and st.status == "running":
            self._door_permit = self.door.make_permit(skill, self._door_cmd, obs.stamp)
            self.door.record("permit", self._door_permit.describe() if self._door_permit else {"none": True})
        if self.door.dry_run:                      # computed and logged, never sent
            base, arm = ZERO, None
            self._arm_targets = None
        else:
            arm = None if st.arm is None else ArmTargets(tuple(st.arm.body), tuple(st.arm.left), tuple(st.arm.right))
            self._arm_targets = arm
            base = st.base
        self.status = TaskStatus(RUNNING, f"door:{st.phase}" + (":paused" if not obs.held else ""), "HOLD released" if not obs.held else "",
                                 "OpenDoor")
        if st.status == "succeeded":
            self._door_skill = self._door_permit = None
            self._next(obs)
        elif st.status == "failed":
            self._door_skill = self._door_permit = None
            self._door_residue = arm is not None
            self._finish_or_refuse(st.reason)
        return base, arm

    @property
    def permit(self):
        """The running door task's skill permit (api/skill_permit.py) for the runtime, or None."""
        if self.busy() and self._phase == "door" and self._door_skill is not None and not self.door.dry_run:
            return self._door_permit
        walking = self._phase == "approach" or (self._fx is not None and self._fx.returning and self._phase in ("turn", "go"))
        if self.busy() and (self._cmd_text in ("Move", "Route") or (self._cmd_text in ("Pick", "Fetch") and walking)):
            return getattr(self, "_nav_permit", None)
        return None

    def held_object(self):
        """The object in the hand for the own-body mask (sensors/own_body: every guard then ignores it): (shape, size, hand, offset) or None.
        Shape and size from the vocabulary; offset = the object centre from the hand's tool point in the body frame. For a pick_object grasp it
        is exact at the grasp (R_wrist (pocket - tool offset), the wrist turned by the planned wrist yaw); the radius grows by
        held_mask_margin_m for the wrist's later turns. Unknown geometry (arm_task): centred on the tool point, grown the same way."""
        sk = self._carry or self._obj_skill
        holding = (self.arm is not None and self.arm.holding) or self._carry is not None or (sk is not None and getattr(sk, "holding", False))
        if not holding or self._target is None:
            return None
        v = _vocabulary().objects.get(self._target[0])
        if v is None:
            return None
        m = self.cfg.held_mask_margin_m
        offset = (0.0, 0.0, 0.0)
        pocket = getattr(sk, "pocket", None)
        if pocket is not None:
            from humanoid_arc_bme.onboard.manipulation.kinematics import DEFAULT_TOOL_OFFSET

            psi = math.radians(float(getattr(sk, "plan_info", {}).get("wrist_yaw_deg", 0.0)))
            d = [float(pocket[i]) - DEFAULT_TOOL_OFFSET[i] for i in range(3)]
            offset = (round(d[0] * math.cos(psi) - d[1] * math.sin(psi), 4), round(d[0] * math.sin(psi) + d[1] * math.cos(psi), 4), round(d[2], 4))
        hand = self._side if self._side in ("left", "right") else "right"
        if v.shape == "cylinder":
            return ("cylinder", (float(v.radius_m) + m, float(v.height_m) + 2 * m), hand, offset)
        return ("box", tuple(float(x) + 2 * m for x in v.size_m), hand, offset)

    def skill_exemption(self):
        """The runner's door exemption while a relaxed (confirmed) door task runs; the rear-only exemption while a Fetch steps back from
        the table (reverse at most fetch_backoff_mps, rear corridor checked in the lidar costmap); else None."""
        if self.busy() and self._phase == "backoff":
            from humanoid_arc_bme.onboard.pipeline.perception.skill_exemption import SkillExemption

            return SkillExemption(task_id="fetch_backoff", rear_allowed=True, rear_speed_max=self.cfg.fetch_backoff_mps,
                                  rear_range_m=self.cfg.fetch_backoff_m + 1.0)
        if self.permit is None or self._door_skill is None:
            return None
        return self.door.make_exemption(self._door_skill, self._door_permit)

    def clear_door_arm(self) -> None:
        """Disarm: the controller hands the upper body back to SONIC; forget the arm targets a stopped door task left behind."""
        if self._door_residue:
            self._arm_targets = None
            self._door_residue = False

    def forget_carry(self, why: str = "disarm") -> bool:
        """Disarm (the controller takes the upper body back to its default pose and the hand opens: the object is released, the robot keeps
        standing): forget the pick / carry skill and its held arm targets so that nothing resumes by itself on the next arm. True = a held
        object was dropped from the books (the caller reports it)."""
        had = self._carry is not None or self._obj_skill is not None
        self._carry = self._obj_skill = None
        self._arm_targets = None
        self._carry_stop_sent = False
        self.carry_alert = "disarm_dropped" if had else ""
        return had

    def let_go(self) -> None:
        """The operator's "arms down": a carried object is no longer carried and no arm pose is streamed any more (otherwise the task loop
        sends the carry pose again and the arm rises back, 2026-12-17)."""
        self._carry = self._obj_skill = None
        self._arm_targets = None

    def stop(self, why: str = "stop") -> None:
        """Cancel the running command. The base goes to zero at once; the arm holds its last targets (a running door: the hand opens;
        a pick/place in progress: arms and hands held as they are, a held object stays held and is still carried)."""
        if self._obj_skill is not None:
            sk, self._obj_skill = self._obj_skill, None
            if sk.holding:
                self._carry = sk                          # keep holding it (grip checks continue)
            else:                                         # not holding: the arm stays where it is (no new motion after STOP)
                self._arm_targets = getattr(sk, "_last_targets", self._arm_targets)
        if self._door_skill is not None:
            if not (self.door is not None and self.door.dry_run):
                self._arm_targets = self._door_skill.stop_targets()
                self._door_residue = self._arm_targets is not None
            self.door.record("stop", {"why": why})
            self._door_skill = self._door_permit = None
        elif self._phase == "door_look":
            self._arm_targets = None
        self._want_grasp = None
        if self.arm is not None and getattr(self.arm, "_runner", None) is not None:
            self.arm._runner.abort()
        was_running = self.status.state == RUNNING
        cmd = self._cmd_text or self.status.command
        self._clear()
        self.slew.reset()
        self._reset_walk()
        if was_running:
            self.status = TaskStatus(FAILED, "", why, cmd)

    def _finish(self, state: str, msg: str, code: str = "") -> TaskStatus:
        if state == FAILED and self._fx is not None:         # a Fetch failure names the stage it happened in and carries a machine-readable code
            stage = self._stage()
            self.fail_code = code or f"failed_{stage.replace(' ', '_')}"
            msg = f"fetch failed while {stage}: {msg}"
        if self._door_skill is not None:              # ended from outside the skill: hand open, arm held
            if not self.door.dry_run:
                self._arm_targets = self._door_skill.stop_targets()
                self._door_residue = self._arm_targets is not None
            self._door_skill = self._door_permit = None
        if self._cmd_text in ("Pick", "Place") and self._last_pose is not None:
            self._site = self._last_pose
        self.status = TaskStatus(state, "", msg, self._cmd_text or self.status.command)
        self._want_grasp = None
        self.slew.reset()
        self._reset_walk()
        return self.status

    def _reset_walk(self) -> None:
        """A command ended or was stopped: the walk is no longer 'established' (path_gate_skip_s, wide diagonal, can_swap_route), so a route submitted
        right after does NOT skip the settle gate."""
        self._walk_t = -1e9
        self._walk_run_s = 0.0

    # ------------------------------------------------------------------ tick
    @staticmethod
    def _to_map(pose, p):
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        return (x + c * p[0] - s * p[1], y + s * p[0] + c * p[1], p[2])

    def _centre_map(self, pose, obj):
        """Map position of the object's CENTRE: the camera sees the near surface, the centre is `object_radius_m` deeper
        along the horizontal line of sight."""
        x, y, z = obj.position_body
        d = math.hypot(x, y) or 1.0
        r = self.cfg.object_radius_m
        return self._to_map(pose, (x + r * x / d, y + r * y / d, z))

    @staticmethod
    def _to_body(pose, p):
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = p[0] - x, p[1] - y
        return (c * dx + s * dy, -s * dx + c * dy, p[2])

    def tick(self, obs: TaskObservation, dt: float) -> TaskOutput:
        """Advance one control step. Never raises: an internal error ends the command as FAILED with base zero."""
        try:
            self._observe(obs)
            out = self._tick(obs, dt)
            self._track_still(obs, out)
            if self._fx is not None and self.busy():
                detail = self.status.message or self.status.phase
                self.status = dataclasses.replace(self.status, phase=self._stage(), message=detail)
                out = dataclasses.replace(out, status=self.status)
            if abs(out.base[0]) > 1e-3 or abs(out.base[1]) > 1e-3:
                self._walk_t = obs.stamp                  # last time a translation was commanded (path_gate_skip_s)
                self._walk_run_s += max(0.0, min(0.5, dt))
            else:
                self._walk_run_s = 0.0                    # the walk is "established" only after an unbroken translation (path_diag_wide_after_s)
        except Exception as exc:  # noqa: BLE001
            self.last_error = traceback.format_exc()      # kept for the run log; the operator sees the one-line status
            self.stop("internal error")
            self._finish(FAILED, f"internal error: {type(exc).__name__}: {exc}")
            out = TaskOutput(ZERO, self._arm_hold(obs), self.status)
        return out

    def _stage(self) -> str:
        """The Fetch stage the operator sees: searching, going, picking, returning, handing over, arm home."""
        if self._phase in ("turn", "go"):
            return "returning" if self._fx.returning else "searching"
        return FETCH_STAGE.get(self._phase, self._phase)

    def _observe(self, obs: TaskObservation) -> None:
        """Fold the newest perception frame into the object memory. Not while an object is held (it is in the hand, not on a table), and
        during a search only the frames taken at a dwell point (still, after the dwell began): a moving camera gives blurred, misplaced points."""
        self._now = obs.stamp
        if obs.pose is None or obs.scene_stamp is None or (self.arm is not None and self.arm.holding) or self._carry is not None:
            return
        fx = self._fx
        if fx is not None and fx.searching and (fx.dwell_t0 is None or obs.scene_stamp < fx.dwell_t0):
            return
        self.memory.observe(obs.scene_stamp, obs.pose, obs.scene)

    def _track_still(self, obs: TaskObservation, out: TaskOutput) -> None:
        """Keep the clock behind `base_still`: restarts whenever the base is commanded or measured to move, or the arm targets change."""
        arm = None if out.arm is None else np.asarray(out.arm.body + out.arm.left + out.arm.right)
        prev, self._prev_arm = self._prev_arm, arm
        arm_moved = (arm is None) != (prev is None) or (arm is not None and float(np.max(np.abs(arm - prev))) > self.cfg.arm_still_rad)
        if any(abs(v) > 1e-6 for v in out.base) or obs.base_speed > self.cfg.still_speed_mps or arm_moved:
            self._quiet_since = None
        elif self._quiet_since is None:
            self._quiet_since = obs.stamp

    def _close_range(self) -> bool:
        """Close-range guard mode: while a pick or place runs, and afterwards until the robot has walked 0.5 m or turned
        ~70 deg away from the table it worked at (so it can leave it)."""
        if self._cmd_text == "Fetch":          # only the pick phases are at the table; the search, the way back and the hand-over are not
            picking = self.busy() and (self._phase in ("settle", "plan", "grasp", "grasp_obj") or (self._phase == "approach" and self._dock == "dock"))
        else:
            picking = self.busy() and self._cmd_text in ("Pick", "Place") and (self._phase != "approach" or self._dock == "dock")
        return picking or self._site is not None

    def grabbing(self) -> bool:
        """A Pick or Place, or a Fetch's walk up to the object and grasp (not its search, way back or hand-over). The obstacle guards are
        off meanwhile (operator 2026-12-14: the space around the robot is checked by eye; STOP stays)."""
        if not self.busy():
            return False
        if self._cmd_text == "Fetch":
            return self._phase in ("approach", "settle", "plan", "grasp", "grasp_obj")
        return self._cmd_text in ("Pick", "Place")

    def _arm_hold(self, obs) -> ArmTargets | None:
        if self.arm is None and self.door is None:
            return None
        return self._arm_targets

    def _tick(self, obs: TaskObservation, dt: float) -> TaskOutput:
        info, self._info = self._info, ""
        if self._carry is not None and self._obj_skill is None:
            self._step_carry(obs)                    # carrying: the arms are held and the grip is checked every tick, whatever runs
        if obs.pose is not None:
            self._last_pose = obs.pose
            if self._site is not None and (math.hypot(obs.pose[0] - self._site[0], obs.pose[1] - self._site[1]) > 0.5
                                           or abs(wrap(obs.pose[2] - self._site[2])) > 1.2):
                self._site = None                    # walked or turned away from the table: back to the normal guard
        if not self.busy():
            return TaskOutput(ZERO, self._arm_hold(obs), self.status, None, approach=self._close_range(), info=info,
                              posture=self._posture_now())
        cfg, now = self.cfg, obs.stamp
        if self._t_phase == 0.0:
            self._t_phase = now
        # pose supervision (every motion phase needs it; the door skill supervises its own pose and runs its own fallback)
        if obs.pose is None and self._phase not in ("door", "door_look"):
            self._nopose_since = self._nopose_since if self._nopose_since is not None else now
            if now - self._nopose_since > cfg.no_pose_s:
                self._finish(FAILED, "pose estimate lost")
            return TaskOutput(ZERO, self._arm_hold(obs), self.status, self._want_grasp, info=info)
        self._nopose_since = None
        # a lasting runner stop ends the command
        if obs.safety_stop:
            self._blocked_since = self._blocked_since if self._blocked_since is not None else now
            if now - self._blocked_since > cfg.blocked_s and self._phase in ("turn", "go", "path", "approach", "walk"):
                self._finish(FAILED, "blocked: the safety layer has stopped the robot")
        else:
            self._blocked_since = None
        if not self.busy():
            return TaskOutput(ZERO, self._arm_hold(obs), self.status, None, info=info)

        limit = PHASE_TIMEOUT_S.get(self._phase)
        if limit is not None and now - self._t_phase > limit:
            self._finish(FAILED, f"timed out in {self._phase} after {limit:.0f} s")
            return TaskOutput(ZERO, self._arm_hold(obs), self.status, None, info=info)
        handler = getattr(self, f"_p_{self._phase}")
        want, arm = handler(obs, dt)
        self._last_walk = (want[0], want[1])
        if self._phase in ("path", "go"):
            self._note_cut_cell(obs)
        nm = self._no_motion(obs, want) if self.busy() else ""
        if nm:
            self._finish(FAILED, nm)
            return TaskOutput(ZERO, self._arm_hold(obs), self.status, None, info=info)
        if self._phase in ("door", "door_look") or self._cmd_text == "OpenDoor" or (self.cfg.min_walk_mps > 0 and self._cmd_text in WALKING_COMMANDS):
            base = tuple(want) if self.busy() else ZERO   # no Slew: the skill's 0 / >= min-walk rule and its stops must arrive as sent
            self.slew.reset()                               # (the runtime's acceleration ramp still applies)
        else:
            base = self.slew(want, dt) if self.busy() else ZERO
        if not self.busy():
            self.slew.reset()
        brake, self._brake = getattr(self, "_brake", False), False
        if brake:
            base = ZERO
        return TaskOutput(base, arm if arm is not None else self._arm_hold(obs), self.status, self._want_grasp,
                          approach=self._close_range(), info=info, posture=self._posture_now(), brake=brake)

    # ------------------------------------------------------------------ phases
    def _next(self, obs) -> None:
        """Pop the finished step; start the next or finish the command."""
        self._steps.pop(0)
        self._t_phase = obs.stamp
        self._still_since = None
        if not self._steps and self.cfg.min_walk_mps > 0.0 and self._cmd_text in ("Move", "Route"):
            self._steps = [("stop_settle",)]                       # SUCCEEDED only once the robot has stopped (the settled pose counts)
            self._settle_hist = []
            self._phase = "stop_settle"
            self.status = TaskStatus(RUNNING, self._phase, "", self._cmd_text)
            return
        if not self._steps:
            self._finish(SUCCEEDED, self._done_message())
            return
        self._phase = self._steps[0][0]
        self.status = TaskStatus(RUNNING, self._phase, "", self._cmd_text)

    def _done_message(self) -> str:
        c = self._cmd_text
        if c == "Pick" and self._target:
            return f"picked the {self._target[1]} {self._target[0]}"
        if c == "Fetch":
            return f"handed over the {self._fx.cmd.color + ' ' if self._fx.cmd.color else ''}{self._fx.cmd.label}"
        return {"Move": "arrived" + getattr(self, "_done_note", ""), "Route": "route done" + getattr(self, "_done_note", ""),
                "Turn": "turned", "Place": "placed", "OpenDoor": "door opened", "Release": "released"}.get(c, "done")

    def _lim(self):
        return self._servo_lim if self._cmd_text in WALKING_COMMANDS and getattr(self, "_servo_lim", None) is not None else self.cfg.servo

    def _p_stop_settle(self, obs, dt):
        """Zero command; the task ends when the smoothed pose speed (over 0.5 s) stayed below settle_speed_mps for settle_s, or after
        settle_timeout_s. The final message reports the SETTLED pose's distance to the goal."""
        cfg = self.cfg
        h = self._settle_hist
        h.append((obs.stamp, obs.pose[0], obs.pose[1]))
        while len(h) > 2 and h[1][0] <= obs.stamp - 0.5:
            h.pop(0)
        sp = math.hypot(h[-1][1] - h[0][1], h[-1][2] - h[0][2]) / max(h[-1][0] - h[0][0], 1e-3) if len(h) >= 2 and h[-1][0] - h[0][0] >= 0.25 else math.inf
        if sp <= cfg.settle_speed_mps:
            self._still_since = self._still_since if self._still_since is not None else obs.stamp
        else:
            self._still_since = None
        settled = self._still_since is not None and obs.stamp - self._still_since >= cfg.settle_s
        if settled or obs.stamp - self._t_phase >= cfg.settle_timeout_s:
            goal = getattr(self, "_final_goal", None)
            d = "" if goal is None else f", settled {math.dist(obs.pose[:2], goal):.2f} m from the goal"
            note = "" if settled else f" (not settled after {cfg.settle_timeout_s:.0f} s: {sp:.2f} m/s)"
            self._steps = []
            self._finish(SUCCEEDED, self._done_message() + d + note)
        return ZERO, None

    def _p_turn(self, obs, dt):
        floored = self.cfg.min_walk_mps > 0.0 and self._cmd_text in WALKING_COMMANDS
        if not floored:
            want, done = turn_to(obs.pose, self._steps[0][1], self._lim())
            if done:
                self._next(obs)
            return want, None
        # closed loop on the localizer heading (gait_summary: SONIC's open-loop turns fall 9-21 deg short and creep at the end)
        cfg = self.cfg
        goal = self._steps[0][1]
        err = wrap(goal - obs.pose[2])
        if getattr(self, "_turn_key", None) != (goal, self._t_phase):
            self._turn_key, self._turn_prog = (goal, self._t_phase), (obs.stamp, abs(err))
        t_p, e_p = self._turn_prog
        if abs(err) < e_p - math.radians(1.0):
            self._turn_prog = (obs.stamp, abs(err))
        creeping = abs(err) <= cfg.turn_creep_tol_rad and obs.stamp - self._turn_prog[0] >= cfg.turn_creep_s
        lim = self._lim()
        wz = max(-lim.wz_max, min(lim.wz_max, lim.k_yaw * err))
        ant = min(cfg.turn_anticipate_max_rad, cfg.turn_anticipate_s * abs(wz)) if cfg.turn_anticipate_s > 0.0 else 0.0
        if abs(err) <= cfg.turn_tol_rad + ant or creeping:
            self._turn_note = f" (turn ended {math.degrees(err):+.0f} deg off: creeping)" if creeping and abs(err) > cfg.turn_tol_rad else ""
            self._brake = cfg.arrival_brake == "idle"                       # stand still (IDLE) before the leg
            self.why = "turn:done err %.2f (anticipate %.2f, creeping %s)" % (err, ant, creeping)
            self._next(obs)
            return ZERO, None
        if obs.stamp - self._t_phase > cfg.turn_timeout_s:
            self._finish(FAILED, f"turn in place did not converge: {math.degrees(err):+.0f} deg off after {cfg.turn_timeout_s:.0f} s")
            return ZERO, None
        if cfg.min_turn_wz > 0.0:
            wz = math.copysign(max(abs(wz), min(cfg.min_turn_wz, lim.wz_max)), err)   # SONIC: a real yaw rate, not a tiny command (R27)
        self.why = "turn:in place err %.2f wz %.2f" % (err, wz)
        return (0.0, 0.0, wz), None

    def _yaw_rate_now(self, obs) -> float | None:
        """IMU yaw rate when the observation has it, else the localizer yaw difference since the last call (None on the first call)."""
        if obs.yaw_rate is not None and math.isfinite(obs.yaw_rate):
            self._gate_prev = None
            return abs(float(obs.yaw_rate))
        prev, self._gate_prev = getattr(self, "_gate_prev", None), (obs.stamp, obs.pose[2])
        if prev is None or not (1e-3 < obs.stamp - prev[0] <= 0.5):
            return None
        return abs(wrap(obs.pose[2] - prev[1])) / (obs.stamp - prev[0])

    def _settle_gate(self, obs, hold: float, yaw: float):
        """Before a floored leg: None = go, else the (zero) command while the robot settles. Fails the task after the timeout (loudly)."""
        cfg = self.cfg
        if cfg.settle_gate_hold_s <= 0.0:
            return None
        g = getattr(self, "_gate", None)
        if g is None or g["leg"] != (self._steps[0], self._t_phase):
            g = self._gate = {"leg": (self._steps[0], self._t_phase), "t0": obs.stamp, "calm": None, "rate": None}
        rate = self._yaw_rate_now(obs)
        herr = abs(wrap(hold - yaw))
        g["rate"] = rate
        if rate is not None and rate < cfg.settle_gate_yaw_rate and herr <= cfg.settle_gate_heading_tol_rad:
            g["calm"] = g["calm"] if g["calm"] is not None else obs.stamp
            if obs.stamp - g["calm"] >= cfg.settle_gate_hold_s:
                self._gate = None
                return None
        else:
            g["calm"] = None
        if obs.stamp - g["t0"] >= cfg.settle_gate_timeout_s:
            self._gate = None
            r = "unknown" if rate is None else f"{rate:.2f} rad/s"
            self._finish(FAILED, f"settle gate: the robot did not settle before the walk in {cfg.settle_gate_timeout_s:.0f} s "
                                 f"(yaw rate {r}, limit {cfg.settle_gate_yaw_rate:.2f}; heading error {math.degrees(herr):.0f} deg, "
                                 f"limit {math.degrees(cfg.settle_gate_heading_tol_rad):.0f}); not walking")
            return ZERO
        return ZERO

    def _no_motion(self, obs, want) -> str:
        """R27: commanded but not moving. Uses the LOCALIZER pose (obs.pose), never the commands."""
        cfg = self.cfg
        if cfg.no_motion_s <= 0.0 or obs.pose is None or self._phase not in ("turn", "go", "path") or \
                (abs(want[0]) < 1e-6 and abs(want[1]) < 1e-6 and abs(want[2]) < 1e-6):
            self._nm = None
            return ""
        x, y, yaw = obs.pose
        if getattr(self, "_nm", None) is None:
            self._nm = (obs.stamp, x, y, yaw)
            return ""
        t0, x0, y0, yaw0 = self._nm
        moved, turned = math.hypot(x - x0, y - y0), abs(wrap(yaw - yaw0))
        if moved >= cfg.no_motion_m or turned >= cfg.no_motion_rad:
            self._nm = (obs.stamp, x, y, yaw)
            return ""
        limit = cfg.no_motion_s
        if cfg.no_motion_stage_cut_extra_s > 0.0 and self.stage_cut is not None:
            limit += cfg.no_motion_stage_cut_extra_s       # the obstacle stage is cutting the walk: the goal service's early replan goes first
        if obs.stamp - t0 >= limit:
            out = getattr(self, "last_guard_out", None)
            g = "" if out is None else f"; guard sent ({out[0]:+.2f}, {out[1]:+.2f}, {out[2]:+.2f})"
            return (f"no motion: commanded ({want[0]:+.2f} m/s, {want[2]:+.2f} rad/s) for {obs.stamp - t0:.1f} s in {self._phase}, "
                    f"the pose moved {moved:.2f} m / {math.degrees(turned):.0f} deg{g}")
        return ""

    def _p_go(self, obs, dt):
        _, goal, hold = self._steps[0]
        x, y, yaw = obs.pose
        ux, uy = math.cos(hold), math.sin(hold)
        along = (goal[0] - x) * ux + (goal[1] - y) * uy
        lateral = -(goal[0] - x) * uy + (goal[1] - y) * ux
        speed = self.cfg.min_walk_mps
        self._slow_now = self.cfg.slow_segment_mps > 0.0 and along <= self.cfg.slow_segment_m + self.stop_lead(self.cfg.slow_segment_mps)
        if self._slow_now:
            speed = self.cfg.slow_segment_mps
        if self.cfg.min_walk_mps > 0.0 and along <= self.stop_lead(speed):
            # along-track arrival: at the gait floor the robot cannot creep onto the point; once it is level with the goal (minus the
            # stopping lead) it has arrived, whatever the sideways error (reported). Turning back for a point behind it made "go forward
            # 1.2 m" run 60 s in stop-and-go bursts (Isaac S2).
            self._done_note = f" ({lateral:+.2f} m sideways)" if abs(lateral) > 0.15 else ""
            self._brake = self.cfg.arrival_brake == "idle"              # IDLE at once (a route leg too: the turn starts from standing)
            self._final_goal = goal
            self._next(obs)
            return ZERO, None
        gap_bias = 0.0
        if obs.gap_y is not None and abs(obs.gap_y) <= self.cfg.gap_max_offset_m:
            # an open doorway ahead: steer toward its centre line (heading bias) and walk at the slowest gait
            gap_bias = max(-self.cfg.gap_max_bias_rad, min(self.cfg.gap_max_bias_rad, math.atan2(obs.gap_y, self.cfg.gap_lookahead_m)))
            self._in_gap = True
        else:
            self._in_gap = False
        if self.cfg.min_walk_mps > 0.0:
            # closed-loop line following at the gait floor (Isaac R20 S10: 2.15 m legs ended 0.24-0.46 m off their line): the line is fixed
            # at the start of the leg; heading reference = line heading + atan2(-cross-track, lookahead) (+ the doorway bias)
            key = (goal, hold)
            if getattr(self, "_go_line", None) is None or self._go_line[0] != key:
                if abs(wrap(hold - yaw)) > self.cfg.leg_heading_tol_rad and not getattr(self, "_leg_turned", False):
                    # the heading drifted since the turn (SONIC does not hold yaw at rest): turn again before walking this leg
                    self._leg_turned = True
                    self._steps.insert(0, ("turn", hold))
                    self._phase = "turn"
                    self._t_phase = obs.stamp
                    self.status = TaskStatus(RUNNING, "turn", "", self._cmd_text)
                    return ZERO, None
                gate = self._settle_gate(obs, hold, yaw)
                if gate is not None:
                    return gate, None                                   # still settling (zero command), or the task just failed
                self._leg_turned = False
                self._go_line = (key, (x, y))
                self._ct_int = 0.0
                self._walk_go_t0 = None
            x0, y0 = self._go_line[1]
            e = -(x - x0) * uy + (y - y0) * ux                       # robot's left offset from the line
            # integral term (clipped): a steady sideways drift of the gait needs a steady heading offset, which P alone leaves as error
            self._ct_int = max(-self.cfg.line_int_max_rad, min(self.cfg.line_int_max_rad, self._ct_int - self.cfg.line_ki * e * dt))
            psi = wrap(hold + max(-self.cfg.line_ct_max_rad, min(self.cfg.line_ct_max_rad, math.atan2(-e, self.cfg.line_lookahead_m))) + self._ct_int + gap_bias + self.cfg.heading_bias_rad)
            err = wrap(psi - yaw)
            wz_raw = self.cfg.servo.k_yaw * err
            wz = max(-self.cfg.servo.wz_max, min(self.cfg.servo.wz_max, wz_raw))
            turning = abs(err) > self.cfg.servo.turn_first_rad
            t0 = getattr(self, "_walk_go_t0", None)
            if (turning and t0 is not None and obs.stamp - t0 < self.cfg.walk_hold_s and abs(err) <= self.cfg.walk_hold_hard_err_rad):
                turning = False                                         # MINIMUM WALK HOLD: no walk -> turn toggle in the first walk_hold_s
                self.line_hold = {"t": obs.stamp, "err": round(err, 3), "since_walk_s": round(obs.stamp - t0, 2)}
            # R22 (c): per-tick cross-track trace (numbers in line_trace, a compact copy in status.message) so a run log tells whether the
            # heading command saturates (wz_sat / int_sat) or SONIC does not follow it (heading error stays while wz is not saturated)
            self.line_trace = {"t": obs.stamp, "ct_m": round(e, 3), "int_rad": round(self._ct_int, 3), "psi_cmd": round(psi, 3),
                               "yaw": round(yaw, 3), "head_err": round(err, 3), "wz": round(wz, 3), "wz_sat": abs(wz_raw) > self.cfg.servo.wz_max,
                               "int_sat": abs(self._ct_int) >= self.cfg.line_int_max_rad - 1e-9, "turning": turning, "gap_bias": round(gap_bias, 3)}
            tr = self.line_trace
            self.status = dataclasses.replace(self.status, message=(
                f"line ct {tr['ct_m']:+.2f} m int {tr['int_rad']:+.2f}{'*' if tr['int_sat'] else ''} psi {tr['psi_cmd']:+.2f} "
                f"yaw {tr['yaw']:+.2f} wz {tr['wz']:+.2f}{'*' if tr['wz_sat'] else ''}{' turn' if turning else ''}"))
            if turning:
                self._walk_go_t0 = None                                # a real turn in place: the next walk starts a new hold
                return (0.0, 0.0, wz), None                            # turn in place first
            if getattr(self, "_walk_go_t0", None) is None:
                self._walk_go_t0 = obs.stamp
            return (speed, 0.0, wz), None
        hold = wrap(hold + gap_bias)
        want, done = go_to_point(obs.pose, goal, self._lim(), hold_yaw=hold)
        if done:
            self._next(obs)
            return ZERO, None
        return self._floor(want), None                 # gait floor: 0 or >= min_walk (the taper near the goal -> stop_lead_m)

    def _p_path(self, obs, dt):
        """Pure-pursuit walk along the whole polyline (see ExecutorConfig.path_*). Command: (vx, vy) of min_walk_mps toward the carrot in the
        body frame (direction error clamped to +-path_diag_max_rad, vx > 0), wz = k_yaw * heading error to the carrot (capped at servo.wz_max).
        Above walk_hold_hard_err_rad the robot turns in place (hysteresis path_resume_err_rad + the settle gate); the end is an IDLE brake."""
        cfg = self.cfg
        poly = self._steps[0][1]
        x, y, yaw = obs.pose
        pp = self._pp
        if pp is None or pp["poly"] is not poly:
            walking = cfg.path_gate_skip_s > 0.0 and obs.stamp - getattr(self, "_walk_t", -1e9) <= cfg.path_gate_skip_s
            pp = self._pp = {"poly": poly, "cum": self._poly_cum(poly), "k": 0, "ct_int": 0.0, "turning": False, "gate": not walking, "face": yaw,   # a replan while WALKING does not stand the robot still
                             "diag": cfg.path_diag_max_rad, "wz_last": 0.0}
            self._avoid_reset()
        cum, n = pp["cum"], len(poly) - 1
        dl = self._diag_limit(pp, dt)                                          # the diagonal allowed NOW (state dependent, ramped)

        def proj(i):
            a, b = poly[i], poly[i + 1]
            dx, dy = b[0] - a[0], b[1] - a[1]
            L2 = dx * dx + dy * dy
            t = ((x - a[0]) * dx + (y - a[1]) * dy) / L2
            tc = max(0.0, min(1.0, t))
            return math.hypot(x - a[0] - tc * dx, y - a[1] - tc * dy), t

        k = pp["k"]
        while k < n - 1 and proj(k)[1] >= 1.0:
            k += 1
        if k < n - 1 and proj(k + 1)[0] < proj(k)[0]:
            k += 1
        pp["k"] = k
        d_k, t_k = proj(k)
        s_rob = cum[k] + max(0.0, min(1.0, t_k)) * (cum[k + 1] - cum[k])
        total = cum[-1]
        goal = poly[-1]
        a, b = poly[k], poly[k + 1]
        h_k = math.atan2(b[1] - a[1], b[0] - a[0])
        speed = cfg.min_walk_mps
        along = (goal[0] - x) * math.cos(h_k) + (goal[1] - y) * math.sin(h_k) if k == n - 1 else math.inf
        if along <= self.stop_lead(speed) or math.dist((x, y), goal) <= self.stop_lead(speed):
            h_last = h_k if k == n - 1 else math.atan2(goal[1] - poly[-2][1], goal[0] - poly[-2][0])
            lateral = -(goal[0] - x) * math.sin(h_last) + (goal[1] - y) * math.cos(h_last)
            self._done_note = f" ({lateral:+.2f} m sideways)" if abs(lateral) > 0.15 else ""
            self._brake = cfg.arrival_brake == "idle"
            self._final_goal = goal
            self._pp = None
            self.why = "path:arrive (end brake)"
            self._next(obs)
            return ZERO, None
        e = -(x - a[0]) * math.sin(h_k) + (y - a[1]) * math.cos(h_k)           # left offset from the current segment
        av_on = cfg.avoid_enabled and getattr(self, "_avoid", None) is not None and self._avoid.active
        if not av_on:                                                          # frozen while steering around something (it would push back across it)
            pp["ct_int"] = max(-cfg.line_int_max_rad, min(cfg.line_int_max_rad, pp["ct_int"] - cfg.line_ki * e * dt))
        carrot, h_c = self._poly_point(poly, cum, s_rob + cfg.path_lookahead_m)
        if total - s_rob < cfg.path_final_hold_m:
            direction = h_k                                                    # near the end: hold the last segment, do not swing at the goal
        else:
            direction = math.atan2(carrot[1] - y, carrot[0] - x)
            bound = cfg.line_ct_max_rad + abs(wrap(h_c - h_k))                 # sideways part capped like the leg law, plus the corner ahead
            direction = h_k + max(-bound, min(bound, wrap(direction - h_k)))
        gap_bias = 0.0
        if obs.gap_y is not None and abs(obs.gap_y) <= cfg.gap_max_offset_m:
            gap_bias = max(-cfg.gap_max_bias_rad, min(cfg.gap_max_bias_rad, math.atan2(obs.gap_y, cfg.gap_lookahead_m)))
        psi0 = wrap(direction + pp["ct_int"] + gap_bias + cfg.heading_bias_rad)
        avoid_bias, psi_ref = 0.0, psi0
        if cfg.avoid_enabled and total - s_rob >= cfg.path_final_hold_m:       # not near the goal (it may stand next to an obstacle)
            # while an avoidance is in effect the line-return pull of the carrot is off: the reference is the route direction itself, so the
            # robot is not pulled back across the cells it is steering around; it returns to the line after the hold (LocalAvoid.active)
            psi_line = wrap(h_k + pp["ct_int"] + gap_bias + cfg.heading_bias_rad)
            av = getattr(self, "_avoid", None)
            was = av is not None and av.active
            gdir = wrap(math.atan2(goal[1] - y, goal[0] - x) - h_k)
            avoid_bias = self._avoid_step(obs, wrap((psi_line if was else psi0) - yaw), dt, total - s_rob, 0 if abs(gdir) < 0.05 else (1 if gdir > 0 else -1), dl)
            if self._avoid is not None and self._avoid.active:
                psi_ref = psi_line
        else:
            self.avoid_status = None
        psi = wrap(psi_ref + cfg.avoid_yaw_share * avoid_bias)                 # the body yaws toward this ...
        err = wrap(psi - yaw)
        err_walk = wrap(psi_ref + avoid_bias - yaw)                            # ... the walk direction (diagonal) uses the full bias
        lim = self._lim()
        k_path = cfg.path_k_yaw if cfg.path_k_yaw > 0.0 else cfg.servo.k_yaw
        wz = max(-cfg.servo.wz_max, min(cfg.servo.wz_max, k_path * err))
        # the HARD in-place test is made on a FACING reference that follows the carrot direction no faster than the body can turn (wz_max): a
        # corner swings the carrot direction faster than that, and the body must not stop for it (the diagonal walk covers the difference); a
        # real lag (the body does not follow the yaw command) still shows as err_face > walk_hold_hard_err_rad
        # (the avoidance bias steers the walk but never starts an in-place turn: the hard tests use the heading WITHOUT it)
        pp["face"] = wrap(pp["face"] + max(-cfg.servo.wz_max * dt, min(cfg.servo.wz_max * dt, wrap(psi_ref - pp["face"]))))
        err_face = wrap(pp["face"] - yaw)
        hard = max(abs(err_face) - cfg.walk_hold_hard_err_rad, abs(wrap(psi_ref - yaw)) - cfg.path_hard_dir_err_rad)
        if not pp["turning"] and hard > 0.0 and cfg.path_hard_turn:
            pp["turning"] = True                                               # HARD: turn in place at once
        elif pp["turning"] and abs(err_face) <= cfg.path_resume_err_rad and abs(err) <= cfg.path_hard_dir_err_rad:
            pp["turning"], pp["gate"], pp["face"] = False, True, yaw
        pp["wz_last"] = wz
        self.line_trace = {"t": obs.stamp, "ct_m": round(e, 3), "int_rad": round(pp["ct_int"], 3), "psi_cmd": round(psi, 3), "yaw": round(yaw, 3),
                           "head_err": round(err, 3), "wz": round(wz, 3), "wz_sat": abs(k_path * err) > cfg.servo.wz_max,
                           "int_sat": abs(pp["ct_int"]) >= cfg.line_int_max_rad - 1e-9, "turning": pp["turning"], "gap_bias": round(gap_bias, 3), "avoid_bias": round(avoid_bias, 3),
                           "diag_lim": round(dl, 3), "seg": k, "s_m": round(s_rob, 2), "left_m": round(total - s_rob, 2)}
        tr = self.line_trace
        self.status = dataclasses.replace(self.status, message=(
            f"path seg {k + 1}/{n} {tr['left_m']:.1f} m left ct {tr['ct_m']:+.2f} m err {tr['head_err']:+.2f} wz {tr['wz']:+.2f}{' turn' if pp['turning'] else ''}"))
        if pp["turning"]:
            if cfg.min_turn_wz > 0.0:
                wz = math.copysign(max(abs(wz), min(cfg.min_turn_wz, lim.wz_max)), err)
            self.why = "path:HARD_TURN in place (err_face %.2f err %.2f)" % (err_face, err)
            return (0.0, 0.0, wz), None
        if pp["gate"]:
            g = self._settle_gate(obs, yaw, yaw)                               # yaw-rate calm only: the heading error is walked off, not gated
            if g is not None:
                gg = getattr(self, "_gate", None) or {}
                self.why = "path:SETTLE_GATE waiting (yaw_rate %s, calm_since %s, waited %.1f s)" % (gg.get("rate"), gg.get("calm"), obs.stamp - gg.get("t0", obs.stamp))
                return g, None
            pp["gate"] = False
        d = max(-dl, min(dl, err_walk)) if cfg.path_diagonal else 0.0
        self.why = "path:walk d=%.2f err=%.2f wz=%.2f" % (d, err_walk, wz)
        return (speed * math.cos(d), speed * math.sin(d), wz), None

    _walk_run_s = 0.0             # seconds of unbroken translation command
    swaps = 0                      # seamless route swaps done (update_route), for the status
    last_swap = None               # {"t", "why", "k", "dist_m", "avoid"} of the last swap
    why = ""                      # diagnostics: the branch that produced the last base command (set in _p_path / _p_turn)
    avoid_status = None            # local avoidance state of the last path tick (dict) or None; read by the gateway status

    def _avoid_reset(self) -> None:
        self._avoid = None
        self.avoid_status = None

    def _diag_limit(self, pp, dt: float) -> float:
        """Diagonal limit of this tick (rad). path_diag_max_rad, rising toward path_diag_wide_rad only while the walk is established (unbroken
        translation >= path_diag_wide_after_s, not turning / gated) and the last yaw-rate command was small (<= path_diag_wide_wz); capped by the
        permit's vy envelope at the walking speed (asin(vy_max / speed); vx = speed cos d stays > 0). Rate limited both ways (down twice as fast)."""
        c = self.cfg
        base = c.path_diag_max_rad
        cur = pp.get("diag", base)
        target = base
        if c.path_diagonal and c.path_diag_wide_rad > base + 1e-9 and c.min_walk_mps > 0.0:
            permit = getattr(self, "_nav_permit", None)
            vy_cap = permit.vy_max if permit is not None else c.path_vy_max_mps
            env = math.asin(max(0.0, min(1.0, vy_cap / c.min_walk_mps)))
            top = min(c.path_diag_wide_rad, max(base, env))
            if (self._walk_run_s >= c.path_diag_wide_after_s and abs(pp.get("wz_last", 0.0)) <= c.path_diag_wide_wz
                    and not pp.get("turning") and not pp.get("gate")):
                target = top
        dt = dt if 0.0 < dt <= 1.0 else 0.05
        up, down = c.path_diag_wide_rate * dt, 2.0 * c.path_diag_wide_rate * dt
        cur += max(-down, min(up, target - cur))
        cur = max(base, min(max(base, c.path_diag_wide_rad), cur))
        pp["diag"] = cur
        return cur

    def _avoid_step(self, obs, d0: float, dt: float, remaining: float, goal_side: int = 0, diag: float | None = None) -> float:
        from humanoid_arc_bme.onboard.nav.local_avoid import LocalAvoid
        cfg = self.cfg
        av = getattr(self, "_avoid", None)
        if av is None:
            av = self._avoid = LocalAvoid(cfg.avoid_config(enabled=True))
        try:
            bias = av.update(obs.cells, d0, dt, obs.stamp, remaining, goal_side, diag)
        except Exception:  # noqa: BLE001 - steering is a hint: a failure is no steering, never a crash of the follower
            av.reset()
            self.avoid_status = None
            return 0.0
        st = dict(av.status)
        cell = st.pop("cell", None)
        st["cell"] = None
        if cell is not None and obs.pose is not None:                  # nearest blocking cell in odom (for the goal service's early replan)
            px, py, pyaw = obs.pose
            cs, sn = math.cos(pyaw), math.sin(pyaw)
            st["cell"] = [round(px + cs * cell[0] - sn * cell[1], 3), round(py + sn * cell[0] + cs * cell[1], 3)]
        self.avoid_status = st
        return bias

    # ---- the obstacle stage's cut (reported by the autonomy loop: the stage runs downstream of the executor, in the runtime)
    STAGE_CUT_REASONS = ("stopdist", "blocked", "hold", "release_hold")
    stage_cut = None               # {"reason", "cut_s", "cell"[odom]} while the stage holds the walk at zero for an obstacle, else None (gateway status)
    _sc_t0 = None
    _last_walk = None              # (vx, vy) the executor last asked for; the stage cut only counts while it wants to walk

    def note_stage(self, info, now: float) -> None:
        """info: the runtime's obstacle_info dict (reason, scale, ...) of the tick that just ran, now: the observation stamp. Records how long the stage
        has been cutting the walk to zero while the executor wants to walk (phase path / go). Pure bookkeeping: it changes no command."""
        try:
            lw = self._last_walk
            cut = (isinstance(info, dict) and info.get("reason") in self.STAGE_CUT_REASONS and (info.get("scale") or 0.0) <= 0.0
                   and info.get("direction", 1) != -1 and self.busy() and self._phase in ("path", "go") and lw is not None
                   and math.hypot(lw[0], lw[1]) > 1e-6)
        except Exception:  # noqa: BLE001
            cut = False
        if not cut:
            self._sc_t0, self.stage_cut = None, None
            return
        self._sc_t0 = self._sc_t0 if self._sc_t0 is not None else now
        cell = None
        av = self.avoid_status
        if isinstance(av, dict) and av.get("cell") is not None:
            cell = av["cell"]
        elif getattr(self, "_cut_cell", None) is not None:
            cell = self._cut_cell
        self.stage_cut = {"reason": str(info.get("reason")), "cut_s": round(now - self._sc_t0, 3), "cell": cell}

    def _note_cut_cell(self, obs) -> None:
        """Nearest cell in the walk corridor (odom) of this tick, for the stage-cut report when the avoidance layer is off."""
        self._cut_cell = None
        cells = getattr(obs, "cells", None)
        if cells is None or obs.pose is None or len(cells) == 0:
            return
        c = np.asarray(cells, dtype=float).reshape(-1, 2)
        m = (c[:, 0] > 0.0) & (np.abs(c[:, 1]) <= 0.45)
        if not m.any():
            return
        i = int(np.argmin(np.where(m, c[:, 0], np.inf)))
        px, py, pyaw = obs.pose
        cs, sn = math.cos(pyaw), math.sin(pyaw)
        self._cut_cell = [round(px + cs * c[i, 0] - sn * c[i, 1], 3), round(py + sn * c[i, 0] + cs * c[i, 1], 3)]

    def _find_target(self, obs):
        """The scene object that is the target: same label and colour, nearest to the target's predicted position."""
        label, color, pos = self._target
        pred = self._to_body(obs.pose, pos)
        best, bd = None, self.cfg.match_radius_m
        for o in obs.scene:
            if o.label == label and (color is None or o.color == color):
                d = math.dist(o.position_body[:2], pred[:2])
                if d <= bd:
                    best, bd = o, d
        return best

    def _remembered(self, obs) -> bool:
        """Fetch: the memory still holds the target (the object memory drops an object that is missing from n frames in view)."""
        if self._fx is None:
            return False
        label, color, pos = self._target
        reach = self.cfg.match_radius_m + self.cfg.object_radius_m      # the target is the centre, the memory holds the camera-side surface
        return any(e.label == label and e.color == color and math.dist(e.xyz[:2], pos[:2]) <= reach for e in self.memory.confirmed(obs.stamp))

    def _p_approach(self, obs, dt):
        cfg = self.cfg
        seen = self._find_target(obs)
        if seen is not None:
            self._lost_since = None
            label, color, _ = self._target
            self._target = (label, color, self._centre_map(obs.pose, seen))   # refresh from the camera
        elif self._remembered(obs):
            self._lost_since = None            # out of view (the robot is turning toward it): the memory still holds it
        else:
            self._lost_since = self._lost_since if self._lost_since is not None else obs.stamp
            if obs.stamp - self._lost_since > cfg.lost_target_s:
                self._finish(FAILED, "lost sight of the object")
                return ZERO, None
        tx, ty, _ = self._target[2]
        x, y, yaw = obs.pose
        dist = math.hypot(tx - x, ty - y)
        if dist > cfg.max_standoff_walk_m:
            self._finish(FAILED, f"the object is {dist:.1f} m away: too far")
            return ZERO, None
        if self._dock_bearing is None:
            self._dock_bearing = math.atan2(ty - y, tx - x)      # the docking axis is fixed by the first line of sight
        bearing = self._dock_bearing
        # Final spot P: the object's centre at (reach_x, +-reach_y) in the body frame, i.e. distance `rho` from the object
        # along the line of sight and a heading turned by the offset angle toward the arm side. Docking in three steps so
        # the robot never rotates next to the table: walk to an entry point `dock_entry_m` short of P along the final
        # heading, square up there in free space, then drive straight in (close-range guard mode).
        sgn = 1.0 if self._side == "left" else -1.0
        rx, ry = self._reach()
        rho = math.hypot(rx, ry)
        yaw_goal = wrap(bearing - sgn * math.atan2(ry, rx))
        p = (tx - rho * math.cos(bearing), ty - rho * math.sin(bearing))
        u = (math.cos(yaw_goal), math.sin(yaw_goal))
        entry = (p[0] - cfg.dock_entry_m * u[0], p[1] - cfg.dock_entry_m * u[1])
        if self._dock == "entry":
            entry_tol = max(2 * cfg.servo.pos_tol, self._lim().pos_tol + 0.02)    # at the gait floor go_to_point stops stop_lead_m early
            if math.dist((x, y), entry) <= entry_tol or math.dist((x, y), p) <= cfg.dock_entry_m:
                self._dock = "align"
            else:
                want, _ = go_to_point(obs.pose, entry, self._lim())
                want = self._floor(want)
                return want, None
        if self._dock == "align":
            want, done = turn_to(obs.pose, yaw_goal, self._lim())
            if done:
                self._dock = "dock"
            return want, None
        # straight-in: judge progress ALONG the final heading; the sideways error cannot be corrected without vy, so it is
        # only checked (the arm's reach tolerates a few centimetres, not more)
        dx, dy = p[0] - x, p[1] - y
        along = dx * u[0] + dy * u[1]
        lateral = -dx * u[1] + dy * u[0]
        lead = cfg.stop_lead_m if cfg.min_walk_mps > 0.0 else 0.0     # at the gait floor: stop early by the stopping distance
        if along <= cfg.reach_tol_m + lead:
            if abs(lateral) > cfg.max_lateral_m:
                self._finish(FAILED, f"could not line up with the object ({lateral:+.2f} m sideways)")
                return ZERO_CMD, None
            self._steps = ([("settle",), ("plan",), ("grasp",)] if self.cfg.pick_skill == "arm_task" else [("settle",), ("grasp_obj",)]) \
                + (self._fetch_tail() if self._fx is not None else [])
            self._phase, self._t_phase, self._still_since = "settle", obs.stamp, None
            self.status = TaskStatus(RUNNING, "settle", "", self._cmd_text)
            return ZERO_CMD, None
        ahead = (x + along * u[0], y + along * u[1])
        want, _ = go_to_point(obs.pose, ahead, self._lim(), hold_yaw=yaw_goal)
        want = self._floor(want)
        return want, None

    def _p_settle(self, obs, dt):
        """Stand still for `still_s` before the arm moves."""
        if obs.base_speed <= self.cfg.still_speed_mps and not obs.safety_stop:
            self._still_since = self._still_since if self._still_since is not None else obs.stamp
            if obs.stamp - self._still_since >= self.cfg.still_s:
                self._next(obs)
        else:
            self._still_since = None
        return ZERO, None

    def _p_plan(self, obs, dt):
        """Ask the pipeline for grasp candidates; choose one (or the geometric default after `grasp_wait_s`)."""
        self._want_grasp = self._target[0]
        seen = self._find_target(obs)
        if seen is None:
            if obs.stamp - self._t_phase > self.cfg.lost_target_s:
                self._finish(FAILED, "lost sight of the object")
            return ZERO, None
        centre = self._to_body(obs.pose, self._target[2])       # the object's centre in the body frame
        pose = choose_grasp(obs.grasp_candidates, centre, self.cfg.palm_to_pinch_m, self.cfg.grasp_gate_m)
        if pose is None and obs.stamp - self._t_phase >= self.cfg.grasp_wait_s:
            pose = Pose(tuple(centre))                          # the geometric default: pinch point at the centre
        if pose is not None:
            x, y, z = pose.position
            self._grasp = Pose((x, y, z - self.cfg.pelvis_height_m), pose.quat)   # body (ground) frame -> pelvis frame
            self._pick_z = float(self._grasp.position[2])
            self._want_grasp = None
            self._next(obs)
        return ZERO, None

    def _flags(self, obs) -> dict:
        return {"estop_clear": obs.safe, "safety_ok": obs.safe and not obs.safety_stop, "pose_ok": obs.pose is not None,
                "base_stopped": obs.base_speed <= self.cfg.still_speed_mps, "object_visible": True}

    def _arm_step(self, obs, started: bool):
        if obs.joints is None:
            self._finish(FAILED, "joint state unavailable")
            return None
        res = self.arm.step(obs.stamp, obs.joints, {**self._flags(obs), "object_visible": started or (self._target is not None and self._find_target(obs) is not None)})
        if res.targets is not None:
            self._arm_targets = res.targets
        return res

    def _p_grasp(self, obs, dt):
        if not self._arm_started:
            if obs.joints is None:
                self._finish(FAILED, "joint state unavailable")
                return ZERO, None
            self.arm.start_pick(obs.stamp, obs.joints, self._grasp, side=self._side)
            self._arm_started = True
        res = self._arm_step(obs, True)
        if res is None:
            return ZERO, None
        if res.status == "succeeded":
            self._arm_started = False
            self._next(obs)
        elif res.status == "failed":
            self._arm_started = False
            self._finish(FAILED, f"pick failed: {res.reason}")
        return ZERO, res.targets

    def _p_place(self, obs, dt):
        if not self._arm_started:
            if obs.joints is None:
                self._finish(FAILED, "joint state unavailable")
                return ZERO, None
            # Only the area the holding arm can reach is a valid place point: the pick spot, shifted sideways for left / right.
            sgn = 1.0 if self.arm.side == "left" else -1.0
            shift = {"front": 0.0, "left": 1.0, "right": -1.0}[self._place_side] * self.cfg.place_side_step_m
            self.arm.start_place(obs.stamp, obs.joints, (self.cfg.reach_x_m + 0.01, sgn * self.cfg.reach_y_m + shift, self._pick_z + 0.005))
            self._arm_started = True
        res = self._arm_step(obs, True)
        if res is None:
            return ZERO, None
        if res.status == "succeeded":
            self._arm_started = False
            self._next(obs)
        elif res.status == "failed":
            self._arm_started = False
            self._finish(FAILED, f"place failed: {res.reason}")
        return ZERO, res.targets

    def _p_rest(self, obs, dt):
        if not self._arm_started:
            self.arm.start_rest(obs.stamp, obs.joints)
            self._arm_started = True
        res = self._arm_step(obs, True)
        if res is None:
            return ZERO, None
        if res.status == "succeeded":
            self._arm_started = False
            self._arm_targets = None          # the arm is home: hand control back to the planner
            self._next(obs)
        elif res.status == "failed":
            self._arm_started = False
            self._finish(FAILED, f"return to rest failed: {res.reason}")
        return ZERO, res.targets

    # ------------------------------------------------------------------ fetch phases
    def _headings(self) -> int:
        """How many headings the sweep looks at: search_total_deg in steps of search_step_deg."""
        return math.ceil(self.cfg.search_total_deg / self.cfg.search_step_deg - 1e-9)

    def _heading_yaw(self, i: int) -> float:
        """Map yaw of heading i: the sweep's own start plus i steps (goals do not accumulate the turns' errors; turning is closed loop on them)."""
        return wrap(self._fx.yaw0 + math.radians(min(i * self.cfg.search_step_deg, self.cfg.search_total_deg)))

    def _p_search(self, obs, dt):
        """Look for the object at this heading, then turn on to the next. The turn is the ordinary closed-loop `turn` phase (goal yaw, error
        from the MEASURED yaw: the robot delivers only 25-70% of a yaw command, so nothing here counts time or commanded angle). At each
        heading the base stands still for search_dwell_s and only those frames reach the memory (see `_observe`); the object is accepted
        when the memory has it confirmed (k of n frames, right colour, valid 3D position). After search_total_deg: FAILED "not found"."""
        cfg, fx = self.cfg, self._fx
        known = self.memory.as_scene(obs.stamp, obs.pose)
        if matching(fx.cmd, known):
            hit = resolve_pick(fx.cmd, known)
            why = hit.reason if isinstance(hit, Reject) else self._begin_pick(fx.cmd, hit, obs)
            if why:
                self._finish(FAILED, why, "ambiguous" if isinstance(hit, Reject) else "")
            else:
                fx.searching, self._phase, self._t_phase = False, "approach", obs.stamp
            return ZERO, None
        if fx.heading >= self._headings():
            cmd = fx.cmd
            self._finish(FAILED, f"not found: no {cmd.color + ' ' if cmd.color else ''}{cmd.label} in {cfg.search_total_deg:.0f} deg (saw: {summarize(known)})", "not_found")
            return ZERO, None
        if obs.stamp - fx.t0 > cfg.search_timeout_s:
            self._finish(FAILED, f"timed out after {cfg.search_timeout_s:.0f} s at heading {fx.heading + 1} of {self._headings()}", "search_timeout")
            return ZERO, None
        self.status = dataclasses.replace(self.status, message=f"looking, heading {fx.heading + 1} of {self._headings()}")
        if not self.base_still:                          # still turning or settling: no dwell yet
            fx.dwell_t0 = None
            return ZERO, None
        fx.dwell_t0 = obs.stamp if fx.dwell_t0 is None else fx.dwell_t0
        if obs.stamp - fx.dwell_t0 >= cfg.search_dwell_s:
            fx.heading, fx.dwell_t0 = fx.heading + 1, None
            self._steps.insert(0, ("turn", self._heading_yaw(fx.heading)))
            self._phase, self._t_phase = "turn", obs.stamp
        return ZERO, None

    def _p_return(self, obs, dt):
        """The object is in the hand. Walk back to the operator (P0): turn to face P0 FIRST (the base never reverses), then walk straight
        until handover_standoff_m short of P0. The straight line to P0 means the robot ends facing P0, where the operator stands facing
        it. Already closer than the stand-off (the object was next to the operator): only turn to face P0, never back away."""
        fx, cfg = self._fx, self.cfg
        x, y, _ = obs.pose
        label, color, pos = self._target
        self.memory.forget(label, color, pos, cfg.match_radius_m + cfg.object_radius_m)    # it is in the hand now, not on the table
        dist = math.dist((x, y), fx.p0[:2])
        bearing = math.atan2(fx.p0[1] - y, fx.p0[0] - x) if dist > self._lim().pos_tol else obs.pose[2]
        walk = dist - cfg.handover_standoff_m
        why = self._gait_setup(fx.cmd, obs, max(walk, 0.0), "Fetch return") if walk > 0.0 else ""
        if not why and dist > ROUTE_MAX_LENGTH_M:
            why = f"the operator is {dist:.0f} m away: too far"
        if why:
            self._finish(FAILED, why, "return_refused")
            return ZERO, None
        if cfg.fetch_backoff_m > 0.0 and not getattr(fx, "backed_off", False):
            # step back from the table first (the turn needs room, see fetch_backoff_m), then plan this return again from there
            fx.backed_off = True
            self._steps[1:1] = [("backoff", (x, y, obs.pose[2])), ("return",)]
            self._next(obs)
            return ZERO, None
        legs = [("turn", bearing)] + ([("go", (x + walk * math.cos(bearing), y + walk * math.sin(bearing)), bearing)] if walk > self._lim().pos_tol else [])
        self._steps[1:1] = legs
        fx.returning = True
        self._next(obs)
        return ZERO, None

    def _p_backoff(self, obs, dt):
        """Walk straight back fetch_backoff_m from the docked pose (x0, y0, yaw0), closed loop on the localizer. The runner lets the reverse
        command through only under the rear exemption (skill_exemption) with a clear lidar rear corridor; else the base stays put and the
        leg fails on its timeout with that reason."""
        cfg = self.cfg
        x0, y0, yaw0 = self._steps[0][1]
        back = -((obs.pose[0] - x0) * math.cos(yaw0) + (obs.pose[1] - y0) * math.sin(yaw0))
        if back >= cfg.fetch_backoff_m - self._lim().pos_tol:
            self._brake = cfg.arrival_brake == "idle"
            self.why = "backoff:done %.2f m" % back
            self._next(obs)
            return ZERO, None
        if obs.stamp - self._t_phase > cfg.fetch_backoff_timeout_s:
            self._finish(FAILED, f"could not step back from the table: {back:.2f} of {cfg.fetch_backoff_m:.2f} m in {cfg.fetch_backoff_timeout_s:.0f} s "
                                 "(the rear must be clear in the lidar)", "backoff_failed")
            return ZERO, None
        yaw_err = wrap(yaw0 - obs.pose[2])                                    # keep the heading: a straight line back
        lim = self._lim()
        self.why = "backoff:%.2f of %.2f m" % (back, cfg.fetch_backoff_m)
        return (-cfg.fetch_backoff_mps, 0.0, max(-lim.wz_max, min(lim.wz_max, lim.k_yaw * yaw_err))), None

    def _p_present(self, obs, dt):
        """Hold the object out at the hand-over pose, hand closed, once the base stands still. The arm skill that picked it (or carries it,
        pick_object) hands the arm over to ArmPickPlace's present mode; the carry's grip checks end here, a pull must not count as a drop."""
        if not self._arm_started:
            if not self.base_still:
                return ZERO, None
            if obs.joints is None:
                self._finish(FAILED, "joint state unavailable")
                return ZERO, None
            if getattr(self._carry, "two_hand", False):
                self._finish(FAILED, "a two-hand object is not handed over", "no_handover_pose")
                return ZERO, None
            self._carry = None
            side = self.arm.side or self._side
            gx, gy, gz = self.cfg.handover_tool_m
            self.arm.start_present(obs.stamp, obs.joints, (gx, gy if side == "left" else -gy, gz), closed=True, side=side)
            self._arm_started = True
        res = self._arm_step(obs, True)
        if res is None:
            return ZERO, None
        if res.status == "succeeded":
            self._arm_started, self._presented = False, True
            self._fx.wait_t0 = obs.stamp
            self._next(obs)
        elif res.status == "failed":
            self._arm_started = False
            self._finish(FAILED, f"hand-over pose failed: {res.reason} (arm held, hand closed)")
        return ZERO, res.targets

    def _pulled(self) -> bool:
        """The contact estimate says the operator pulls the object. A failing estimate is no pull: it must never open the hand."""
        if self.pull_detector is None:
            return False
        try:
            return bool(self.pull_detector())
        except Exception:  # noqa: BLE001
            self.last_error = traceback.format_exc()
            return False

    def _p_handover(self, obs, dt):
        """Hold the object out until the operator takes it: a Release command or a pull. On a timeout the object STAYS held (opening would
        drop it): FAILED "no one took it", arm held, hand closed; a later Release still opens it."""
        fx = self._fx
        if fx.release or self._pulled():
            self._next(obs)
            return ZERO, None
        waited = obs.stamp - fx.wait_t0
        self.status = dataclasses.replace(self.status, message=f"waiting for the operator to take it ({waited:.0f} of {self.cfg.handover_timeout_s:.0f} s): say release")
        if waited >= self.cfg.handover_timeout_s:
            self._finish(FAILED, "no one took it: still holding the object (say release when someone takes it)", "no_one_took_it")
        return ZERO, None

    def _p_release(self, obs, dt):
        """Open the hand where it is."""
        if not self._arm_started:
            if obs.joints is None:
                self._finish(FAILED, "joint state unavailable")
                return ZERO, None
            self.arm.start_present(obs.stamp, obs.joints, None, closed=False)
            self._arm_started = True
        res = self._arm_step(obs, True)
        if res is None:
            return ZERO, None
        if res.status == "succeeded":
            self._arm_started, self._presented = False, False
            self._next(obs)
        elif res.status == "failed":
            self._arm_started = False
            self._finish(FAILED, f"release failed: {res.reason}")
        return ZERO, res.targets

    def _p_open_wait(self, obs, dt):
        """The hand is open: wait before the arm moves away, so the fingers are clear of the object."""
        if obs.stamp - self._t_phase >= self.cfg.handover_open_s:
            self._next(obs)
        return ZERO, None

    def _p_home(self, obs, dt):
        """pick_object: the arm goes back to SONIC's default posture (hand the upper body back to the planner)."""
        self._arm_targets = None
        self._next(obs)
        return ZERO, None
