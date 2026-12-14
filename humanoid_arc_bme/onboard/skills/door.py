"""Door skill (pull and push), simulator-independent: a state machine stepped at ~20 Hz from MEASURED robot state only.

Ported from the Isaac door script (removed; the planned whole-upper-body door grasp that opened the simulated door under SONIC), with every
simulator input replaced:

    Isaac door script (simulation)       this skill (robot)
    door angle from the physics engine   ->   estimated from the hand: bar = FK(measured joints) + the grasp offset calibrated at close,
                                              angle = angle of (bar - hinge) about the hinge
    hinge position on the command line   ->   from the detected handle + the operator's door task (hinge side, width, backset)
    pelvis pose from the simulator       ->   the localizer pose (x, y, yaw) + IMU roll/pitch + configured pelvis height
    handle pose from the scene           ->   perception/handle_detect.py estimate passed to `start`

Phases: plan (stance + palm-first grasp search, spread over ticks) -> walk (turn, walk forward, turn to the stance heading) -> settle ->
pregrasp -> approach (palm first) -> close -> open (pull or push along the arc; the base follows the door) -> release -> retreat (back
along the approach) -> home (arm to SONIC's default) -> [pass: push doors only, optional] -> done.

Output per tick (`DoorStep`): body-frame base velocity, upper-body joint targets (ArmTargets: 17 body joints + 7 per hand, or None = leave
the upper body to SONIC), the phase, the status and the reason.

Rules:
* walk commands are either 0 or at least `min_walk_mps` (SONIC steps in place on smaller commands), scaled uniformly into the S1 base
  limits; a command S1 would cut below `min_walk_mps` becomes 0 (flag `base_limited`). If S1's limits are below `min_walk_mps` the plan
  is refused with that reason instead of stalling at the door;
* reverse walking is refused unless `allow_reverse` (the runtime's obstacle stage also blocks it without a rear sensor);
* the base target leads the door by at most `max_lead_rad` (no integrator windup);
* abort -> safe fallback: base 0, hand opened, hand backed out along the approach when it is at the door, arm to SONIC's default pose,
  then the upper body is released to SONIC. Abort triggers: STOP, pose lost, pelvis tilt, joint-limit proximity, IK/tracking error,
  timeouts, grip lost (pocket off the bar's circle, or fingers closed on nothing), door angle not increasing, clearance;
* STOP is immediate (no further motion is planned): base 0, hand open, arm held where it is (`stop_targets`).

numpy only (+ PyYAML for the config loader); Python >= 3.10. Nothing here sends anything: the caller (TaskExecutor / dry run) does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace
from types import SimpleNamespace

import numpy as np

from ..api.safety import Limits
from ..g1_layout import LEFT_ARM_JOINTS, LEFT_HAND_JOINTS, RIGHT_ARM_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS, WAIST_JOINTS
from ..manipulation import grasp_search as GS
from ..manipulation.dex3 import Dex3Hand
from ..manipulation.kinematics import G1ArmKinematics, _matrix_to_quat
from ..geometry import quat_to_matrix
from ..pipeline.interfaces import Pose
from .door_task import BodyModel, DoorGeometry, DoorTask, rz3

STAGES = ("full", "touch", "reach_free_air")
RUNNING, SUCCEEDED, FAILED = "running", "succeeded", "failed"
CHAIN = WAIST_JOINTS + RIGHT_ARM_JOINTS        # the 10 joints the skill solves (waist + right arm)
SONIC_DEFAULT_CHAIN = (0.0, 0.0, 0.0) + tuple(GS.SONIC_ARM_DEFAULT)
HAND_HELD = ("approach", "close", "open", "release", "hold")   # phases in which the hand is at (or on) the bar

DEFAULT_TIMEOUTS = {"plan": 20.0, "walk": 30.0, "settle": 5.0, "pregrasp": 12.0, "approach": 12.0, "close": 6.0, "open": 40.0,
                    "release": 4.0, "retreat": 10.0, "home": 8.0, "pass": 20.0, "hold": 10.0}


@dataclass(frozen=True)
class DoorSkillConfig:
    stage: str = "full"                  # full | touch (grasp, hold, release; no pull/push) | reach_free_air (no door: virtual bar, hand stays open)
    pelvis_height_m: float = 0.788       # pelvis above the floor while standing: measured in simulation under SONIC; UNMEASURED on the robot
    fk_bias: tuple = (0.004, 0.0, -0.044)   # true tool point minus FK tool point, pelvis frame; MEASURED IN SIMULATION ONLY
    min_walk_mps: float = 0.30           # SONIC steps in place below this (simulation finding)
    walk_speed_max_mps: float = 0.35     # before the S1 clamp (Isaac R10/R13: 0.49 m/s from rest tipped SONIC to 26 deg)
    walk_accel_mps2: float = 0.5         # walk commands ramp UP at most this fast (decreases and stops are immediate)
    yaw_accel_rad_s2: float = 1.0
    walk_wz_max: float = 0.15            # heading correction while walking straight (turning happens in place, first)
    allow_reverse: bool = False
    pre_distance_m: float = 0.08
    approach_speed_mps: float = 0.02
    setpoint_speed_mps: float = 0.10     # pre-grasp setpoint speed (S1 wrist_speed_max is 0.2)
    reach_tol_m: float = 0.03            # measured FK within this of the setpoint = reached
    goal_tol_m: float = 0.01             # ... and the moving setpoint within this of the (filtered) goal: the goal is recomputed every tick from a
                                         # pose with ~5 mm noise (X1), so the former 1 mm test never passed and pregrasp/approach timed out
    reach_settle_ticks: int = 3          # ... for this many consecutive ticks
    goal_filter_s: float = 0.15          # low-pass time constant of the arm goal (pelvis frame) against pose noise; reset on phase entry
    close_align_tol_m: float = 0.012     # close: hand held open until the pocket is within this of the bar ACROSS it (mean of the last ticks)
    close_align_s: float = 2.0           # ... for at most this long; not aligned by then: back off and approach again, then abort (never close)
    close_align_retries: int = 1
    close_avg_s: float = 0.5             # the across/along check after the close uses the mean offset of this last window (pose noise)
    close_s: float = 3.0
    empty_closure: float = 0.95          # measured closure at or above this after the close: the fingers closed on nothing
    grasp_across_tol_m: float = 0.02     # at the close: bar centre within this of the pocket ACROSS the bar (the simulation's strict
                                         # criterion; a push close that nudged the door 2 deg left it 2.4-3.4 cm off -> refused, fallback)
    grip_tol_m: float = 0.03             # while moving: pocket off the bar's circle (radially) by more than this = grip lost. Looser than
                                         # the 2 cm close check on purpose: the FK-based estimate itself moves ~1 cm with SONIC's tracking error
    grip_along_tol_m: float = 0.045      # pocket off the bar's centre height by more than this = grip lost (fingers at +-2.9 cm along the bar)
    hold_s: float = 3.0                  # touch stage: hold the grasp this long
    ik_err_abort_m: float = 0.08
    corr_gain: float = 0.8               # measured-hand correction of the arm target (the Isaac door script), 1/s
    corr_clip_m: float = 0.10            # integrator clip per axis (anti-windup: also frozen while the target is unreachable)
    corr_converge_s: float = 5.0         # a tracking error the (unsaturated) correction has not removed in this long aborts
    waist_extra_margin_rad: float = 0.03 # the solver keeps the WAIST this much further from its S1 edge (Isaac: SONIC overshoots it ~0.04 rad;
                                         # with 0.03 the measured waist stays below the abort threshold; 0.06 left too little reach)
    ik_err_abort_s: float = 1.0
    tilt_abort_deg: float = 15.0           # sustained for tilt_abort_s -> fallback (SONIC's gait peaks at 10-17 deg in Isaac without falling)
    tilt_abort_s: float = 0.5
    tilt_hard_deg: float = 20.0            # at once (= the runtime's own disarm limit, g1_limits.yaml max_tilt_deg)
    joint_margin_rad: float = 0.02       # a measured chain joint this close to its S1 range edge aborts
    ik_extra_margin_rad: float = 0.04    # the solver keeps this much further inside the S1 range than the abort threshold
    lead_rad: float = 0.15
    stretch_rad_s: float = 0.5
    stretch_ik_m: float = 0.02           # IK residual above which the arm counts as at the end of its reach (the Isaac door script: 0.03; with the
                                         # waist kept off its limits the arm stalls at ~2 cm residual in the stand-in)
    max_lead_rad: float = 0.5
    base_gate: str = "tangent"           # tangent | normal (normal = the Isaac door script's pull gate)
    # The hand target leads the estimated door angle by this, so the arm itself moves the bar along the arc (bounded: 0.05 rad is ~4 cm at
    # the handle). Pull 0 = the Isaac door script. Push 0.05: in the kinematic stand-in a push with 0 deadlocks (the base sits at its lead, the arm
    # holds the bar, nothing moves the door); in Isaac SONIC's arm tracking lag did that job. Both values are UNVERIFIED in physics.
    arm_lead_rad_pull: float = 0.0
    arm_lead_rad_push: float = 0.05
    stall_window_s: float = 5.0
    min_progress_deg: float = 2.0
    release_s: float = 1.5
    open_closure_max: float = 0.3        # after the release the measured closure must be below this
    home_s: float = 3.0
    settle_s: float = 1.0
    pos_tol_m: float = 0.06
    yaw_tol_rad: float = 0.08
    turn_first_rad: float = 0.35
    k_yaw: float = 1.0
    wz_max: float = 0.3                    # turn in place slowly: SONIC sways 10-16 deg per tick at 0.43-0.5 rad/s (Isaac)
    max_stance_walk_m: float = 1.5
    clearance_abort_m: float = 0.03      # below this (open, pass): base may only move to INCREASE the clearance, the door is not advanced;
    clearance_band_s: float = 1.0        # ... abort if it stays below clearance_abort_m this long
    clearance_hard_m: float = 0.015      # below this: abort at once (body model already has ~2 cm margin on the G1 torso: UNMEASURED)
    clearance_slow_m: float = 0.08
    clearance_lookahead_s: float = 0.5
    plan_clearance_m: float = 0.06       # a stance whose planned arc comes closer than this to the panel or the wall is rejected
    shoulder_half_width_m: float = 0.22
    pelvis_half_width_m: float = 0.15
    body_half_depth_m: float = 0.12
    plan_candidates_per_tick: int = 200
    plan_in_thread: bool = True          # the stance search runs in a worker thread; False: in the ticks, within plan_budget_s each
    plan_budget_s: float = 0.010         # wall-clock budget of the stance search per tick (it was 35-63 ms per tick on a desktop CPU:
                                         # it stalled a realtime simulation against SONIC's wall clock, and would stall the robot's loop)
    handle_max_range_m: float = 1.6
    look_waist_pitch_rad: float = -0.17    # no handle in view: lean back this much (negative = back on the G1 URDF) and look again; 0 = off
    look_s: float = 1.5
    permit_ttl_s: float = 240.0            # the door profile / rear permit expires this long after the operator's Confirm
    rear_budget_margin_m: float = 0.3      # rear budget = min(operator's "rear clear", pelvis arc length + this)
    pose_hard_step_m: float = 0.30         # jump gate: one tick (no pelvis moves this far in 50 ms)
    pose_hard_step_rad: float = 0.8
    pose_window_s: float = 0.5             # jump gate window; also the straight-line fit = filtered pose for the base laws
    pose_speed_max_mps: float = 0.7        # no walking pelvis moves faster than this on average (door profile cap 0.5 m/s + margin)
    pose_sway_m: float = 0.15              # + SONIC's sway amplitude allowance (Isaac: up to ~7 cm per tick, oscillating)
    pose_wz_max: float = 0.6               # rad/s
    pose_sway_rad: float = 0.6             # Isaac: 10-16 deg per tick of yaw sway while turning in place
    max_door_rate_deg_s: float = 60.0      # the hand-estimated door angle changing faster than this (0.25 s mean) is a fault. Nominal
                                           # opening at SONIC's 0.3 m/s minimum walk with the pelvis ~0.6 m from the hinge: ~29 deg/s
    max_door_step_deg: float = 5.0         # ... or by more than this in one tick
    pause_open_max_s: float = 2.0          # HOLD released this long while pulling/pushing ends the task (hand open)
    release_grip_hold_s: float = 1.5       # fallback/finish: keep the grip until the base is still (<= still_speed_mps), at most this long
    still_speed_mps: float = 0.03
    no_pose_s: float = 0.3                 # pose (DLIO) older than this: hold, then abort into the fallback
    refine_tol_m: float = 0.05             # second handle look at the stance must agree with the first within this
    retreat_m: float = 0.15                # back-off along the approach after the release, before the joint-space move home
    total_timeout_s: float = 240.0
    search_distances: tuple = (0.30, 0.40, 0.50)
    search_laterals: tuple = (-0.45, -0.30, -0.15, 0.0, 0.15, 0.30, 0.45)   # +-0.45: push stances on the hinge side clear the latch jamb
    search_heading_offsets_deg: tuple = (-40, -20, 0, 20, 40)
    search_approach_deg: tuple = (0, 15, -15, 30, -30)
    timeouts: dict = field(default_factory=lambda: dict(DEFAULT_TIMEOUTS))

    def __post_init__(self):
        if self.stage not in STAGES:
            raise ValueError(f"door skill: stage must be one of {STAGES}")
        if self.base_gate not in ("tangent", "normal"):
            raise ValueError("door skill: base_gate must be tangent or normal")
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, bool) or f.name in ("stage", "timeouts", "base_gate") or isinstance(v, tuple):
                continue
            if f.name == "look_waist_pitch_rad":
                if not (isinstance(v, (int, float)) and -0.2 <= v <= 0.0):
                    raise ValueError("door skill: look_waist_pitch_rad must be within -0.2..0 (leaning back; S1 waist pitch range)")
                continue
            if not (isinstance(v, (int, float)) and math.isfinite(v)):
                raise ValueError(f"door skill: {f.name} must be a finite number")
            if v < 0 or (v == 0 and f.name not in ("arm_lead_rad_pull", "arm_lead_rad_push", "joint_margin_rad", "waist_extra_margin_rad",
                                                   "goal_filter_s", "clearance_hard_m", "close_align_retries")):
                raise ValueError(f"door skill: {f.name} must be > 0")
        if len(self.fk_bias) != 3 or not all(math.isfinite(float(x)) for x in self.fk_bias):
            raise ValueError("door skill: fk_bias needs 3 finite numbers")
        if self.max_lead_rad < self.lead_rad:
            raise ValueError("door skill: max_lead_rad must be >= lead_rad")
        if self.clearance_slow_m < self.clearance_abort_m:
            raise ValueError("door skill: clearance_slow_m must be >= clearance_abort_m")
        if self.clearance_hard_m > self.clearance_abort_m:
            raise ValueError("door skill: clearance_hard_m must be <= clearance_abort_m")
        if int(self.close_align_retries) != self.close_align_retries:
            raise ValueError("door skill: close_align_retries must be an integer")
        if int(self.reach_settle_ticks) != self.reach_settle_ticks:
            raise ValueError("door skill: reach_settle_ticks must be an integer")
        if self.close_align_s + self.close_s >= self.timeouts.get("close", DEFAULT_TIMEOUTS["close"]):
            raise ValueError("door skill: close_align_s + close_s must stay below the close timeout")
        missing = [k for k in DEFAULT_TIMEOUTS if not (isinstance(self.timeouts.get(k), (int, float)) and self.timeouts[k] > 0)]
        if missing:
            raise ValueError(f"door skill: no positive timeout for {missing}")

    @property
    def body(self) -> BodyModel:
        return BodyModel(self.shoulder_half_width_m, self.pelvis_half_width_m, self.body_half_depth_m)


def door_skill_config_from_dict(d: dict) -> DoorSkillConfig:
    d = dict(d or {})
    known = {f.name for f in fields(DoorSkillConfig)}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ValueError(f"door skill: unknown keys {unknown}")
    for k in ("fk_bias", "search_distances", "search_laterals", "search_heading_offsets_deg", "search_approach_deg"):
        if k in d:
            d[k] = tuple(float(x) for x in d[k])
    if "timeouts" in d:
        d["timeouts"] = {**DEFAULT_TIMEOUTS, **{k: float(v) for k, v in d["timeouts"].items()}}
    return DoorSkillConfig(**d)


def load_door_skill_config(path) -> DoorSkillConfig:
    import yaml  # lazy

    from pathlib import Path

    raw = yaml.safe_load(Path(path).read_text()) or {}
    return door_skill_config_from_dict(raw.get("door_skill", raw))


@dataclass(frozen=True)
class DoorObservation:
    """Measured state for one tick. `pose` is the localizer's (x, y, yaw) of the body in the map frame (None = no usable pose)."""

    stamp: float
    pose: tuple | None
    joints: dict | None                  # measured joint positions by name: waist, both arms, both hands at least
    roll: float = 0.0                    # IMU, rad
    pitch: float = 0.0
    stop: bool = False                   # operator STOP / runtime not safe
    base_speed: float | None = None      # measured planar base speed (m/s) from the pose source; None = unknown
    pelvis_z: float | None = None        # pelvis height in the map/odom frame (from the localizer); None = cfg.pelvis_height_m (floor at z 0)


@dataclass(frozen=True)
class ArmTargets:
    """Same layout as task.arm_task.ArmTargets (17 body joints, then 7 per hand); duplicated to keep this module free of the task layer."""

    body: tuple
    left: tuple
    right: tuple


@dataclass(frozen=True)
class DoorStep:
    base: tuple                          # (vx, vy, wz), body frame
    arm: ArmTargets | None               # None = leave the upper body to SONIC
    phase: str
    status: str                          # running | succeeded | failed
    reason: str = ""
    info: dict = field(default_factory=dict)


ZERO = (0.0, 0.0, 0.0)


def tilt_deg(roll: float, pitch: float) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, math.cos(roll) * math.cos(pitch)))))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def pelvis_transform(pose, roll: float, pitch: float, pelvis_z: float) -> tuple:
    """(R, t): pelvis frame -> map frame."""
    x, y, yaw = pose
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return rz3(yaw) @ ry @ rx, np.array([x, y, pelvis_z])


class DoorSkill:
    """One door opening. Build, `start(now, obs, handle)`, then `step(now, obs)` every tick until the status is not running."""

    def __init__(self, task: DoorTask, cfg: DoorSkillConfig, limits: Limits, kin: G1ArmKinematics | None = None,
                 hand: Dex3Hand | None = None):
        self.task, self.cfg, self.limits = task, cfg, limits
        self.kin = kin or G1ArmKinematics("right", use_waist=True, margin_rad=limits.pos_margin + cfg.joint_margin_rad + cfg.ik_extra_margin_rad)
        if self.kin.joint_names != CHAIN:
            raise ValueError("door skill: the kinematics must be the right arm with the waist (use_waist=True)")
        if kin is None:                               # waist targets well inside the range (search and servo both use these bounds)
            m = cfg.waist_extra_margin_rad
            self.kin.lower[:3] = self.kin.lower[:3] + m
            self.kin.upper[:3] = self.kin.upper[:3] - m
        self.hand = hand or Dex3Hand("right", limits)
        self.bias = np.array([float(v) for v in cfg.fk_bias])
        self._ranges = [limits.joint_range(n) for n in CHAIN]
        self._body_ranges = [limits.joint_range(n) for n in UPPER_BODY_JOINTS]
        self._left_ranges = [limits.joint_range(n) for n in LEFT_HAND_JOINTS]
        self.phase = "idle"
        self.status = RUNNING
        self.reason = ""
        self.aborting = False
        self.geo: DoorGeometry | None = None
        self.log: list = []              # one dict per phase change / abort (for the run log)

    # ------------------------------------------------------------------ helpers
    def _q10(self, joints) -> np.ndarray:
        return np.array([float(joints[n]) for n in CHAIN])

    def _xform(self, obs):
        return pelvis_transform(obs.pose, obs.roll, obs.pitch, self.cfg.pelvis_height_m if obs.pelvis_z is None else obs.pelvis_z)

    def _pocket_world(self, q10, obs) -> tuple:
        """Measured bar-pocket position (map frame) and wrist rotation (map frame), from FK of the measured joints + the FK bias."""
        R, t = self._xform(obs)
        fk = self.kin.fk(q10)
        Rw_p = quat_to_matrix(fk.quat)
        tool_p = np.array(fk.position) + self.bias
        pocket_p = tool_p + Rw_p @ (GS.POCKET_IN_WRIST - GS.TOOL_IN_WRIST)
        return R @ pocket_p + t, R @ Rw_p

    def _ik_target(self, bar_w, Rw_w, back_off: float, approach_w, obs) -> Pose:
        """Kinematic-model tool target (pelvis frame, FK bias removed) that puts `bar_w` into the pocket, backed off along `approach_w`."""
        wrist_w = bar_w - approach_w * back_off - Rw_w @ GS.POCKET_IN_WRIST
        tool_w = wrist_w + Rw_w @ GS.TOOL_IN_WRIST
        R, t = self._xform(obs)
        return Pose(tuple(R.T @ (tool_w - t) - self.bias), tuple(_matrix_to_quat(R.T @ Rw_w)))

    def _targets(self, q10, closure: float) -> ArmTargets:
        body = list(self._hold_body)
        for i in range(3):
            body[i] = float(q10[i])
        for i in range(7):
            body[10 + i] = float(q10[3 + i])
        body = [min(max(v, lo), hi) for v, (lo, hi) in zip(body, self._body_ranges)]          # held joints too: inside the S1 range
        left = [min(max(v, lo), hi) for v, (lo, hi) in zip(self._hold_left, self._left_ranges)]
        return ArmTargets(tuple(body), tuple(left), tuple(float(v) for v in self.hand.closure_to_joints(closure)))

    def _base(self, v_world2, wz: float, yaw: float) -> tuple:
        """World-frame planar velocity + yaw rate -> body-frame command: S1-scaled, 0 or >= min_walk, no reverse unless allowed."""
        c, s = math.cos(yaw), math.sin(yaw)
        vx, vy = c * v_world2[0] + s * v_world2[1], -s * v_world2[0] + c * v_world2[1]
        lim = self.limits.base_vel_max
        k = 1.0
        if abs(vx) > lim[0]:
            k = min(k, lim[0] / abs(vx))
        if abs(vy) > lim[1]:
            k = min(k, lim[1] / abs(vy))
        vx, vy = vx * k, vy * k
        self._flags = []
        sp = math.hypot(vx, vy)
        if sp > 1e-9 and sp < self.cfg.min_walk_mps - 1e-9:
            vx = vy = 0.0
            self._flags.append("base_limited")
        if vx < -1e-9 and not self.cfg.allow_reverse:
            vx = vy = 0.0
            self._flags.append("reverse_blocked")
        wz = max(-lim[2], min(lim[2], wz))
        return (float(vx), float(vy), float(wz))

    def _walk_speed(self, dist: float) -> float:
        return max(self.cfg.min_walk_mps, min(1.2 * dist, self.cfg.walk_speed_max_mps))

    def _yaw_rate(self, err: float, deadband: float) -> float:
        return 0.0 if abs(err) <= deadband else max(-self.cfg.wz_max, min(self.cfg.wz_max, self.cfg.k_yaw * err))

    def _enter(self, phase: str, now: float, **extra) -> None:
        self.phase, self._t_phase = phase, now
        self._goal_f, self._reach_n = None, 0
        self.log.append({"t": now, "phase": phase, **extra})

    def _out(self, base, arm, info=None) -> DoorStep:
        self._last_base = tuple(float(v) for v in base)
        return DoorStep(tuple(base), arm, self.phase, self.status, self.reason, info or {})

    def _ramp(self, base, info: dict) -> tuple:
        """Rate-limit INCREASES of the walk command from the last one sent (from rest SONIC tips over on a step to ~0.5 m/s, Isaac R13).
        While ramping up from rest the command passes below min_walk (flag `ramp` in info): a start transient, not a steady command."""
        cfg = self.cfg
        vx, vy, wz = base
        px, py, pw = getattr(self, "_last_base", ZERO)
        sp, psp = math.hypot(vx, vy), math.hypot(px, py)
        lim = psp + cfg.walk_accel_mps2 * self._dt
        if sp > lim + 1e-12:
            k = lim / sp
            vx, vy = vx * k, vy * k
        wl = abs(pw) + cfg.yaw_accel_rad_s2 * self._dt
        if abs(wz) > wl + 1e-12:
            wz = math.copysign(wl, wz)
        if 0.0 < math.hypot(vx, vy) < cfg.min_walk_mps - 1e-9:
            info["ramp"] = True
        return (float(vx), float(vy), float(wz))

    def stop_targets(self) -> ArmTargets | None:
        """STOP: hand open, arm held at its last commanded targets (no new motion). None before the arm was ever commanded."""
        if self._last_q10 is None:
            return None
        return self._targets(self._last_q10, 0.0)

    # ------------------------------------------------------------------ start
    def start(self, now: float, obs: DoorObservation, handle) -> DoorStep:
        """`handle`: a HandleEstimate-like object in the MAP frame (center, axis, plane_normal, standoff_m, kind, orientation, length_m)."""
        self._t0 = now
        self._t_phase = now
        self._last_q10 = None
        self._nopose_since = None
        self._ik_bad_since = None
        self._track_bad_since = None
        self._goal_f, self._reach_n = None, 0
        self._clr_low_since = None
        self._align_retries = self.cfg.close_align_retries
        self._flags = []
        self._paused_since = None
        self._tilt_since = None
        self._pose_hist, self._pose_f = [], None
        self._open_at = None
        self._final_arm = None
        self._last_now = now
        self._dt = 0.05
        self._last_pose = None if obs.pose is None else tuple(obs.pose)
        self.log = []
        why = self._check_start(obs, handle)
        if why:
            return self._fail_now(now, why)
        j = obs.joints
        self._hold_body = [float(j[n]) for n in UPPER_BODY_JOINTS]
        self._hold_left = [float(j[n]) for n in LEFT_HAND_JOINTS]
        if self.cfg.stage == "reach_free_air":
            self.geo = None
            self._bar = np.asarray(handle.center, float)
            self._bar_axis = np.asarray(handle.axis, float)
            self._normal = np.asarray(handle.plane_normal, float)
        else:
            self.geo = DoorGeometry.from_handle(self.task, handle.center, handle.axis, handle.plane_normal, getattr(handle, "standoff_m", None))
            self._bar, self._bar_axis = self.geo.bar0.copy(), self.geo.bar_axis.copy()
            self._normal = np.array([self.geo.n[0], self.geo.n[1], 0.0])
        self._search = GS.iter_candidates(self._bar, self._bar_axis, self._normal, distances=self.cfg.search_distances,
                                          laterals=self.cfg.search_laterals, heading_offsets_deg=self.cfg.search_heading_offsets_deg,
                                          approach_deg=self.cfg.search_approach_deg, pre_distance=self.cfg.pre_distance_m, kin=self.kin,
                                          fk_bias=tuple(self.bias), pelvis_z=self.cfg.pelvis_height_m)
        self._cands, self._rejects = [], {}
        self._plan_pose = tuple(obs.pose)
        self._plan_done, self._plan_error, self._plan_stop = False, "", False
        self._plan_thread = None
        if self.cfg.plan_in_thread:
            import threading

            self._plan_thread = threading.Thread(target=self._plan_worker, name="door-plan", daemon=True)
            self._plan_thread.start()
        self.status, self.reason, self.aborting = RUNNING, "", False
        self._enter("plan", now, hinge=None if self.geo is None else [round(float(v), 3) for v in self.geo.hinge],
                    sigma=None if self.geo is None else self.geo.sigma)
        return self._out(ZERO, None)

    def _check_start(self, obs, handle) -> str:
        if obs.pose is None:
            return "no pose estimate"
        if obs.joints is None or any(n not in obs.joints for n in UPPER_BODY_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS):
            return "joint feedback incomplete"
        if handle is None:
            return "no handle estimate"
        if self.cfg.stage == "reach_free_air":
            return ""
        if getattr(handle, "kind", "bar") != "bar" or getattr(handle, "orientation", "vertical") != "vertical":
            return f"handle is {getattr(handle, 'kind', '?')}/{getattr(handle, 'orientation', '?')}: only a vertical bar is supported"
        length = float(getattr(handle, "length_m", 0.12))
        if not 0.06 <= length <= 0.40:
            return f"handle length {length:.2f} m is not a bar handle"
        c = np.asarray(handle.center, float)
        floor = 0.0 if obs.pelvis_z is None else obs.pelvis_z - self.cfg.pelvis_height_m
        if abs(c[2] - floor - self.task.handle_height_m) > self.task.handle_height_tol_m:
            return (f"handle height {c[2] - floor:.2f} m differs from the door task's {self.task.handle_height_m:.2f} m by more than "
                    f"{self.task.handle_height_tol_m:.2f} m")
        d = math.hypot(c[0] - obs.pose[0], c[1] - obs.pose[1])
        if d > self.cfg.handle_max_range_m:
            return f"handle {d:.2f} m away (max {self.cfg.handle_max_range_m} m)"
        if tilt_deg(obs.roll, obs.pitch) > self.cfg.tilt_abort_deg:
            return "pelvis tilted"   # at the start a lean above the sustained threshold is refused at once
        return ""

    # ------------------------------------------------------------------ abort
    def abort(self, now: float, reason: str) -> None:
        """Begin the safe fallback (or end at once when the hand is not at the door)."""
        if self.status != RUNNING:
            return
        if self.aborting:                      # a second fault during the fallback: stop here (hand open, arm held)
            self._fail_now(now, f"{self.reason}; then {reason}")
            return
        self.aborting = True
        self.reason = reason
        self.log.append({"t": now, "abort": reason, "phase": self.phase})
        if self.phase in ("plan", "walk", "settle", "idle") or self._last_q10 is None:
            self._fail_now(now, reason)
        elif self.phase in HAND_HELD:
            self._release_from = self._last_q10.copy()
            self._enter("release", now)
        elif self.phase == "pregrasp":
            self._home_from = self._last_q10.copy()
            self._enter("home", now)
        elif self.phase == "pass":              # walking through: stop now
            self._fail_now(now, reason)
        else:                                   # retreat / home: continue the fallback where it is
            pass

    def _fail_now(self, now: float, reason: str) -> DoorStep:
        self._plan_stop = True
        self.status, self.reason = FAILED, reason
        self.log.append({"t": now, "failed": reason, "phase": self.phase})
        arm = self.stop_targets() if getattr(self, "_last_q10", None) is not None and self.phase in HAND_HELD + ("retreat", "pregrasp", "home") else None
        self._final_arm = arm
        return self._out(ZERO, arm)

    # ------------------------------------------------------------------ tick
    def step(self, now: float, obs: DoorObservation, paused: bool = False, handle=None) -> DoorStep:
        """One tick. `paused` (the operator released HOLD): nothing progresses (base 0, arm held at its last targets), but the general
        checks (STOP, pose and pose jumps, joints, tilt, joint limits, timeouts) and, in `open`, the grip and clearance checks still run, and
        a pause longer than `pause_open_max_s` in `open` ends the task; a check that fires while paused ends the task at once (hand open,
        arm held: no fallback motion without HOLD).
        `handle`: a fresh handle estimate (map frame); used once, in `settle`, to refine the bar position at the stance."""
        return self._step(now, obs, paused, handle)

    def _step(self, now, obs, paused, handle):
        """See step()."""
        if self.status != RUNNING:
            return self._out(ZERO, self._final_arm)
        self._dt = min(0.2, max(1e-3, now - self._last_now)) if now > self._last_now else 0.05
        self._last_now = now
        if obs.stop:
            return self._fail_now(now, "STOP")
        if obs.pose is None:
            self._nopose_since = self._nopose_since if self._nopose_since is not None else now
            if not self.aborting:
                if now - self._nopose_since <= self.cfg.no_pose_s:
                    return self._out(ZERO, self._hold_out())
                self.abort(now, f"pose estimate stale for more than {self.cfg.no_pose_s:.1f} s")
                if self.status != RUNNING:
                    return self._out(ZERO, self._final_arm)
            if self._last_pose is None:
                return self._fail_now(now, self.reason or "no pose")
            obs = replace(obs, pose=self._last_pose)     # the fallback (base 0) continues in the pelvis frame of the last good pose
        else:
            self._nopose_since = None
            jump = self._pose_jump(now, obs.pose)
            self._last_pose = tuple(obs.pose)
            if jump:
                if paused or self.aborting:
                    return self._fail_now(now, jump)
                self.abort(now, jump)
                if self.status != RUNNING:
                    return self._out(ZERO, self._final_arm)
        if obs.joints is None or any(n not in obs.joints for n in UPPER_BODY_JOINTS + RIGHT_HAND_JOINTS):
            return self._fail_now(now, "joint feedback lost")
        why = self._safety_checks(now, obs)
        if paused and not why and self.phase == "open":
            self._paused_since = self._paused_since if self._paused_since is not None else now
            why = self._grip_check(obs) or self._clearance_now(obs, now)
            if not why and now - self._paused_since > self.cfg.pause_open_max_s:
                why = f"HOLD released for more than {self.cfg.pause_open_max_s:.1f} s while pulling/pushing"
        if not paused:
            self._paused_since = None
        limit = self.cfg.timeouts.get(self.phase)
        if not why and limit is not None and now - self._t_phase > limit:
            why = f"timeout in {self.phase} after {limit:.0f} s"
        if not why and now - self._t0 > self.cfg.total_timeout_s and not self.aborting:
            why = f"total timeout {self.cfg.total_timeout_s:.0f} s"
        if why:
            if paused:
                return self._fail_now(now, why + " (while HOLD was released)")
            self.abort(now, why)
            if self.status != RUNNING:
                return self._out(ZERO, self._final_arm)
        if paused:
            return self._out(ZERO, self._hold_out(), {"paused": True})
        if handle is not None and self.phase == "settle":
            moved = self._refine(handle)
            if moved:
                self.abort(now, moved)
                return self._out(ZERO, self._final_arm if self.status != RUNNING else None)
        try:
            return getattr(self, f"_p_{self.phase}")(now, obs)
        except Exception as exc:  # noqa: BLE001 - a numerical surprise must end in the fallback, not a crash
            gripping = self.phase in ("close", "open", "hold")
            self.abort(now, f"internal error: {type(exc).__name__}: {exc}")
            # design: the grip is kept on this tick (the fallback's release opens the hand once the base has stopped, rule of `release`)
            if self.status != RUNNING:
                return self._out(ZERO, self._final_arm)
            return self._out(ZERO, None if self._last_q10 is None else self._targets(self._last_q10, 1.0 if gripping else 0.0))

    def _pose_jump(self, now, pose) -> str:
        """A localizer jump is a fault; SONIC's own pelvis sway (Isaac: 2-7 cm and 10-16 deg in ONE 50 ms tick while turning in place)
        is not. Physically bounded gates: (a) a single-tick step above pose_hard_step_m / pose_hard_step_rad; (b) over the last
        pose_window_s the pose moved more than walking can (pose_speed_max_mps * window + pose_sway_m, pose_wz_max * window +
        pose_sway_rad). Smaller jumps are left to the downstream checks they would trip (closed on nothing, bar not in the pocket, grip
        lost, door not opening, clearance). The window's straight-line fit is the filtered pose of the base laws."""
        cfg = self.cfg
        last = self._last_pose
        if last is not None:
            d = math.hypot(pose[0] - last[0], pose[1] - last[1])
            dy = abs(_wrap(pose[2] - last[2]))
            if d > cfg.pose_hard_step_m or dy > cfg.pose_hard_step_rad:
                return f"pose jump {100 * d:.1f} cm / {math.degrees(dy):.1f} deg in one tick"
        hist = [(t, q) for t, q in self._pose_hist if now - t <= cfg.pose_window_s] + [(now, tuple(pose))]
        self._pose_hist = hist
        t0, q0 = hist[0]
        span = now - t0
        if span >= 0.5 * cfg.pose_window_s:
            dxy = math.hypot(pose[0] - q0[0], pose[1] - q0[1])
            dyaw = abs(_wrap(pose[2] - q0[2]))
            if dxy > cfg.pose_speed_max_mps * span + cfg.pose_sway_m or dyaw > cfg.pose_wz_max * span + cfg.pose_sway_rad:
                return f"pose jump: {100 * dxy:.0f} cm / {math.degrees(dyaw):.0f} deg in {span:.2f} s (more than walking can do)"
        if len(hist) >= 4:                       # filtered pose: straight-line fit of the window at now (no sway, little lag)
            ts = np.array([t for t, _ in hist]) - now
            ref = hist[-1][1]
            cols = np.array([[q[0], q[1], ref[2] + _wrap(q[2] - ref[2])] for _, q in hist])
            coef, *_ = np.linalg.lstsq(np.stack([ts, np.ones_like(ts)], 1), cols, rcond=None)
            self._pose_f = (float(coef[1, 0]), float(coef[1, 1]), _wrap(float(coef[1, 2])))
        else:
            self._pose_f = None
        return ""

    def filtered_pose(self, obs):
        """The pose the base laws use: the window's straight-line fit at now (no sway), or the raw pose before there is one."""
        return self._pose_f if self._pose_f is not None else obs.pose

    def _clearance_now(self, obs, now=None) -> str:
        if self.geo is None or not hasattr(self, "_theta"):
            return ""
        clr = self.geo.clearance(np.array(obs.pose[:2]), obs.pose[2], self._theta, self.cfg.body)
        return self._clearance_gate(now if now is not None else obs.t, clr)

    def _clearance_gate(self, now, clr: float, where: str = "") -> str:
        """Doorway clearance (X1: a pull aborted at 2.5 cm < 3 cm while the robot was close to the jamb on purpose). Below clearance_hard_m:
        abort at once. Between hard and clearance_abort_m (the band): no abort yet; the callers then only allow base moves that INCREASE the
        clearance and stop advancing the door; abort when the band lasts clearance_band_s. Above: clear the band timer."""
        cfg = self.cfg
        if clr < cfg.clearance_hard_m:
            return f"doorway clearance {100 * clr:.1f} cm < {100 * cfg.clearance_hard_m:.1f} cm{where}"
        if clr < cfg.clearance_abort_m:
            since = getattr(self, "_clr_low_since", None)
            self._clr_low_since = since = now if since is None else since
            if now - since >= cfg.clearance_band_s:
                return (f"doorway clearance {100 * clr:.1f} cm < {100 * cfg.clearance_abort_m:.0f} cm for {cfg.clearance_band_s:.1f} s"
                        f"{where}")
        else:
            self._clr_low_since = None
        return ""

    def _hold_out(self, open_hand: bool = False):
        """The arm at its last commanded targets (None if never commanded), the hand as it was (or open)."""
        if self._last_q10 is None:
            return None
        return self._targets(self._last_q10, 0.0 if open_hand else self._closure_now())

    def _refine(self, handle) -> str:
        """Second look at the handle from the stance: accept it if it agrees with the first estimate within refine_tol_m."""
        c = np.asarray(handle.center, float)
        d = float(np.linalg.norm(c - self._bar))
        self.log.append({"refine_cm": round(100 * d, 1)})
        if d > self.cfg.refine_tol_m:
            return f"handle estimate moved {100 * d:.1f} cm between the first look and the stance (max {100 * self.cfg.refine_tol_m:.0f} cm)"
        self._bar = c.copy()
        if self.geo is not None:
            self.geo = DoorGeometry.from_handle(self.task, c, self._bar_axis, self.geo.n.tolist() + [0.0], getattr(handle, "standoff_m", None))
        return ""

    def _closure_now(self) -> float:
        return 1.0 if self.phase in ("close", "open") or (self.phase == "hold") else 0.0

    def _safety_checks(self, now, obs) -> str:
        tilt = tilt_deg(obs.roll, obs.pitch)
        if tilt > self.cfg.tilt_hard_deg:
            return f"pelvis tilt {tilt:.1f} deg > {self.cfg.tilt_hard_deg:.0f}"
        if tilt > self.cfg.tilt_abort_deg:                 # SONIC sways past 10 deg while walking; a sustained lean is the fault
            self._tilt_since = self._tilt_since if self._tilt_since is not None else now
            if now - self._tilt_since > self.cfg.tilt_abort_s:
                return f"pelvis tilt {tilt:.1f} deg > {self.cfg.tilt_abort_deg:.0f} for more than {self.cfg.tilt_abort_s:.1f} s"
        else:
            self._tilt_since = None
        if self._last_q10 is not None:
            q = self._q10(obs.joints)
            for name, v, (lo, hi) in zip(CHAIN, q, self._ranges):
                if v < lo + self.cfg.joint_margin_rad or v > hi - self.cfg.joint_margin_rad:
                    return f"joint {name} at {v:.3f} rad is within {self.cfg.joint_margin_rad} rad of its limit"
        return ""

    def _ik_watch(self, now, err: float) -> str:
        if err > self.cfg.ik_err_abort_m:
            self._ik_bad_since = self._ik_bad_since if self._ik_bad_since is not None else now
            if now - self._ik_bad_since > self.cfg.ik_err_abort_s:
                return f"arm error {100 * err:.1f} cm for more than {self.cfg.ik_err_abort_s:.1f} s"
        else:
            self._ik_bad_since = None
        return ""

    # ------------------------------------------------------------------ phases
    def _plan_worker(self) -> None:
        """Background stance search (plan_in_thread): the control ticks only poll it, so they stay short whatever the CPU."""
        try:
            obs = SimpleNamespace(pose=self._plan_pose)
            for c in self._search:
                if self._plan_stop:
                    return
                if c is None:
                    continue
                why, clear = self._reject(c, obs)
                if why:
                    self._rejects[why] = self._rejects.get(why, 0) + 1
                else:
                    self._cands.append((min(clear, 0.15), c))
        except Exception as exc:  # noqa: BLE001 - reported by the next tick as an abort
            self._plan_error = f"plan error: {type(exc).__name__}: {exc}"
        finally:
            self._plan_done = True

    def _p_plan(self, now, obs):
        import time as _time

        if self._plan_thread is not None:
            if self._plan_error:
                self.abort(now, self._plan_error)
                return self._out(ZERO, None)
            if not self._plan_done:
                return self._out(ZERO, None, {"candidates": len(self._cands), "planning": True})
            return self._choose(now, obs)

        t_end = _time.perf_counter() + self.cfg.plan_budget_s
        for k in range(int(self.cfg.plan_candidates_per_tick)):
            if k > 0 and _time.perf_counter() > t_end:      # time budget per tick: the control loop must stay at its rate
                break
            try:
                c = next(self._search)
            except StopIteration:
                return self._choose(now, obs)
            if c is None:
                continue
            why, clear = self._reject(c, obs)
            if why:
                self._rejects[why] = self._rejects.get(why, 0) + 1
            else:
                self._cands.append((min(clear, 0.15), c))
        return self._out(ZERO, None, {"candidates": len(self._cands)})  # noqa: E501

    def _reject(self, c, obs) -> tuple:
        """(reason or "", smallest planned clearance in m)."""
        cfg = self.cfg
        dist = math.hypot(c.stance_xy[0] - obs.pose[0], c.stance_xy[1] - obs.pose[1])
        if dist > cfg.max_stance_walk_m:
            return "stance too far", 0.0
        if cfg.stage == "reach_free_air":
            return "", 1.0
        geo = self.geo
        p0 = np.array(c.stance_xy)
        rel0 = p0 - geo.hinge
        # the nominal path: the stance carried rigidly about the hinge, `lead_rad` ahead of the door. A door that lags further (stuck, heavy)
        # is handled at run time: the base holds when its predicted pose would come within clearance_abort_m.
        end = math.radians(self.task.open_target_deg) if cfg.stage == "full" else 0.0
        clear = math.inf
        for th in np.linspace(0.0, end, max(2, int(math.degrees(end) / 5) + 1)):
            lead = cfg.lead_rad if cfg.stage == "full" else 0.0
            p = geo.hinge + geo.rot(th + lead) @ rel0
            clear = min(clear, geo.clearance(p, c.heading + geo.sigma * (th + lead), th, cfg.body))
            if clear < cfg.plan_clearance_m:
                return "arc clearance", clear
        if cfg.stage == "full":
            tw = geo.opening_tangent(p0)
            tbx = math.cos(c.heading) * tw[0] + math.sin(c.heading) * tw[1]
            if tbx < -0.2 and not cfg.allow_reverse:
                return "needs reverse walking", clear
        return "", clear

    def _choose(self, now, obs):
        cfg = self.cfg
        if not self._cands:
            self.abort(now, "no reachable stance: " + (", ".join(f"{k} x{v}" for k, v in sorted(self._rejects.items())) or "IK found none"))
            return self._out(ZERO, None)
        self._cands.sort(key=lambda kc: (-kc[0], -kc[1].margin))      # most planned clearance (capped at 15 cm), then joint margin
        self.plan_clearance, c = self._cands[0]
        self.cand = c
        dist = math.hypot(c.stance_xy[0] - obs.pose[0], c.stance_xy[1] - obs.pose[1])
        need_walk = dist > cfg.pos_tol_m or cfg.stage == "full"
        if need_walk and cfg.stage != "reach_free_air":
            lim = self.limits.base_vel_max
            if max(lim[0], lim[1]) < cfg.min_walk_mps:
                self.abort(now, f"S1 base_vel_max (vx {lim[0]:.2f}, vy {lim[1]:.2f} m/s) is below SONIC's minimum walking command "
                                f"{cfg.min_walk_mps:.2f} m/s: the base could neither walk to the stance nor follow the door")
                return self._out(ZERO, None)
        self._walk_sub = "turn_to_point" if dist > cfg.pos_tol_m else "turn_to_heading"
        if cfg.stage == "reach_free_air" and dist > cfg.pos_tol_m:
            self.abort(now, f"reach_free_air: the virtual bar needs the robot to move {dist:.2f} m; it must not walk")
            return self._out(ZERO, None)
        self._enter("walk", now, stance=[round(v, 3) for v in c.stance_xy], heading_deg=round(math.degrees(c.heading), 1),
                    approach_deg=c.approach_deg, axis_sign=c.axis_sign, margin=round(c.margin, 3), plan_clearance_cm=round(100 * self.plan_clearance, 1),
                    n_candidates=len(self._cands))
        return self._out(ZERO, None)

    def _p_walk(self, now, obs):
        cfg, c = self.cfg, self.cand
        x, y, yaw = self.filtered_pose(obs)
        d = np.array(c.stance_xy) - np.array([x, y])
        dist = float(np.linalg.norm(d))
        v, wz = np.zeros(2), 0.0
        if self._walk_sub != "turn_to_heading" and dist <= cfg.pos_tol_m:
            self._walk_sub = "turn_to_heading"
        if self._walk_sub == "turn_to_point":
            err = _wrap(math.atan2(d[1], d[0]) - yaw)
            wz = self._yaw_rate(err, 0.0)
            if abs(err) < cfg.turn_first_rad / 2:
                self._walk_sub = "go"
        elif self._walk_sub == "go":
            err = _wrap(math.atan2(d[1], d[0]) - yaw)
            if abs(err) > cfg.turn_first_rad:
                self._walk_sub = "turn_to_point"
            else:                                       # straight ahead in the body frame (no sideways step), gentle heading correction
                v = np.array([math.cos(yaw), math.sin(yaw)]) * self._walk_speed(dist)
                wz = max(-cfg.walk_wz_max, min(cfg.walk_wz_max, self._yaw_rate(err, cfg.yaw_tol_rad)))
        else:
            err = _wrap(c.heading - yaw)
            if abs(err) <= cfg.yaw_tol_rad:
                self._enter("settle", now)
                return self._out(ZERO, None)
            wz = self._yaw_rate(err, 0.0)
        info = {"dist": round(dist, 3), "sub": self._walk_sub}
        base = self._ramp(self._base(v, wz, yaw), info)
        info["flags"] = list(self._flags)
        return self._out(base, None, info)

    def _p_settle(self, now, obs):
        if now - self._t_phase >= self.cfg.settle_s:
            j = obs.joints
            self._hold_body = [float(j[n]) for n in UPPER_BODY_JOINTS]
            self._hold_left = [float(j[n]) for n in LEFT_HAND_JOINTS]
            q = self._q10(j)
            self._set_p = np.array(self.kin.fk(q).position)
            self._corr = np.zeros(3)
            self._back_off = self.cfg.pre_distance_m
            self._last_q10 = q
            self._enter("pregrasp", now)
        return self._out(ZERO, None)

    def _servo(self, now, obs, bar_w, Rw_w, approach_w, back_off, speed, closure, filt: bool = True):
        """Move the Cartesian setpoint toward the target at `speed`, IK on the measured joints, closed-loop correction. Returns (targets,
        info, reached, error string)."""
        q = self._q10(obs.joints)
        meas_p = np.array(self.kin.fk(q).position)
        goal = self._ik_target(bar_w, Rw_w, back_off, approach_w, obs)
        g = self._filter_goal(np.array(goal.position)) if filt else np.array(goal.position)   # no filter while the base and door move
        d = g - self._set_p
        n = float(np.linalg.norm(d))
        if n > 1e-4:
            self._set_p = self._set_p + d / n * min(speed * self._dt, n) if speed > 0 else g.copy()
        r = self.kin.ik(Pose(tuple(self._set_p + self._corr), goal.quat), q, ori_weight=1.0, max_iters=60)
        track = float(np.linalg.norm(self._set_p - meas_p))
        cfg = self.cfg
        if r.pos_err_m < 0.02:                     # anti-windup: integrate only while the corrected target is reachable
            self._corr = np.clip(self._corr + cfg.corr_gain * (self._set_p - meas_p) * self._dt, -cfg.corr_clip_m, cfg.corr_clip_m)
        self._last_q10 = r.q.copy()
        # SONIC holds the arm with a steady 5-15 cm offset that the measured-hand correction removes (the Isaac door script). The abort judges
        # the error AFTER correction: the IK residual, or the tracking error once the correction has run out (saturated); a tracking
        # error the correction is still absorbing only aborts after corr_converge_s.
        saturated = bool(np.any(np.abs(self._corr) >= 0.95 * cfg.corr_clip_m))
        err = self._ik_watch(now, max(r.pos_err_m, track if saturated else 0.0))
        if not err and track > cfg.ik_err_abort_m:
            self._track_bad_since = self._track_bad_since if self._track_bad_since is not None else now
            if now - self._track_bad_since > cfg.corr_converge_s:
                err = f"arm error {100 * track:.1f} cm for more than {cfg.corr_converge_s:.1f} s despite the correction"
        else:
            self._track_bad_since = None
        reached = self._settled(float(np.linalg.norm(g - self._set_p)), float(np.linalg.norm(g - meas_p)))
        info = {"ik_cm": round(100 * r.pos_err_m, 1), "track_cm": round(100 * track, 1), "to_goal_cm": round(100 * float(np.linalg.norm(g - meas_p)), 1),
                "corr_cm": [round(100 * float(v), 1) for v in self._corr]}
        return self._targets(r.q, closure), info, reached, err

    def _filter_goal(self, g):
        """First-order low-pass of the arm goal (pelvis frame): the goal comes from the noisy pose every tick."""
        tau = self.cfg.goal_filter_s
        if getattr(self, "_goal_f", None) is None or tau <= 0:
            self._goal_f = np.array(g, float)
        else:
            self._goal_f = self._goal_f + (self._dt / (tau + self._dt)) * (np.asarray(g, float) - self._goal_f)
        return self._goal_f

    def _settled(self, set_to_goal: float, meas_to_goal: float) -> bool:
        """Reached = setpoint within goal_tol of the goal and the measured hand within reach_tol, for reach_settle_ticks ticks in a row."""
        ok = set_to_goal < self.cfg.goal_tol_m and meas_to_goal < self.cfg.reach_tol_m
        self._reach_n = self._reach_n + 1 if ok else 0
        return self._reach_n >= self.cfg.reach_settle_ticks

    def _bar_frame(self):
        c = self.cand
        return self._bar, c.wrist_R_world, c.approach_dir

    def _p_pregrasp(self, now, obs):
        bar, Rw, ap = self._bar_frame()
        arm, info, reached, err = self._servo(now, obs, bar, Rw, ap, self.cfg.pre_distance_m, self.cfg.setpoint_speed_mps, 0.0)
        if err:
            self.abort(now, err)
            return self._out(ZERO, arm if self.status == RUNNING else self.stop_targets(), info)
        if reached:
            self._enter("approach", now)
        return self._out(ZERO, arm, info)

    def _p_approach(self, now, obs):
        cfg = self.cfg
        self._back_off = max(0.0, self._back_off - cfg.approach_speed_mps * self._dt)
        bar, Rw, ap = self._bar_frame()
        arm, info, reached, err = self._servo(now, obs, bar, Rw, ap, self._back_off, cfg.approach_speed_mps * 4, 0.0)
        if err:
            self.abort(now, err)
            return self._out(ZERO, self.stop_targets(), info)
        if self._back_off <= 0.0 and reached:
            if cfg.stage == "reach_free_air":
                self._release_from = self._last_q10.copy()
                self._enter("hold", now)
            else:
                self._enter("close", now)
        return self._out(ZERO, arm, {**info, "back_off_cm": round(100 * self._back_off, 1)})

    def _measured_closure(self, obs) -> float:
        return self.hand.joints_to_closure([obs.joints[n] for n in RIGHT_HAND_JOINTS])

    def _bar_offset(self, obs) -> np.ndarray:
        pocket, _ = self._pocket_world(self._q10(obs.joints), obs)
        return self._bar - pocket

    def _across_along(self, off) -> tuple:
        along = float(off @ self._bar_axis)
        return float(np.linalg.norm(off - along * self._bar_axis)), along

    def _p_close(self, now, obs):
        """Two steps (X1: 'bar 2.7 cm off the pocket after the close'): (1) align: hand open, servo on, until the mean pocket offset over
        the last close_avg_s is within close_align_tol ACROSS the bar (the approach only requires reach_tol = 3 cm), at most close_align_s;
        (2) fingers close for close_s. The 2 cm check then uses the mean offset of the last close_avg_s (one noisy tick must not decide)."""
        cfg = self.cfg
        if getattr(self, "_close_hist_phase", None) != self._t_phase:
            self._close_hist_phase, self._close_hist, self._close_t = self._t_phase, [], None
        off_now = self._bar_offset(obs)
        self._close_hist.append((now, off_now))
        while self._close_hist and self._close_hist[0][0] < now - cfg.close_avg_s - 1e-9:
            self._close_hist.pop(0)
        off_mean = np.mean([o for _, o in self._close_hist], axis=0)
        across_m, _ = self._across_along(off_mean)
        if self._close_t is None:
            aligned = across_m <= cfg.close_align_tol_m and now - self._close_hist[0][0] >= min(cfg.close_avg_s, 2 * self._dt) - 1e-9
            if aligned:
                self._close_t = now
                self.log.append({"t": now, "close_fingers": True, "aligned": True, "across_cm": round(100 * across_m, 1)})
            elif now - self._t_phase >= cfg.close_align_s:
                # NOT aligned in time: never close unaligned (Isaac push s5/s6 closed at 1.8-2.1 cm across and missed the bar). Back off to the
                # pre-grasp and approach again (close_align_retries), then abort into the fallback with the hand open
                bar, Rw, ap = self._bar_frame()
                if getattr(self, "_align_retries", cfg.close_align_retries) > 0:
                    self._align_retries = getattr(self, "_align_retries", cfg.close_align_retries) - 1
                    self.log.append({"t": now, "retry": f"not aligned: {100 * across_m:.1f} cm across the bar"})
                    self._back_off = cfg.pre_distance_m
                    self._enter("approach", now, retry=True)
                    arm, info, _, _ = self._servo(now, obs, bar, Rw, ap, self._back_off, cfg.approach_speed_mps * 4, 0.0)
                    return self._out(ZERO, arm, info)
                self.abort(now, f"hand not aligned with the bar: {100 * across_m:.1f} cm across after {cfg.close_align_s:.1f} s (retried)")
                return self._out(ZERO, self.stop_targets() if self.status == RUNNING else self._final_arm, {"across_cm": round(100 * across_m, 1)})
        closing = self._close_t is not None
        bar, Rw, ap = self._bar_frame()
        arm, info, _, err = self._servo(now, obs, bar, Rw, ap, 0.0, 0.0, 1.0 if closing else 0.0)
        info["across_cm"] = round(100 * across_m, 1)
        if err:
            self.abort(now, err)
            return self._out(ZERO, self.stop_targets(), info)
        if not closing or now - self._close_t < cfg.close_s:
            return self._out(ZERO, arm, info)
        closure = self._measured_closure(obs)
        if not closure < cfg.empty_closure:
            self.abort(now, f"closed on nothing (measured closure {closure:.2f})")
            return self._out(ZERO, self.stop_targets(), info)
        off = off_mean
        across, along = self._across_along(off)
        if across > cfg.grasp_across_tol_m or abs(along) > cfg.grip_along_tol_m:
            self.abort(now, f"bar not in the pocket after the close (across {100 * across:.1f} cm, along {100 * along:.1f} cm, "
                            f"mean of {cfg.close_avg_s:.1f} s)")
            return self._out(ZERO, self.stop_targets(), info)
        self._grip_off = off                    # bar minus measured pocket at angle 0: rotates with the panel
        self._theta, self._theta_hist = 0.0, [(now, 0.0)]
        self._open_t0 = now
        rp = np.array(obs.pose[:2])
        self._rel_p0, self._psi0, self._th_ref = rp - self.geo.hinge, obs.pose[2], 0.0
        if self.cfg.stage == "touch":
            self._release_from = self._last_q10.copy()
            self._enter("hold", now, closure=round(closure, 2))
        else:
            self._enter("open", now, closure=round(closure, 2), grip_off_cm=[round(100 * float(v), 1) for v in off])
        return self._out(ZERO, arm, info)

    def _p_hold(self, now, obs):
        closure = 1.0 if self.cfg.stage == "touch" else 0.0
        arm = self._targets(self._release_from, closure)
        if self.cfg.stage == "touch":
            g = self._grip_check(obs)
            if g:
                self.abort(now, g)
                return self._out(ZERO, self.stop_targets())
        if now - self._t_phase >= self.cfg.hold_s:
            self._enter("release", now)
        return self._out(ZERO, arm)

    def estimate_angle(self, obs) -> tuple:
        """(door angle estimate, pocket position) from the measured hand. The grasp offset recorded at the close rotates with the panel."""
        pocket, _ = self._pocket_world(self._q10(obs.joints), obs)
        th = self._theta
        for _ in range(3):
            bar = pocket + self.geo.rot3(th) @ self._grip_off
            th = self.geo.angle_of(bar[:2])
        return th, pocket

    def _grip_check(self, obs) -> str:
        th, pocket = self.estimate_angle(obs)
        bar = pocket + self.geo.rot3(th) @ self._grip_off
        radial = abs(self.geo.radial_error(bar[:2]))
        dz = abs(bar[2] - self.geo.bar0[2])
        closure = self._measured_closure(obs)
        if radial > self.cfg.grip_tol_m:
            return f"grip lost: hand {100 * radial:.1f} cm off the handle's circle"
        if dz > self.cfg.grip_along_tol_m:
            return f"grip lost: hand {100 * dz:.1f} cm off the handle's height"
        if not closure < self.cfg.empty_closure:
            return f"grip lost: fingers closed on nothing (closure {closure:.2f})"
        return ""

    def _p_open(self, now, obs):
        cfg, geo = self.cfg, self.geo
        g = self._grip_check(obs)
        if g:
            self.abort(now, g)
            return self._out(ZERO, self.stop_targets())
        th, _ = self.estimate_angle(obs)
        win = [(t_, a_) for t_, a_ in self._theta_hist if now - t_ <= 0.25 + 1e-9]          # jump gate: ~0.25 s mean rate, and one-tick step
        rate = abs(th - win[0][1]) / max(now - win[0][0], 1e-3) if win and now - win[0][0] >= 0.15 else 0.0
        step = abs(th - self._theta)
        if rate > math.radians(cfg.max_door_rate_deg_s) or step > math.radians(cfg.max_door_step_deg):
            self.abort(now, f"door angle jumped {math.degrees(th - self._theta):+.1f} deg in one tick "
                            f"({math.degrees(rate):.0f} deg/s over 0.25 s)")
            return self._out(ZERO, self._final_arm if self.status != RUNNING else self._hold_out())
        self._theta = th
        self._theta_hist.append((now, th))
        while len(self._theta_hist) > 2 and self._theta_hist[1][0] <= now - cfg.stall_window_s:
            self._theta_hist.pop(0)
        t_old, th_old = self._theta_hist[0]
        if now - self._open_t0 >= cfg.stall_window_s and now - t_old >= cfg.stall_window_s * 0.9 \
                and math.degrees(th - th_old) < cfg.min_progress_deg:
            self.abort(now, f"door not opening: {math.degrees(th - th_old):.1f} deg in {now - t_old:.1f} s")
            return self._out(ZERO, self.stop_targets())
        info = {"door_deg": round(math.degrees(th), 1)}
        fp = self.filtered_pose(obs)
        p = np.array(fp[:2])
        yaw = fp[2]
        clr = geo.clearance(p, yaw, th, cfg.body)
        info["clearance_cm"] = round(100 * clr, 1)
        cg = self._clearance_gate(now, clr)
        if cg:
            self.abort(now, cg)
            return self._out(ZERO, self.stop_targets(), info)
        band = clr < cfg.clearance_abort_m              # too close: do not advance the door, base only moves away from the obstacle
        if band:
            info["clearance_band"] = True
        if math.degrees(th) >= self.task.open_target_deg:
            self._release_from = self._last_q10.copy()
            self._enter("release", now, door_deg=round(math.degrees(th), 1))
            return self._out(ZERO, self._targets(self._last_q10, 1.0), info)
        # arm: keep the bar in the pocket where the (estimated) door has moved it
        th_a = th + (0.0 if band else (cfg.arm_lead_rad_push if self.task.mode == "push" else cfg.arm_lead_rad_pull))
        bar = geo.bar_at(th_a)
        Rw = geo.rot3(th_a) @ self.cand.wrist_R_world
        arm, sinfo, _, err = self._servo(now, obs, bar, Rw, geo.rot3(th_a) @ self.cand.approach_dir, 0.0, 0.0, 1.0, filt=False)
        info.update(sinfo)
        if err:
            self.abort(now, err)
            return self._out(ZERO, self.stop_targets(), info)
        ik_cm = sinfo["ik_cm"] / 100.0
        # base: follow the door as a rigid body about the hinge, leading it (ratchet + stretch, capped: no windup)
        if ik_cm > cfg.stretch_ik_m and not band:        # the arm is at the end of its reach: the base must get farther ahead
            self._th_ref += cfg.stretch_rad_s * self._dt
        self._th_ref = min(max(self._th_ref, th + cfg.lead_rad), th + cfg.max_lead_rad)
        p_des = geo.hinge + geo.rot(self._th_ref) @ self._rel_p0
        e = p_des - p
        dist = float(np.linalg.norm(e))
        # the Isaac door script gated the pull on the door normal; the arc tangent is used for both modes here (the "rigid" gate of the reviewer):
        # with the normal gate the base stops following beyond ~60 deg and the panel closes in on the body (kinematic stand-in).
        ref_dir = geo.opening_tangent(p) if cfg.base_gate == "tangent" else geo.n
        v = np.zeros(2)
        if dist > 0.03 and float(e @ ref_dir) > 0.0:
            v = e / dist * self._walk_speed(dist)
        if float(np.linalg.norm(v)) > 0:
            if clr < cfg.clearance_slow_m:
                v = v / np.linalg.norm(v) * cfg.min_walk_mps           # slow = the slowest walking command
            ahead = min(float(np.linalg.norm(v)) * cfg.clearance_lookahead_s, dist)     # the base stops at its target: predict no further
            pred = p + v / np.linalg.norm(v) * ahead
            pc = geo.clearance(pred, yaw, th, cfg.body)
            if pc < cfg.clearance_abort_m and pc <= clr + 1e-4:
                v = np.zeros(2)                                          # would come (or stay) too close: hold the base this tick
                info["clearance_hold"] = True
        dpsi = _wrap(self._psi0 + geo.sigma * self._th_ref - yaw)
        wz = self._yaw_rate(dpsi, 0.05)
        base = self._ramp(self._base(v, wz, yaw), info)
        info.update({"th_ref_deg": round(math.degrees(self._th_ref), 1), "flags": list(self._flags)})
        return self._out(base, arm, info)

    def _p_release(self, now, obs):
        cfg = self.cfg
        if not hasattr(self, "_open_at") or self._open_at is None or self._open_at[0] != id(self._release_from):
            gripping = self._measured_closure(obs) < cfg.empty_closure            # the hand is on the bar
            self._open_at = (id(self._release_from), None if gripping else now)
        if self._open_at[1] is None:                 # hold the grip until the base has stopped (the runtime ramps it down), capped
            still = obs.base_speed is not None and obs.base_speed <= cfg.still_speed_mps
            if still or now - self._t_phase >= cfg.release_grip_hold_s:
                self._open_at = (self._open_at[0], now)
            else:
                return self._out(ZERO, self._targets(self._release_from, 1.0), {"waiting_for_base_stop": True})
        arm = self._targets(self._release_from, 0.0)
        if now - self._open_at[1] >= self.cfg.release_s:
            closure = self._measured_closure(obs)
            if not closure < self.cfg.open_closure_max:
                if now - self._open_at[1] > self.cfg.timeouts["release"] * 0.9 - cfg.release_grip_hold_s:
                    return self._fail_now(now, (self.reason + "; " if self.reason else "") + f"hand did not open (closure {closure:.2f})")
                return self._out(ZERO, arm)
            self._back_off = 0.0
            self._retreat_th = self._theta if self.geo is not None and hasattr(self, "_theta") else 0.0
            pocket, _ = self._pocket_world(self._q10(obs.joints), obs)
            self._set_p = np.array(self.kin.fk(self._q10(obs.joints)).position)
            self._corr = np.zeros(3)                   # the pull's closed-loop correction must not carry into the retreat (a jump)
            self._ik_bad_since = None
            self._retreat_bar = pocket
            self._enter("retreat", now)
        return self._out(ZERO, arm)

    def _p_retreat(self, now, obs):
        cfg = self.cfg
        th = self._retreat_th
        R = self.geo.rot3(th) if self.geo is not None else np.eye(3)
        self._back_off = min(cfg.retreat_m, self._back_off + 2 * cfg.approach_speed_mps * self._dt)
        arm, info, reached, err = self._servo(now, obs, self._retreat_bar, R @ self.cand.wrist_R_world, R @ self.cand.approach_dir,
                                              self._back_off, 4 * cfg.approach_speed_mps, 0.0)
        if err:
            return self._fail_now(now, (self.reason + "; " if self.reason else "") + "retreat: " + err)
        if self._back_off >= cfg.retreat_m and (reached or now - self._t_phase > cfg.timeouts["retreat"] * 0.5):
            self._home_from = self._last_q10.copy()
            self._enter("home", now)
        return self._out(ZERO, arm, info)

    def _p_home(self, now, obs):
        s = min(1.0, (now - self._t_phase) / self.cfg.home_s)
        q = (1 - s) * self._home_from + s * np.array(SONIC_DEFAULT_CHAIN)
        self._last_q10 = q
        arm = self._targets(q, 0.0)
        if s >= 1.0:
            meas = self._q10(obs.joints)
            if float(np.max(np.abs(meas - np.array(SONIC_DEFAULT_CHAIN)))) < 0.15 or now - self._t_phase > self.cfg.timeouts["home"] * 0.9:
                if self.aborting:
                    self.status = FAILED
                    self._final_arm = None
                    self.log.append({"t": now, "failed": self.reason, "phase": "home"})
                    return self._out(ZERO, None)
                if self.task.pass_through and self.cfg.stage == "full":
                    self._enter("pass", now)
                    return self._out(ZERO, None)
                return self._done(now)
        return self._out(ZERO, arm)

    def _done(self, now):
        if self.aborting:
            return self._fail_now(now, self.reason)
        self.status = SUCCEEDED
        self._final_arm = None
        self.log.append({"t": now, "succeeded": True, "door_deg": round(math.degrees(getattr(self, "_theta", 0.0)), 1)})
        return self._out(ZERO, None)

    def _p_pass(self, now, obs):
        """Push doors: walk straight through the opening (facing -n), the door assumed to stay where it was released."""
        cfg, geo = self.cfg, self.geo
        p, yaw = np.array(obs.pose[:2]), obs.pose[2]
        if -geo.side_of_plane(p) >= self.task.pass_distance_m:
            return self._done(now)
        face = math.atan2(-geo.n[1], -geo.n[0])
        err = _wrap(face - yaw)
        clr = geo.clearance(p, yaw, self._theta, cfg.body)
        cg = self._clearance_gate(now, clr, " while passing")
        if cg:
            self.abort(now, cg)
            return self._out(ZERO, None)
        v = np.zeros(2)
        info = {"clearance_cm": round(100 * clr, 1)}
        if abs(err) < cfg.turn_first_rad / 2:
            v = -geo.n * cfg.min_walk_mps
            pc = geo.clearance(p + v * cfg.clearance_lookahead_s, yaw, self._theta, cfg.body)
            if pc < cfg.clearance_abort_m and pc <= clr + 1e-4:
                if clr >= cfg.clearance_abort_m:              # the opening itself is narrower than the body model
                    self.abort(now, "doorway too narrow for the body model")
                    return self._out(ZERO, None)
                v = np.zeros(2)                                # already in the band and walking on does not help: hold (band timer runs)
                info["clearance_hold"] = True
        base = self._ramp(self._base(v, self._yaw_rate(err, cfg.yaw_tol_rad / 2), yaw), info)
        info["flags"] = list(self._flags)
        return self._out(base, None, info)


def free_air_handle(pose, kin: G1ArmKinematics, cfg: DoorSkillConfig):
    """reach_free_air stage: a virtual vertical bar placed so that the best grasp candidate's stance is the robot's CURRENT pose (no walking).
    Returns a handle-like object in the map frame, or None when the search finds nothing."""
    from types import SimpleNamespace

    cands = GS.search([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0], distances=cfg.search_distances, laterals=cfg.search_laterals,
                      heading_offsets_deg=cfg.search_heading_offsets_deg, approach_deg=cfg.search_approach_deg,
                      pre_distance=cfg.pre_distance_m, kin=kin, fk_bias=tuple(cfg.fk_bias), pelvis_z=cfg.pelvis_height_m)
    if not cands:
        return None
    c = cands[0]
    rot = pose[2] - c.heading
    R = rz3(rot)
    s = np.array([c.stance_xy[0], c.stance_xy[1], 0.0])
    t = np.array([pose[0], pose[1], 0.0]) - R @ s
    centre = R @ np.array([0.0, 0.0, 1.0]) + t
    normal = R @ np.array([0.0, -1.0, 0.0])
    return SimpleNamespace(center=centre, axis=np.array([0.0, 0.0, 1.0]), plane_normal=normal, standoff_m=0.04, kind="bar",
                           orientation="vertical", length_m=0.12)
