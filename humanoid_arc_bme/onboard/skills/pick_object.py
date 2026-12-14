"""Object pick and place on the robot path: a one-hand side grasp of a cup or bottle, or a two-hand lift of a box, from the object's pose and size.

Same pattern as the door skill (skills/door.py): a state machine stepped at ~20 Hz from MEASURED joints and the localizer pose only, returning
upper-body joint targets (base always zero: the robot stands where the operator or the executor put it), with abort conditions and a safe fallback.

    cylinder (cup, bottle): plan -> pregrasp -> approach (palm first, horizontal) -> close -> lift -> place (to the place point) -> release
                            -> retreat -> home
    box (two hands):        plan -> pregrasp (both palms outside the side faces) -> approach (squeeze) -> lift -> place -> release (palms out)
                            -> home

The grasp comes from grasp_search's palm-first geometry (manipulation/grasp_search.py): the cylinder's axis plays the bar's part, the pocket is
moved out by the extra radius (`pocket_for_radius`, an ASSUMED geometry). Planning is from the CURRENT pose (no stance search, no walking):
the object must already be within reach (the executor's Pick path docks the robot first).

Aborts: STOP, pelvis tilt, joint-limit proximity, IK/tracking error > 8 cm for > 1 s, phase timeouts, pose lost, closed on nothing, object lost
while lifted (one hand: the fingers close fully; box: the palms' measured separation leaves the box width). Fallback: before the object is held,
open the hand(s) and return to SONIC's default pose; once it is held, HOLD the arms where they are with the hand(s) closed (opening would drop
the object: the executor's rule) and report the failure.

ASSUMED, not measured: the left hand mirrors the right (palm normal = wrist -y), the Dex3 wraps a cup of radius <= 4.5 cm, box faces are
vertical and the box is light enough for a two-palm squeeze. numpy only.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass, field

import numpy as np

from ..api.safety import Limits
from ..g1_layout import LEFT_ARM_JOINTS, LEFT_HAND_JOINTS, RIGHT_ARM_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS, WAIST_JOINTS
from ..geometry import quat_to_matrix
from ..manipulation import grasp_search as GS
from ..manipulation import hand_hull as HH
from ..manipulation.dex3 import Dex3Hand
from ..manipulation.kinematics import G1ArmKinematics, _matrix_to_quat
from ..paths import CONFIG_DIR
from ..pipeline.interfaces import Pose
from .door import ArmTargets, DoorObservation, pelvis_transform, tilt_deg
from . import pick_safety as PS

RUNNING, SUCCEEDED, FAILED = "running", "succeeded", "failed"
ZERO = (0.0, 0.0, 0.0)
LEFT_DEFAULT = (0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0)
HAND_HULL_PATH = CONFIG_DIR / "dex3_right_hand_hull.json"   # measured Dex3 hand (scripts/isaac/hand_hull_dump.py)
# Where the object's centre stands before the arm moves, per grasp style: (ahead of the pelvis, toward the grasping arm's side), metres.
# One table for the robot executor and the Isaac harness. top: the old demo's stance, solvable with the waist pitch held (SONIC) and
# validated under SONIC in Isaac (cup / mug, 2026-12-11); side: the offline reach sweep's dock pose (joint margin 0.049).
STANCE_M = {"top": (0.42, 0.18), "side": (0.275, 0.35)}
# top: NOT the kinematic reach set's deepest point (0.43, 0.21): there the arm reaches 3 cm further out and SONIC answered with waist
# roll / pitch at their limits and up to 17 deg tilt (Isaac k1, mug 1 of 4) against mug 4 of 4 here (j1/j2). Balance, not only reach.
TIMEOUTS = {"plan": 40.0, "ready": 30.0, "pregrasp": 30.0, "approach": 30.0, "close": 4.0, "grip": 4.0, "lift": 8.0, "place": 15.0, "release": 4.0, "retreat": 8.0,
            "home": 40.0}
HELD = ("lift", "rise", "carry", "place")


@dataclass(frozen=True)
class ObjectSpec:
    """The object in the MAP frame. `kind`: "cylinder" (radius_m, height_m; axis vertical) or "box" (size_m = (length along yaw, width
    across yaw, height), yaw_rad). `center` is the geometric centre."""

    kind: str
    center: tuple
    radius_m: float = 0.0
    height_m: float = 0.0
    size_m: tuple = (0.0, 0.0, 0.0)
    yaw_rad: float = 0.0

    def __post_init__(self):
        if self.kind not in ("cylinder", "box"):
            raise ValueError("object kind must be cylinder or box")
        if len(self.center) != 3 or not all(math.isfinite(float(v)) for v in self.center):
            raise ValueError("object center: 3 finite numbers")
        if self.kind == "cylinder" and not (0.01 <= self.radius_m <= 0.10 and 0.03 <= self.height_m <= 0.5):
            raise ValueError("cylinder: radius 0.01-0.10 m, height 0.03-0.5 m")
        if self.kind == "box" and not (len(self.size_m) == 3 and all(0.02 <= float(v) <= 0.8 for v in self.size_m)):
            raise ValueError("box: three sizes of 0.02-0.8 m")


@dataclass(frozen=True)
class PickConfig:
    pelvis_height_m: float = 0.788
    fk_bias: tuple = (0.004, 0.0, -0.044)      # SIM (door_plan.py), right hand; assumed mirrored for the left
    pre_distance_m: float = 0.08
    approach_speed_mps: float = 0.04
    setpoint_speed_mps: float = 0.10
    reach_tol_m: float = 0.03
    goal_tol_m: float = 0.01                    # reached = setpoint within this of the (filtered) goal, measured within reach_tol, for
    reach_settle_ticks: int = 3                 # this many ticks in a row (X1: the former 1 mm test never passed with 5 mm pose noise)
    goal_filter_s: float = 0.15                 # low-pass of the arm goal against pose noise (the base is still while the arms move)
    table_z_m: float | None = None              # top grasp: the table's height above the floor: the hand lifts past it straight up
    table_edge_m: float | None = None           # ... and behind its near edge (ahead of the body at the start)
    table_clear_m: float = 0.15                 # hand pocket above the table while passing the edge
    close_align_tol_m: float = 0.01             # one hand: fingers close only once the measured hand is this close to the grasp pose (mean
    close_align_s: float = 1.5                  # over close_avg_s; the approach ends at reach_tol = 3 cm); not by then: retry / abort, never close
    close_avg_s: float = 0.3
    close_retries: int = 1                      # closed on nothing: open, back off to the pre-grasp and approach again this many times
    # One-hand side/top grasp pocket for an object of radius r (grasp_search.pocket_for_radius): fitted to Isaac R23 (cup r 35 mm under the
    # stand-in: the true cup centre ended 1.1 cm short along the fingers and 1.4 cm too far from the palm with the old rule 0 / 1.0).
    # 0.38 / 0.5 put the r 35 mm pocket at (0.111, 0.0345) m = the old pocket corrected by that offset. ONE geometry, +-1.5 cm: UNVERIFIED.
    cyl_pocket_dx_per_r: float = 0.38
    cyl_pocket_ky: float = 0.5
    grasp_z_inset_m: float = 0.02               # a grasp height offset keeps the pocket centre this far inside the object's top/bottom. The
                                                # Dex3 fingers span ~+-2.9 cm, so +3 cm on a 10 cm cup puts the top finger ~1 cm over the rim
                                                # (the test cup at the best reach pose plans exactly that; dz = 0 does not solve there): UNVERIFIED
    # grasp_style "top" = the OLD scripted pick-and-place strategy (skills/scripted_pick_place.py, 6/6 in IsaacLab): the wrist frame is the
    # robot's heading frame (fingers forward, palm to the LEFT, z up), the object centre sits at top_pocket in the wrist frame (12 cm along
    # the fingers, 4.5 cm toward the palm), the hand goes to a ready pose (top_ready_back_m behind, top_ready_up_m above the grasp: the
    # fingers do not sweep the object), then above the object (top_above_m), descends vertically, closes the fingers to FIXED angles
    # (top_grip_q, Dex3 order thumb_0..2, middle_0..1, index_0..1; the old index/middle 0.9, thumb 0 / -0.6 / -0.9), checks the grip
    # (fingers blocked short of the command) and lifts. "side" (default) = the palm-first side grasp above. One hand only.
    grasp_style: str = "side"
    top_pocket: tuple | None = None             # None: solved per object from the measured hand (manipulation/hand_hull.py, hand_hull_path);
                                                # a tuple fixes it (experiments). The old demo's (0.12, 0.045, 0) fits only its 5 cm box
    hand_hull_path: str = str(HAND_HULL_PATH)
    top_above_m: float = 0.15
    top_ready_back_m: float = 0.12              # the old demo's ready pose; when it does not solve, the nearest of top_ready_alt does
    top_ready_up_m: float = 0.20
    top_ready_alt: tuple = ((0.10, 0.15), (0.08, 0.15), (0.05, 0.15))
    top_clear_m: float = 0.04                   # the hand first rises where it is to the object's top + this (wrist height), so its
                                                # fingertips pass above the object when it then moves forward
    top_grip_q: tuple = (0.0, -0.6, -0.9, 0.9, 0.9, 0.9, 0.9)
    top_held_short_rad: float = 0.10            # held = some index/middle joint stopped this far short of top_grip_q (blocked by the object)
    top_grasp_dz_m: tuple = (0.0, 0.02, -0.02)
    top_wrist_yaw_rad: tuple = (0.0, -0.13, 0.13, -0.26, 0.26, -0.39, 0.39, -0.52)   # cylinder: wrist yaws (about the vertical, from the
                                                # heading) tried in order of size. 7.5 deg steps close the gaps 15 deg steps leave in the reach set
                                                # (mug, pitch held: 236 -> 303 of 368 stances on the 1 cm grid; stance_centre sweep 2026-12-11)
    waist_pitch_tracked: bool = True            # does the whole-body controller follow a commanded waist pitch? SONIC does NOT: commanded -0.132,
                                                # measured 0.004-0.025 through a whole pick (Isaac i1_mug_s2, 2026-12-11; yaw and roll follow), so a plan
                                                # that leans with it puts the hand short and the servo makes it up with roll and yaw at their bounds.
                                                # False (set by the SONIC callers: the robot executor, pick_skill_sim --controller sonic): plans hold the
                                                # pitch within +-waist_pitch_hold_rad. True: a controller that tracks it (stand-in, WBC, the test worlds)
    waist_pitch_hold_rad: float = 0.02
    box_palm_tilts_deg: tuple = (0.0, -20.0, 20.0, -35.0, 35.0)   # two hands: finger tilts about the palm normal tried; best joint margin wins
    box_min_margin: float = 0.0                 # two-hand plan: > 0 refuses plans whose smallest arm-joint margin (fraction of the range, over
                                                # grasp, pre-grasp, lift) is below it. 0 = off (R24 item 1 withdrawn: invalid runs)
    box_probe_closure: float = 0.5              # two-hand grip check before the lift: both hands close this far; with the box face against
    box_probe_s: float = 1.0                    # the palm the fingers stall (measured closure < box_probe_held), on air they close
    box_probe_held: float = 0.3                 # (R24: a run lifted and placed with the box untouched)
    box_waist_max_rad: tuple = (0.30, 0.05, 0.08)   # two-hand box plan: |waist yaw, roll, pitch| at most this (X1: pregrasp leaned the
                                                # torso, 17-19 deg pelvis tilt under SONIC); the plan fails rather than lean further
    close_s: float = 2.0
    empty_closure: float = 0.95                 # at or above: closed on nothing
    # ---- grasp verification, slip / drop, place safety (pick_safety.py). ALL SIM NUMBERS, to be confirmed on the robot (closure under a
    # real object, real Dex3 stall, real arm contact lag are unmeasured). Defaults conservative: they only ever make the skill stop / hold.
    grasp_min_closure: float = 0.10             # held needs measured closure >= this: below it the fingers hardly moved (hand not following the
                                                # command, or the object is far too big): "not closed", not a grasp (0 = off)
    grasp_stable_rate: float = 0.15             # closure rate (1/s) above which the hand still moves: no grasp verdict yet
    grasp_stable_wait_s: float = 1.5            # ... but at most this long after close_s (then the verdict is taken as it is)
    slip_closure_warn: float = 0.03             # one hand, while holding: closure grows this far past its baseline (the object slides out of
    slip_closure_drop: float = 0.05             # the fingers): warn = request a walk stop, keep holding; drop = abort holding (audit: <0.05)
    slip_sep_warn_m: float = 0.01               # two hands: palm separation grows this far past its baseline: warn / drop (box_slip_m 0.03
    slip_sep_drop_m: float = 0.02               # stays the hard limit)
    slip_rate_drop: float = 0.5                 # closure (1/s) or separation (m/s x 10) growing faster than this for slip_rate_s = drop
    slip_rate_s: float = 0.2
    slip_baseline_s: float = 0.5                # baseline = median of the first seconds after the lift starts
    hold_overdrive: float = 0.25                # STOP / HOLD / failure while holding: the hand command is capped at measured closure + this
                                                # (never raised): the Dex3 is position controlled, a command far past the stall = a hard squeeze
    carry_overdrive: float = 1.0                # the same cap during a normal carry. 1.0 = off (the grip command stays 1.0 as before the
                                                # change); a smaller value (0.3) lowers the squeeze, to be tuned with the object's weight
    place_contact_lag_m: float = 0.015          # while lowering: measured hand higher than its setpoint by this = the object touches down
    place_contact_s: float = 0.3                # ... for this long; the descent then stops (no pushing) and the hand opens
    place_release_max_tilt_deg: float = 8.0     # the hand opens only while the pelvis tilt is below this (else it waits, holding the pose)
    release_open_closure: float = 0.35          # retreat starts only when the measured closure is below this (the hand is open)
    release_wait_s: float = 2.5                 # the hand not open this long after release_s: fail holding the arm (never drag the object); keep
                                                # release_s + this below the release timeout (4 s)
    place_max_above_pelvis_m: float = 0.25      # put-down points higher than this above the pelvis are refused (overhead load)
    max_radius_m: float = 0.045                 # wider cylinders are refused (one hand)
    box_width_range_m: tuple = (0.15, 0.40)     # the two palms span this (G1 shoulder width ~0.4 m)
    squeeze_m: float = 0.015                    # palms aim this far inside each face
    box_slip_m: float = 0.03                    # measured palm separation off the box width by more than this = box lost
    lift_m: float = 0.08
    place_offset: tuple = (0.0, 0.0, 0.0)       # map frame: where to put it, relative to where it was picked
    carry: bool = False                          # after the lift: hold the object ("carry", arms held in the pelvis frame, grip checked
                                                 # every tick) until place_at(); False: place at place_offset right away
    headroom_m: float = 0.02                     # one hand: the grasp must also solve with the object this far off in x, y and z
    plan_in_thread: bool = False                 # the IK plan in a worker thread (the robot path: short control ticks)
    limit_extra_margin_rad: float = 0.02         # the solver keeps every joint this much further inside its S1 range than the abort
                                                 # threshold (Isaac R18: pregrasps at the wrist-yaw / waist-roll edge aborted 5/5)
    min_plan_margin: float = 0.0                 # fraction of each joint's range left at grasp, pre-grasp AND lift
    corr_gain: float = 0.8                       # measured-hand correction (door skill R15)
    corr_clip_m: float = 0.10
    corr_converge_s: float = 5.0
    one_hand_max_width_m: float = 0.09           # a box narrower than this (either horizontal side) is a one-hand grasp (glasses case)
    top_grasp_max_height_m: float = 0.06         # ... and if it is this flat, from above
    min_reach_z_m: float = -0.25                 # object centre below pelvis height by more than this: needs the squat posture
    allow_squat: bool = False                    # SONIC planner mode 4 (IDEL_SQUAT) with a height command: UNVERIFIED on the robot
    squat_mode: int = 4
    squat_object_above_pelvis_m: float = 0.012   # the object centre sits this far above the lowered pelvis (as the table cup standing)
    squat_min_pelvis_m: float = 0.35             # lowest pelvis height commanded (GUESS; = GrootPlannerController.posture_height_range[0];
                                                 # the deploy clamps squat heights at >= 0.2, its meaning (pelvis/root height) is UNVERIFIED)
    posture_settle_s: float = 3.0
    ik_err_abort_m: float = 0.08
    ik_err_abort_s: float = 1.0
    tilt_abort_deg: float = 15.0                # sustained tilt_abort_s (SONIC's gait sways past 10 deg), or tilt_hard_deg at once
    tilt_abort_s: float = 0.5
    tilt_hard_deg: float = 20.0
    joint_margin_rad: float = 0.02
    ik_extra_margin_rad: float = 0.04
    approach_deg: tuple = (0, 20, -20, 40, -40, 60, -60, 75, 90)
    grasp_z_offsets_m: tuple = (0.0, 0.03, -0.03)  # grasp a cylinder / tall box this far above or below its centre
    home_s: float = 3.0
    release_s: float = 1.0
    no_pose_s: float = 0.5
    timeouts: dict = field(default_factory=lambda: dict(TIMEOUTS))


def _rot(axis, a):
    """Rotation by `a` about the unit `axis` (Rodrigues)."""
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])



@functools.lru_cache(maxsize=256)
def pocket_for(hull_path: str, fp: "HH.Footprint"):
    """Cached pocket per (hull file, footprint). A solve takes seconds (2.5 s on the desktop, more on the Jetson) on top of the plan's own IK,
    so the objects the robot knows are solved at start-up (warm_pockets); a plan then only looks its pocket up."""
    return HH.solve_pocket(HH.cached_hull(hull_path), fp, x_range=(0.08, 0.20), y_range=(0.0, 0.12), z_range=(-0.06, 0.04))


def footprint_of(obj: "ObjectSpec", heading: float) -> "HH.Footprint":
    """The object's cross-section in the top grasp's wrist frame (= the heading frame): boxes in canonical form (Footprint.box)."""
    if obj.kind == "cylinder":
        return HH.Footprint(float(obj.height_m), radius_m=float(obj.radius_m))
    return HH.Footprint.box(float(obj.size_m[2]), (float(obj.size_m[0]), float(obj.size_m[1])), float(obj.yaw_rad) - heading)


def warm_pockets(objs, hull_path: str = str(HAND_HULL_PATH), box_yaws: int = 18):
    """Solve the top-grasp pockets of `objs` (ObjectSpec) in a daemon thread and return the thread: call at start-up for every object the
    robot knows. A box is solved at every canonical yaw (box_yaws steps over the quarter turn), a cylinder once."""
    import threading

    fps = []
    for o in objs:
        if o.kind == "cylinder":
            fps.append(footprint_of(o, 0.0))
        else:
            fps += list(dict.fromkeys(footprint_of(o, -k * (math.pi / 2) / box_yaws) for k in range(box_yaws)))
    th = threading.Thread(target=lambda: [pocket_for(hull_path, fp) for fp in fps], name="pocket-warm", daemon=True)
    th.start()
    return th


class PickObjectSkill:
    def __init__(self, obj: ObjectSpec, cfg: PickConfig, limits: Limits):
        self.obj, self.cfg, self.limits = obj, cfg, limits
        if cfg.grasp_style not in ("side", "top"):
            raise ValueError("grasp_style: side | top")
        if len(cfg.top_grip_q) != 7 or (cfg.top_pocket is not None and len(cfg.top_pocket) != 3):
            raise ValueError("top_grip_q: 7 Dex3 joints; top_pocket: None or 3 numbers")
        m = limits.pos_margin + cfg.joint_margin_rad + cfg.ik_extra_margin_rad
        self.kin_r = G1ArmKinematics("right", use_waist=True, margin_rad=m)
        self.kin_r.lower = self.kin_r.lower + cfg.limit_extra_margin_rad
        self.kin_r.upper = self.kin_r.upper - cfg.limit_extra_margin_rad
        self._margin = m
        self.hands = {"left": Dex3Hand("left", limits), "right": Dex3Hand("right", limits)}
        self.bias = np.array(cfg.fk_bias, float)
        self.two_hand = obj.kind == "box" and min(obj.size_m[0], obj.size_m[1]) > cfg.one_hand_max_width_m
        if not cfg.waist_pitch_tracked:                  # the controller holds the waist pitch itself: plan with it where it stays
            i = WAIST_JOINTS.index("waist_pitch_joint")
            self.kin_r.lower[i], self.kin_r.upper[i] = -cfg.waist_pitch_hold_rad, cfg.waist_pitch_hold_rad
        self._squat_h = None                     # pelvis height while squatting (floor objects), None = standing
        self._lowered = False
        self.posture = None                      # (planner mode, height) requested from the controller, None = standing
        self.phase, self.status, self.reason = "idle", RUNNING, ""
        self.log: list = []
        self._ranges_body = [limits.joint_range(n) for n in UPPER_BODY_JOINTS]
        self._final = None
        self._align_tol = cfg.close_align_tol_m       # the top grasp narrows it to its pocket's tolerance
        self._pocket_info: dict = {}

    # ---------------------------------------------------------------- frames
    def _pelvis_z(self, obs) -> float:
        if obs.pelvis_z is not None:
            return obs.pelvis_z
        return self._squat_h if (self._squat_h is not None and self.posture is not None and self._lowered) else self.cfg.pelvis_height_m

    def _xform(self, obs):
        return pelvis_transform(obs.pose, obs.roll, obs.pitch, self._pelvis_z(obs))

    def _kin_left(self, waist):
        w = np.clip(np.asarray(waist, float), self.kin_r.lower[:3], self.kin_r.upper[:3])
        return G1ArmKinematics("left", use_waist=False, waist=tuple(w), margin_rad=self._margin)

    @staticmethod
    def _frac_margin(kin, q) -> tuple:
        """(smallest fraction of the range left to a bound, joint name) of `q` against kin.lower/upper."""
        span = kin.upper - kin.lower
        m = np.minimum(q - kin.lower, kin.upper - q) / span
        i = int(np.argmin(m))
        return float(m[i]), kin.joint_names[i]

    def _target(self, contact_w, R_w, pocket, obs, bias) -> Pose:
        wrist = contact_w - R_w @ pocket
        tool = wrist + R_w @ GS.TOOL_IN_WRIST
        R, t = self._xform(obs)
        return Pose(tuple(R.T @ (tool - t) - bias), tuple(_matrix_to_quat(R.T @ R_w)))

    def _fk_contact(self, kin, q, pocket, obs, bias):
        R, t = self._xform(obs)
        fk = kin.fk(q)
        Rw = quat_to_matrix(fk.quat)
        return R @ (np.array(fk.position) + bias + Rw @ (np.asarray(pocket) - GS.TOOL_IN_WRIST)) + t

    def _q(self, joints, names):
        return np.array([float(joints[n]) for n in names])

    # ---------------------------------------------------------------- output
    def _enter(self, phase, now, **kw):
        self.phase, self._t_phase = phase, now
        self._goal_f, self._reach_n, self._last_reached = None, 0, False
        self._close_t = None
        self.log.append({"t": now, "phase": phase, **kw})

    def _out(self, arm, info=None):
        return ArmStep(ZERO, arm, self.phase, self.status, self.reason, info or {})

    def _targets(self, qr10, ql7, closure_r, closure_l):
        body = list(self._hold_body)
        body[0:3] = [float(v) for v in qr10[:3]]
        body[3:10] = [float(v) for v in ql7]
        body[10:17] = [float(v) for v in qr10[3:]]
        body = [min(max(v, lo), hi) for v, (lo, hi) in zip(body, self._ranges_body)]
        return ArmTargets(tuple(body), tuple(float(v) for v in self.hands["left"].closure_to_joints(closure_l)),
                          tuple(float(v) for v in self._right_hand_q(closure_r)))

    @property
    def _top(self) -> bool:
        return self.cfg.grasp_style == "top" and not self.two_hand

    def _right_hand_q(self, c):
        """Right-hand joint targets for closure c in [0, 1]: the Dex3 preset (side style) or c x top_grip_q (top style), in the S1 range."""
        h = self.hands["right"]
        if not self._top:
            return h.closure_to_joints(c)
        c = 0.0 if c != c else min(max(float(c), 0.0), 1.0)
        return np.clip(c * np.asarray(self.cfg.top_grip_q, float), h._lower, h._upper)

    def _one_hand_held(self, obs) -> tuple:
        """(held, text). Side style: measured closure below empty_closure. Top style: an index/middle joint stopped at least top_held_short
        short of its fixed target (the object blocks it); on air every finger reaches the target."""
        q = np.array([float(obs.joints[n]) for n in RIGHT_HAND_JOINTS])
        if not self._top:
            cl = self.hands["right"].joints_to_closure(q)
            return self.cfg.grasp_min_closure <= cl < self.cfg.empty_closure, f"closure {cl:.2f}"
        short = float(np.max(np.asarray(self.cfg.top_grip_q, float)[3:] - q[3:]))
        return short >= self.cfg.top_held_short_rad, f"fingers {short:.2f} rad short of the grip target"

    def _fail(self, now, reason, arm, info=None):
        self.status, self.reason = FAILED, reason
        self._final = arm
        self.log.append({"t": now, "failed": reason, "phase": self.phase})
        if info:
            self._final_info = dict(info)
        return self._out(arm, info)

    # ---------------------------------------------------------------- hand effort / slip helpers
    def _right_closure(self, q) -> float:
        """Closure of the right hand: the Dex3 preset (side) or the fraction of top_grip_q reached by the index / middle joints (top)."""
        if not self._top:
            return self.hands["right"].joints_to_closure(q)
        g = np.asarray(self.cfg.top_grip_q, float)[3:]
        v = np.asarray(q, float)[3:] / np.where(np.abs(g) > 1e-9, g, 1.0)
        return float(np.clip(np.mean(v), 0.0, 1.0))

    def _capped(self, arm, obs, overdrive):
        """`arm` with each hand's command capped at measured closure + overdrive (pick_safety.cap_hand_closure); None stays None. Joints other
        than the hands are untouched, a hand that is commanded open stays open."""
        if arm is None or obs is None or obs.joints is None:
            return arm
        out = {}
        for side, names in (("left", LEFT_HAND_JOINTS), ("right", RIGHT_HAND_JOINTS)):
            cmd_q = arm.left if side == "left" else arm.right
            try:
                meas_q = [float(obs.joints[n]) for n in names]
            except (KeyError, TypeError, ValueError):
                out[side] = tuple(cmd_q)
                continue
            if side == "left":
                c_cmd, c_meas, back = self.hands["left"].joints_to_closure(cmd_q), self.hands["left"].joints_to_closure(meas_q), self.hands["left"].closure_to_joints
            else:
                c_cmd, c_meas, back = self._right_closure(cmd_q), self._right_closure(meas_q), self._right_hand_q
            c_new = PS.cap_hand_closure(c_cmd, c_meas, overdrive)
            out[side] = tuple(float(v) for v in back(c_new)) if c_new < c_cmd - 1e-9 else tuple(cmd_q)
        return ArmTargets(arm.body, out["left"], out["right"])

    def _stand_hold_info(self, event, **kw):
        """info of every step that ends or interrupts holding: the base stays 0 (stand), the executor / caller stops any walk request and
        holds the arms."""
        return {"stand_hold": True, "request_walk_stop": True, "event": event, **kw}

    def _grip_metric(self, obs):
        """The scalar the slip monitor watches (grows when the object slips out) and its (warn, drop) thresholds."""
        c = self.cfg
        if self.two_hand:
            qr = self._q(obs.joints, WAIST_JOINTS + RIGHT_ARM_JOINTS)
            pr = self._fk_contact(self.kin_r, qr, self.pocket, obs, self.bias)
            pl = self._fk_contact(self._kin_left(qr[:3]), self._q(obs.joints, LEFT_ARM_JOINTS), self.pocket_l, obs, self.bias * np.array([1, -1, 1]))
            return float((pl - pr) @ self.lat), c.slip_sep_warn_m, c.slip_sep_drop_m, c.slip_rate_drop / 10.0
        q = [float(obs.joints[n]) for n in RIGHT_HAND_JOINTS]
        return self._right_closure(q), c.slip_closure_warn, c.slip_closure_drop, c.slip_rate_drop

    def _slip_check(self, now, obs):
        """Held phases only. Returns (abort reason or "", info for the step). warn: info asks for a walk stop and the skill keeps holding."""
        val, warn, drop, rate = self._grip_metric(obs)
        mon = getattr(self, "_slip", None)
        if mon is None or (mon.warn, mon.drop, mon.rate_drop) != (warn, drop, rate):
            mon = self._slip = PS.SlipMonitor(warn, drop, rate, self.cfg.slip_rate_s, self.cfg.slip_baseline_s)
        lvl = mon.update(now, val)
        self.slip_level, self.slip_drift = lvl, mon.drift
        if lvl == PS.S_DROP:
            return f"slip: the grip metric drifted {mon.drift:+.3f} from its baseline (object sliding out)", {}
        if lvl == PS.S_WARN:
            if not getattr(self, "_slip_warned", False):
                self._slip_warned = True
                self.log.append({"t": now, "slip_warn": round(mon.drift, 3), "phase": self.phase})
            return "", self._stand_hold_info("slip_warn", drift=round(mon.drift, 3))
        return "", {}

    # ---------------------------------------------------------------- start / plan
    def start(self, now, obs: DoorObservation):
        self._t0 = self._t_phase = now
        self._last = now
        self._ik_bad = None
        self._nopose = None
        self._retries_left = self.cfg.close_retries
        if obs.pose is None or obs.joints is None or any(n not in obs.joints for n in UPPER_BODY_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS):
            return self._fail(now, "no pose or incomplete joint feedback", None)
        if self.obj.kind == "cylinder" and self.obj.radius_m > self.cfg.max_radius_m:
            return self._fail(now, f"cylinder radius {self.obj.radius_m:.3f} m > {self.cfg.max_radius_m} m for one hand", None)
        if self.two_hand and not self.cfg.box_width_range_m[0] <= self.obj.size_m[1] <= self.cfg.box_width_range_m[1]:
            return self._fail(now, f"box width {self.obj.size_m[1]:.2f} m outside the two-hand span {self.cfg.box_width_range_m}", None)
        self._hold_body = [float(obs.joints[n]) for n in UPPER_BODY_JOINTS]
        self._q_home_l = self._q(obs.joints, LEFT_ARM_JOINTS)
        self._enter("plan", now)
        self._place_goal = None
        self._plan_result = None
        if self.cfg.plan_in_thread:
            import threading

            def work():
                try:
                    self._plan_result = self._plan(obs) or "ok"
                except Exception as exc:  # noqa: BLE001
                    self._plan_result = f"plan error: {type(exc).__name__}: {exc}"
            self._plan_thread = threading.Thread(target=work, name="pick-plan", daemon=True)
            self._plan_thread.start()
            return self._out(None, {"planning": True})
        why = self._plan(obs)
        if why:
            return self._fail(now, why, None)
        return self._after_plan(now, obs)

    def _after_plan(self, now, obs):
        if self._squat_h is not None:                  # floor object: lower the body first (SONIC squat mode + height command)
            self.posture = (self.cfg.squat_mode, self._squat_h)
            self._enter("lower", now, **self.plan_info)
            return self._out(None, {"posture": self.posture})
        return self._begin_pregrasp(now, obs)

    def _begin_pregrasp(self, now, obs):
        self._set = {k: v for k, v in self._fk_now(obs).items()}
        self._corr = {k: np.zeros(3) for k in self._set}
        self._enter("ready" if self._top else "pregrasp", now, **self.plan_info)
        return self._out(None)

    def _p_lower(self, now, obs):
        settled = now - self._t_phase >= self.cfg.posture_settle_s
        if obs.pelvis_z is not None:
            settled = settled and abs(obs.pelvis_z - (self._floor_z + self._squat_h)) < 0.08   # the localizer confirms the squat
        if settled:
            self._lowered = True
            return self._begin_pregrasp(now, obs)
        return self._out(None, {"posture": self.posture})

    def _p_rise(self, now, obs):
        arm = self._last_targets
        if now - self._t_phase >= self.cfg.posture_settle_s:
            self._lowered = False
            self._enter("carry" if self.cfg.carry else "place", now)
        return self._out(arm, {"posture": None})

    def _p_plan(self, now, obs):
        r = self._plan_result
        if r is None:
            return self._out(None, {"planning": True})
        if r != "ok":
            return self._fail(now, r, None)
        return self._after_plan(now, obs)

    @property
    def holding(self) -> bool:
        return self.status == RUNNING and self.phase in HELD

    def place_at(self, now, centre_map) -> str:
        """While carrying: put the object down with its centre at `centre_map` (map frame). Returns "" or why not."""
        if self.status != RUNNING or self.phase != "carry":
            return f"not carrying (phase {self.phase})"
        chk = PS.check_place_target(float(centre_map[2]), 0.0, self.cfg.pelvis_height_m, min_reach_z_m=self.cfg.min_reach_z_m,
                                    max_above_pelvis_m=self.cfg.place_max_above_pelvis_m)
        if not chk.ok:
            return chk.why
        self._place_goal = np.asarray(centre_map, float)
        return ""

    def _grasp_frames(self, c, face):
        """One-hand grasp frames: (label, approach, bar axis, pocket). Cylinder / tall small box: palm-first from the side, bar axis vertical,
        approaches around the line of sight. Flat small box: from above, the bar axis along the box's long side."""
        o, cfg = self.obj, self.cfg
        out = []
        if o.kind == "cylinder":
            pocket = GS.pocket_for_radius(o.radius_m, "right", cfg.cyl_pocket_dx_per_r, cfg.cyl_pocket_ky)
            for ad in cfg.approach_deg:
                out.append((f"side{ad}", _rz(math.radians(ad)) @ face, np.array([0.0, 0.0, 1.0]), pocket))
            return out
        l, w, h = (float(v) for v in o.size_m)
        long_dir = np.array([math.cos(o.yaw_rad), math.sin(o.yaw_rad), 0.0]) if l >= w else np.array([-math.sin(o.yaw_rad), math.cos(o.yaw_rad), 0.0])
        pocket = GS.pocket_for_radius(min(l, w) / 2.0, "right", cfg.cyl_pocket_dx_per_r, cfg.cyl_pocket_ky)
        if h <= cfg.top_grasp_max_height_m:
            out.append(("top", np.array([0.0, 0.0, -1.0]), long_dir, pocket))
        else:
            for ad in cfg.approach_deg:
                out.append((f"side{ad}", _rz(math.radians(ad)) @ face, np.array([0.0, 0.0, 1.0]), pocket))
        return out

    def _q_margin(self, *qs) -> float:
        span = self.kin_r.upper - self.kin_r.lower
        return float(min(np.min(np.minimum(q - self.kin_r.lower, self.kin_r.upper - q) / span) for q in qs))

    def _plan(self, obs) -> str:
        o, cfg = self.obj, self.cfg
        c = np.asarray(o.center, float)
        z_floor = 0.0 if obs.pelvis_z is None else obs.pelvis_z - cfg.pelvis_height_m
        self._floor_z = z_floor
        if c[2] - z_floor - cfg.pelvis_height_m < cfg.min_reach_z_m:
            if not cfg.allow_squat:
                return (f"the object centre is {c[2] - z_floor:.2f} m above the floor: below standing reach and the squat posture is not "
                        "enabled (PickConfig.allow_squat)")
            # the side grasp only reaches objects within a few cm of pelvis height (reach_sweep): lower the pelvis to the object's height,
            # within the posture range the controller accepts; the floor (below squat_min_pelvis_m) stays out of reach
            want = float(c[2] - z_floor)
            if want - cfg.squat_object_above_pelvis_m < cfg.squat_min_pelvis_m:
                return (f"the object centre is {want:.2f} m above the floor: below the lowest squat this skill commands "
                        f"({cfg.squat_min_pelvis_m:.2f} m pelvis): a floor pick is not possible with this controller and grasp")
            self._squat_h = min(cfg.pelvis_height_m, want - cfg.squat_object_above_pelvis_m)
        pz = (self._squat_h if self._squat_h is not None else cfg.pelvis_height_m) + z_floor
        p = np.array([obs.pose[0], obs.pose[1], pz])
        c0 = c.copy()
        self._grasp_dz = 0.0
        to_obj = c[:2] - p[:2]
        face = np.array([to_obj[0], to_obj[1], 0.0]) / max(np.linalg.norm(to_obj), 1e-9)
        q_seed = np.array([0.0, 0.0, 0.0, *GS.SONIC_ARM_DEFAULT])
        if self._top:
            return self._plan_top(obs, p, c0, q_seed)
        if not self.two_hand:
            best = None
            frames = [(f"{lb}@{dz:+.2f}", ap, axis, pocket, dz) for lb, ap, axis, pocket in self._grasp_frames(c0, face)
                      for dz in (cfg.grasp_z_offsets_m if lb != "top" else (0.0,))
                      if abs(dz) <= (o.height_m if o.kind == "cylinder" else o.size_m[2]) / 2 - cfg.grasp_z_inset_m or dz == 0.0]
            for label, ap, axis, pocket, dz in frames:
                c = c0 + np.array([0.0, 0.0, dz])
                for sg in (1, -1):
                    R_w = GS.wrist_rotation(ap, axis, sg)
                    if R_w is None:
                        continue
                    r, _ = GS._solve(self.kin_r, p, obs.pose[2], R_w, c, 0.0, ap, q_seed, self.bias, pocket=pocket, max_iters=150)
                    if r.pos_err_m > 0.005 or r.ori_err_rad > 0.05:
                        continue
                    rp, _ = GS._solve(self.kin_r, p, obs.pose[2], R_w, c, cfg.pre_distance_m, ap, r.q, self.bias, pocket=pocket, max_iters=150)
                    lifted = c + np.array([0, 0, cfg.lift_m])
                    rl, _ = GS._solve(self.kin_r, p, obs.pose[2], R_w, lifted, 0.0, ap, r.q, self.bias, pocket=pocket, max_iters=150)
                    if rp.pos_err_m > 0.01 or rl.pos_err_m > 0.01:
                        continue
                    margin = self._q_margin(r.q, rp.q, rl.q)        # every pose the arm will be sent to, not just the grasp
                    if margin < cfg.min_plan_margin:
                        continue
                    h = cfg.headroom_m                             # reach headroom: the object a few cm off must still be graspable
                    if h > 0 and any(GS._solve(self.kin_r, p, obs.pose[2], R_w, c + d, 0.0, ap, r.q, self.bias, pocket=pocket,
                                               max_iters=80)[0].pos_err_m > 0.01
                                     for d in (np.array(v) * h for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)))):
                        continue
                    if best is None or margin > best[0]:
                        best = (margin, label, sg, ap, R_w, rp.q.copy(), pocket, dz)
            if best is None:
                return ("object out of reach from here (no one-hand grasp solves with joint margin and reach headroom)"
                        + (" even squatting" if self._squat_h is not None else ""))
            self.margin, ad, sg, self.approach, self.R_w = best[:5]
            self._seed = {"right": best[5]}
            self.pocket = best[6]
            self._grasp_dz = best[7]
            self.plan_info = {"grasp": ad, "axis_sign": sg, "margin": round(self.margin, 3), "squat": self._squat_h}
            return ""
        # box: right palm on the robot's right face, left palm on the left face, fingers forward along the box's yaw
        f = np.array([math.cos(o.yaw_rad), math.sin(o.yaw_rad), 0.0])
        if float(f[:2] @ face[:2]) < 0:
            f = -f
        lat = np.array([-f[1], f[0], 0.0])                                    # to the robot's left
        R0 = np.stack([f, lat, np.array([0.0, 0.0, 1.0])], 1)                 # palm normal: right +y = lat (inward), left -y = -lat (inward)
        self.f, self.lat = f, lat
        self.pocket = GS.pocket_for_radius(0.0, "right")
        self.pocket_l = GS.pocket_for_radius(0.0, "left")
        half = o.size_m[1] / 2.0
        self._box_pts = lambda c_, inset: (c_ - lat * (half - inset), c_ + lat * (half - inset))
        # Isaac R21 box (valid runs): right wrist yaw at its limit 2/6 with the fingers level. Candidates tilt the fingers about the palm
        # normal (up / down along the box face); the one with the largest smallest-joint margin over grasp, pre-grasp and lift wins.
        best, why0 = None, ""
        for tilt in cfg.box_palm_tilts_deg:
            R_w = _rot(lat, math.radians(tilt)) @ R0
            res = self._plan_box(obs, p, c, R_w, q_seed)
            if isinstance(res, str):
                why0 = why0 or res
                continue
            if best is None or res["worst"][0] > best["worst"][0] + 1e-9:
                best = {**res, "tilt": tilt, "R_w": R_w}
        if best is None:
            return why0
        worst = best["worst"]
        if cfg.box_min_margin > 0.0 and worst[0] < cfg.box_min_margin:
            return (f"box: {worst[1]} would be at {100 * worst[0]:.0f}% of its range (< {100 * cfg.box_min_margin:.0f}%): "
                    + ("step closer" if "elbow" in worst[1] else "move the robot (stance/height)"))
        self.R_w, self.waist, self.kin_r7, self.margin = best["R_w"], best["waist"], best["kin_r7"], worst[0]
        self._seed = {"right": best["qr"], "left": best["ql"]}
        self.plan_info = {"box_width": o.size_m[1], "waist": [round(float(v), 3) for v in self.waist], "margin": round(worst[0], 3),
                          "tightest": worst[1], "palm_tilt_deg": best["tilt"]}
        return ""

    def _plan_box(self, obs, p, c, R_w, q_seed):
        """One two-hand candidate (palm frame R_w): the waist-bounded right solve, the left solve, and the smallest joint margin of both arms over
        grasp, pre-grasp and lift (fraction of the range, joint name). Returns a dict, or why it is not reachable."""
        cfg, lat = self.cfg, self.lat
        r_c, l_c = self._box_pts(c, cfg.squeeze_m)
        kin_b = G1ArmKinematics("right", use_waist=True, margin_rad=self._margin)     # the waist bounded small (X1: torso lean -> tilt)
        wmax = np.asarray(cfg.box_waist_max_rad, float)
        kin_b.lower = self.kin_r.lower.copy()
        kin_b.upper = self.kin_r.upper.copy()
        kin_b.lower[:3] = np.maximum(kin_b.lower[:3], -wmax)
        kin_b.upper[:3] = np.minimum(kin_b.upper[:3], wmax)
        r, _ = GS._solve(kin_b, p, obs.pose[2], R_w, r_c, 0.0, lat, q_seed, self.bias, pocket=self.pocket, max_iters=150)
        if r.pos_err_m > 0.01 or r.ori_err_rad > 0.1:
            return (f"box: right palm out of reach with the waist within {np.round(wmax, 2).tolist()} rad (IK {100 * r.pos_err_m:.1f} cm): "
                    "step closer")
        kin_l = self._kin_left(r.q[:3])
        tgt = self._target(l_c, R_w, self.pocket_l, obs, self.bias * np.array([1, -1, 1]))
        rl = kin_l.ik(tgt, np.array(LEFT_DEFAULT), ori_weight=1.0, max_iters=150)
        if rl.pos_err_m > 0.01 or rl.ori_err_rad > 0.1:
            return f"box: left palm out of reach (IK {100 * rl.pos_err_m:.1f} cm)"
        waist = np.clip(r.q[:3].copy(), self.kin_r.lower[:3], self.kin_r.upper[:3])
        kin_r7 = G1ArmKinematics("right", use_waist=False, waist=tuple(waist), margin_rad=self._margin)
        worst = (1.0, "")
        for inset, dz in ((cfg.squeeze_m, 0.0), (cfg.squeeze_m - cfg.pre_distance_m, 0.0), (cfg.squeeze_m, cfg.lift_m)):
            rc, lc = self._box_pts(c + np.array([0.0, 0.0, dz]), inset)
            a = kin_r7.ik(self._target(rc, R_w, self.pocket, obs, self.bias), r.q[3:], ori_weight=1.0, max_iters=150)
            b = kin_l.ik(self._target(lc, R_w, self.pocket_l, obs, self.bias * np.array([1, -1, 1])), rl.q, ori_weight=1.0, max_iters=150)
            if a.pos_err_m > 0.01 or b.pos_err_m > 0.01:
                return f"box: {'right' if a.pos_err_m > 0.01 else 'left'} palm out of reach at a pre-grasp / lift pose: step closer"
            worst = min(worst, self._frac_margin(kin_r7, a.q), self._frac_margin(kin_l, b.q))
        return {"worst": worst, "waist": waist, "kin_r7": kin_r7, "qr": r.q[3:].copy(), "ql": rl.q.copy()}

    def _top_pocket(self, heading: float):
        """(pocket, "") for the top grasp: the fixed cfg.top_pocket, else the most error-tolerant pocket for this object's footprint from the
        measured hand (hand_hull.solve_pocket); (None, reason) when no pocket satisfies clearance, support, contact and opposition. The
        pocket's tolerance also bounds the close alignment check (a hand further off than the grasp tolerates must not close)."""
        cfg, o = self.cfg, self.obj
        if cfg.top_pocket is not None:
            self._pocket_info = {"pocket": "fixed"}
            return np.asarray(cfg.top_pocket, float), ""
        pk = pocket_for(cfg.hand_hull_path, footprint_of(o, heading))
        if pk is None:
            return None, "no grasp pocket for this object in the Dex3 hand (clearance / support / contact / opposition all fail)"
        # a tolerance set looser than the default (no fingers fitted) is taken as it is; else the pocket narrows it
        self._align_tol = cfg.close_align_tol_m if cfg.close_align_tol_m > 0.02 else min(cfg.close_align_tol_m, pk.tolerance_m)
        self._pocket_info = {"pocket": list(pk.centre), "pocket_tol_cm": round(100 * pk.tolerance_m, 1), "contact_closure": pk.contact_closure}
        return np.asarray(pk.centre, float), ""

    def _plan_top(self, obs, p, c0, q_seed) -> str:
        """grasp_style "top" (the old scripted pick-and-place): wrist frame = the robot's heading frame, object centre at top_pocket in it.
        Every pose the arm is sent to must solve with joint margin: ready (behind + above), above, grasp, lift."""
        o, cfg = self.obj, self.cfg
        pocket, why = self._top_pocket(float(obs.pose[2]))
        if pocket is None:
            return why
        up = np.array([0.0, 0.0, 1.0])
        ap = -up                                                              # the approach is the vertical descent: back-off = above
        # a cylinder looks the same from every wrist yaw: try the heading first, then turned about the vertical (the reach set with the
        # waist pitch held is a thin band; the turn widens it). A box's pocket depends on the yaw: heading only.
        psis = cfg.top_wrist_yaw_rad if o.kind == "cylinder" else (0.0,)
        for psi in psis:
            yaw = float(obs.pose[2]) + psi
            f = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            lat = np.array([-f[1], f[0], 0.0])
            R_w = np.stack([f, lat, up], 1)                                   # fingers forward (turned by psi), palm normal (+y) left, z up
            best = self._plan_top_at(obs, p, c0, q_seed, R_w, f, lat, up, ap, pocket)
            if best is not None:
                break
        if best is None:
            return "object out of reach for the top grasp from here (ready / above / grasp / lift do not all solve with joint margin)"
        self.margin, self._grasp_dz, q_above, self._top_ready, self._top_rise, ro = best
        self.approach, self.R_w, self.pocket = ap, R_w, pocket
        self._seed = {"right": q_above}
        self.plan_info = {**self._pocket_info, "grasp": "top", "wrist_yaw_deg": round(math.degrees(psi), 1), "margin": round(self.margin, 3),
                          "grasp_dz": round(self._grasp_dz, 3), "squat": self._squat_h, "ready_back_up": None if ro is None else [round(ro[0], 3), round(ro[1], 3)]}
        return ""

    def _plan_top_at(self, obs, p, c0, q_seed, R_w, f, lat, up, ap, pocket):
        """One wrist orientation R_w (fingers along f): the best (margin, dz, q_above, ready, rise, ready_back_up) over the grasp heights, or None."""
        o, cfg = self.obj, self.cfg
        h = o.height_m if o.kind == "cylinder" else float(o.size_m[2])
        # the hand first RISES where it is (fingers turned forward) to the ready height, then moves to the ready pose behind the object,
        # then above it: its fingers never pass the object's height in front of it (old demo: "so the fingertips don't sweep the object")
        best = None
        for dz in cfg.top_grasp_dz_m:
            if dz != 0.0 and abs(dz) > h / 2 - cfg.grasp_z_inset_m:
                continue
            c = c0 + np.array([0.0, 0.0, dz])
            # rise pose: the wrist at the grasp's lateral position, at most as far forward as keeps the fingertips (pocket + ~5 cm) behind
            # the object's back face, at the object's top + top_clear_m
            half_depth = o.radius_m if o.kind == "cylinder" else float(min(o.size_m[0], o.size_m[1])) / 2
            wg = c - R_w @ pocket                                              # wrist at the grasp
            x_max = float((c - p) @ f) - half_depth - (pocket[0] + 0.05)
            base = []
            for centre, b in ((c, 0.0), (c, cfg.top_above_m), (c + up * cfg.lift_m, 0.0)):
                r, _ = GS._solve(self.kin_r, p, obs.pose[2], R_w, centre, b, ap, base[-1].q if base else q_seed, self.bias,
                                 pocket=pocket, max_iters=150)
                base.append(r)
            if any(r.pos_err_m > 0.01 or r.ori_err_rad > 0.05 for r in base):
                continue
            rise = None                                                   # as far forward as allowed first (the rest pose may hang low)
            for back in (0.0, 0.04, 0.08):
                rise_w = p + f * (x_max - back) + lat * float((wg - p) @ lat)
                rise_w[2] = c0[2] + h / 2 + cfg.top_clear_m                    # above the object's top (from below or from above)
                cand = rise_w + R_w @ pocket
                r, _ = GS._solve(self.kin_r, p, obs.pose[2], R_w, cand, 0.0, ap, q_seed, self.bias, pocket=pocket, max_iters=150)
                if r.pos_err_m <= 0.01 and r.ori_err_rad <= 0.05:
                    rise = cand
                    base.append(r)
                    break
            if rise is None:
                continue
            ready, ro, sols = None, None, base
            for back, upm in ((cfg.top_ready_back_m, cfg.top_ready_up_m),) + tuple(cfg.top_ready_alt):   # optional, the old ready_pick
                cand = c - f * back + up * upm
                r, _ = GS._solve(self.kin_r, p, obs.pose[2], R_w, cand, 0.0, ap, base[-1].q, self.bias, pocket=pocket, max_iters=150)
                if r.pos_err_m <= 0.01 and r.ori_err_rad <= 0.05:
                    ready, ro, sols = cand, (back, upm), base + [r]
                    break
            margin = self._q_margin(*[r.q for r in sols])
            if margin < cfg.min_plan_margin:
                continue
            if best is None or margin > best[0]:
                best = (margin, dz, base[1].q.copy(), ready, rise, ro)
        return best

    def _p_ready(self, now, obs):
        """Top style: rise where the hand is (fingers turned forward), then to the ready pose behind and above the grasp (the old demo's
        ready_pick), then 'pregrasp' goes above the object."""
        if getattr(self, "_ready_sub", None) != (self._t_phase, "rise") and getattr(self, "_ready_sub", None) != (self._t_phase, "ready"):
            self._ready_sub = (self._t_phase, "rise")
        if self._ready_sub[1] == "rise" and self.cfg.table_z_m is not None and not self.two_hand and not getattr(self, "_cleared", False):
            if getattr(self, "_clear_goal", None) is None:
                self._start_goal, self._clear_goal = self._beside_table(obs)
            st = self._move(now, obs, self._clear_goal, 0.0, self.cfg.setpoint_speed_mps, 0.0, None)
            if self.status == RUNNING and self._reached_last(obs, self._clear_goal):
                self._cleared, self._goal_f, self._reach_n = True, None, 0
            return st
        if self._ready_sub[1] == "rise":
            st = self._move(now, obs, self._top_rise, 0.0, self.cfg.setpoint_speed_mps, 0.0, None)
            if self.status == RUNNING and self._reached_last(obs, self._top_rise):
                if self._top_ready is None:
                    self._enter("pregrasp", now)
                else:
                    self._ready_sub = (self._t_phase, "ready")
                    self._goal_f, self._reach_n = None, 0
            return st
        return self._move(now, obs, self._top_ready, 0.0, self.cfg.setpoint_speed_mps, 0.0, "pregrasp")

    def _fk_now(self, obs):
        qr = self._q(obs.joints, WAIST_JOINTS + RIGHT_ARM_JOINTS)
        out = {"right": np.array(self.kin_r.fk(qr).position)}
        if self.two_hand:
            out["left"] = np.array(self._kin_left(qr[:3]).fk(self._q(obs.joints, LEFT_ARM_JOINTS)).position)
        return out

    # ---------------------------------------------------------------- tick
    def step(self, now, obs: DoorObservation, paused: bool = False):
        """`paused` (HOLD released): checks only (STOP, pose, tilt, joint limits, the grip while holding); nothing moves."""
        if self.status != RUNNING:
            return self._out(self._final)
        self._dt = min(0.5, max(1e-3, now - self._last))        # robot: ~0.4 s between steps; 0.2 halved the arm speed
        self._last_obs = obs
        self._last = now
        holding = self.phase in HELD
        hold_arm = self._last_targets if hasattr(self, "_last_targets") else None
        cap = self.cfg.hold_overdrive
        if holding and hold_arm is not None:
            hold_arm = self._capped(hold_arm, obs, cap)                          # STOP / HOLD / failure: never squeeze harder than now
        if obs.stop:
            return self._fail(now, "STOP", hold_arm, self._stand_hold_info("stop") if holding else None)   # arms and hands stay as they are
        if obs.pose is None:
            self._nopose = self._nopose if self._nopose is not None else now
            if now - self._nopose > self.cfg.no_pose_s:
                return self._abort(now, "pose estimate lost")
            return self._out(hold_arm)
        self._nopose = None
        why = self._checks(now, obs)
        slip_info = {}
        if not why and holding:
            why, slip_info = self._slip_check(now, obs)
            if why and self.phase == "place" and getattr(self, "_place_sub", "over") == "down":
                # descending onto the support (at most lift_m above it): a jump of the grip metric is the object meeting the surface, or
                # sliding onto it. Release there; never abort holding with the hand closed over a placed object (Isaac j1_cup_s10)
                if not getattr(self, "_slip_touchdown", False):
                    self.log.append({"t": now, "slip_as_touchdown": round(float(self.slip_drift), 3)})
                self._slip_touchdown, self._touched, why = True, True, ""
        if not why and now - self._t_phase > self.cfg.timeouts.get(self.phase, 1e9):
            why = f"timeout in {self.phase}"
            off = getattr(self, "_to_goal", None)
            if off:                                                     # how far the hand stayed from the pose it waited for
                why += f" (hand {100 * max(off.values()):.0f} cm from the target)"
        if not why and paused and self.phase in HELD:
            why = self._held_ok(obs)
        if why:
            if paused:
                return self._fail(now, why + " (while HOLD was released)", hold_arm, self._stand_hold_info("hold_released_fail") if holding else None)
            return self._abort(now, why)
        if paused:
            if self.phase == "plan":
                return self._out(None, {"paused": True})
            return self._out(hold_arm, {"paused": True, **slip_info})
        st = getattr(self, f"_p_{self.phase}")(now, obs)
        if slip_info and st.status == RUNNING:
            st = dataclasses.replace(st, info={**st.info, **slip_info})
        return st

    def _abort(self, now, why):
        if self.phase in HELD or (self.phase == "close" and not self.two_hand and getattr(self, "_close_t", None) is not None):
            arm = getattr(self, "_last_targets", None)
            arm = self._capped(arm, getattr(self, "_last_obs", None), self.cfg.hold_overdrive)
            return self._fail(now, why + " (holding: arms held, hand(s) kept closed)", arm, self._stand_hold_info("abort_holding", why=why))
        if getattr(self, "_aborting", False) or not hasattr(self, "_last_targets"):
            return self._fail(now, why, None if not hasattr(self, "_last_targets") else self._open(self._last_targets))
        self._aborting, self.reason = True, why
        self.log.append({"t": now, "abort": why, "phase": self.phase})
        self._home_from = self._chain_from_targets(self._last_targets)
        self._enter("home", now)
        return self._out(self._open(self._last_targets))

    def _open(self, arm):
        return ArmTargets(arm.body, tuple(float(v) for v in self.hands["left"].closure_to_joints(0.0)),
                          tuple(float(v) for v in self.hands["right"].closure_to_joints(0.0)))

    def _chain_from_targets(self, arm):
        b = np.array(arm.body)
        return np.concatenate([b[0:3], b[10:17]]), b[3:10]

    def _checks(self, now, obs) -> str:
        tilt = tilt_deg(obs.roll, obs.pitch)
        if tilt > self.cfg.tilt_hard_deg:
            return f"pelvis tilt {tilt:.1f} deg"
        if tilt > self.cfg.tilt_abort_deg:
            self._tilt_since = getattr(self, "_tilt_since", None) or now
            if now - self._tilt_since > self.cfg.tilt_abort_s:
                return f"pelvis tilt {tilt:.1f} deg for more than {self.cfg.tilt_abort_s:.1f} s"
        else:
            self._tilt_since = None
        names = WAIST_JOINTS + RIGHT_ARM_JOINTS + (LEFT_ARM_JOINTS if self.two_hand else ())
        for n in names:
            lo, hi = self.limits.joint_range(n)
            v = float(obs.joints[n])
            if v < lo + self.cfg.joint_margin_rad or v > hi - self.cfg.joint_margin_rad:
                return f"joint {n} at {v:.3f} rad is near its limit"
        return ""

    def _servo(self, now, obs, goals: dict, speed: float):
        """goals: side -> Pose target (kinematic frame). Moves the setpoints, solves, returns (targets for both chains, reached, error)."""
        qr = self._q(obs.joints, WAIST_JOINTS + RIGHT_ARM_JOINTS)
        ql = self._q(obs.joints, LEFT_ARM_JOINTS)
        meas = self._fk_now(obs)
        out_q, reached, worst, raw_track = {}, True, 0.0, 0.0
        self._to_goal = {}
        if getattr(self, "_goal_f", None) is None:
            self._goal_f = {}
        tau = self.cfg.goal_filter_s
        for side, goal in goals.items():
            g = np.array(goal.position)
            if side in self._goal_f and tau > 0:
                g = self._goal_f[side] + (self._dt / (tau + self._dt)) * (g - self._goal_f[side])
            self._goal_f[side] = g
            d = g - self._set[side]
            n = float(np.linalg.norm(d))
            if n > 1e-4:
                self._set[side] = self._set[side] + d / n * min(speed * self._dt, n)
            tgt = Pose(tuple(self._set[side] + self._corr[side]), goal.quat)
            if side == "right" and self.two_hand:                              # two hands share the waist: hold it at the planned value
                kin, q0 = self.kin_r7, qr[3:]
            elif side == "right":
                kin, q0 = self.kin_r, qr
            else:
                kin, q0 = self._kin_left(self.waist if self.two_hand else qr[:3]), ql
            r = kin.ik(tgt, q0, ori_weight=1.0, max_iters=60)
            if r.pos_err_m > 0.01:                                          # a warm start can get trapped: retry from the plan's solution
                r2 = kin.ik(tgt, self._seed[side], ori_weight=1.0, max_iters=120)
                r = r2 if r2.pos_err_m < r.pos_err_m else r
            out_q[side] = np.concatenate([self.waist, r.q]) if (side == "right" and self.two_hand) else r.q
            track = float(np.linalg.norm(self._set[side] - meas[side]))
            cfg = self.cfg
            if r.pos_err_m < 0.02 and not getattr(self, "_freeze_corr", False):   # anti-windup: only while reachable; frozen at touch-down (no pushing)
                self._corr[side] = np.clip(self._corr[side] + cfg.corr_gain * (self._set[side] - meas[side]) * self._dt,
                                           -cfg.corr_clip_m, cfg.corr_clip_m)
            saturated = bool(np.any(np.abs(self._corr[side]) >= 0.95 * cfg.corr_clip_m))
            worst = max(worst, r.pos_err_m, track if saturated else 0.0)   # the error AFTER the measured-hand correction (R15)
            raw_track = max(raw_track, track)
            reached = (reached and float(np.linalg.norm(g - self._set[side])) < self.cfg.goal_tol_m
                       and float(np.linalg.norm(g - meas[side])) < self.cfg.reach_tol_m)
            self._to_goal[side] = float(np.linalg.norm(g - meas[side]))
        self._reach_n = self._reach_n + 1 if reached else 0
        reached = self._reach_n >= self.cfg.reach_settle_ticks
        self._last_reached = reached
        err = ""
        if worst > self.cfg.ik_err_abort_m:
            self._ik_bad = self._ik_bad if self._ik_bad is not None else now
            if now - self._ik_bad > self.cfg.ik_err_abort_s:
                err = f"arm error {100 * worst:.1f} cm for more than {self.cfg.ik_err_abort_s} s"
        else:
            self._ik_bad = None
        if not err and raw_track > self.cfg.ik_err_abort_m:
            self._track_bad = getattr(self, "_track_bad", None) or now
            if now - self._track_bad > self.cfg.corr_converge_s:
                err = f"arm error {100 * raw_track:.1f} cm for more than {self.cfg.corr_converge_s:.1f} s despite the correction"
        else:
            self._track_bad = None
        qr10 = out_q.get("right", qr)
        ql7 = out_q.get("left", self._q_home_l)
        return qr10, ql7, reached, err, {"err_cm": round(100 * worst, 1), "track_cm": round(100 * raw_track, 1)}

    def _goals(self, obs, centre, back_off):
        if not self.two_hand:
            return {"right": self._target(centre - self.approach * back_off, self.R_w, self.pocket, obs, self.bias)}
        r_c, l_c = self._box_pts(centre, self.cfg.squeeze_m - back_off)
        return {"right": self._target(r_c, self.R_w, self.pocket, obs, self.bias),
                "left": self._target(l_c, self.R_w, self.pocket_l, obs, self.bias * np.array([1, -1, 1]))}

    def _move(self, now, obs, centre, back_off, speed, closure, nxt=None, extra_ok=True):
        qr, ql, reached, err, info = self._servo(now, obs, self._goals(obs, centre, back_off), speed)
        cl_r = closure if not self.two_hand else 0.0
        arm = self._targets(qr, ql, cl_r, 0.0)
        self._last_targets = arm
        if self.phase == "ready" and self.cfg.table_z_m is not None and not self.two_hand and not err:
            self.__dict__.setdefault("_trail", []).append((now,) + self._chain_from_targets(arm))
        if err:
            return self._abort(now, err)
        if reached and extra_ok and nxt:
            self._enter(nxt, now)
        return self._out(arm, info)

    @property
    def _c0(self):
        """The grasp point: the object centre, shifted along its vertical axis by the planned grasp height."""
        return np.asarray(self.obj.center, float) + np.array([0.0, 0.0, getattr(self, "_grasp_dz", 0.0)])

    def _beside_table(self, obs) -> tuple:
        """(where the grasp point is now, the same spot lifted above the table and pulled back behind its edge), both in the world."""
        q = self._q(obs.joints, WAIST_JOINTS + RIGHT_ARM_JOINTS)
        here = np.asarray(self._fk_contact(self.kin_r, q, self.pocket, obs, self.bias), float)
        up = here.copy()
        up[2] = max(here[2], self.cfg.table_z_m + self.cfg.table_clear_m)
        if self.cfg.table_edge_m is not None:
            x, y, yaw = (float(v) for v in obs.pose)
            ahead = math.cos(yaw) * (up[0] - x) + math.sin(yaw) * (up[1] - y)
            back = max(0.0, ahead - max(0.02, self.cfg.table_edge_m - 0.10))
            up[0] -= back * math.cos(yaw)
            up[1] -= back * math.sin(yaw)
        return here, up

    def _p_pregrasp(self, now, obs):
        back = self.cfg.top_above_m if self._top else self.cfg.pre_distance_m   # top: above the object; side: backed off along the approach
        return self._move(now, obs, self._c0, back, self.cfg.setpoint_speed_mps, 0.0, "approach")

    def _p_approach(self, now, obs):
        nxt = "grip" if self.two_hand else "close"
        return self._move(now, obs, self._c0, 0.0, self.cfg.approach_speed_mps, 0.0, nxt)

    def _p_close(self, now, obs):
        """(1) align: hand open, servo on, until the mean measured-to-goal error over close_avg_s is within close_align_tol (at most
        close_align_s); (2) close for close_s. Closed on nothing: open, back to the pre-grasp and approach again (close_retries), then abort."""
        cfg = self.cfg
        if getattr(self, "_close_phase_t", None) != self._t_phase:
            self._close_phase_t, self._close_hist, self._close_t = self._t_phase, [], None
        closing = self._close_t is not None
        st = self._move(now, obs, self._c0, 0.0, 0.0, 1.0 if closing else 0.0)
        if self.status != RUNNING:
            return st
        if not closing:
            self._close_hist.append((now, max(self._to_goal.values())))
            recent = [(t, e) for t, e in self._close_hist if t >= now - cfg.close_avg_s - 1e-9]
            self._close_hist = recent if len(recent) >= 2 else self._close_hist[-2:]      # a slow loop (robot: 2.5 Hz) still has two
            mean = float(np.mean([e for _, e in self._close_hist]))
            aligned = mean < self._align_tol and len(self._close_hist) >= 2
            if aligned:
                self._close_t = now
                self.log.append({"t": now, "close_fingers": True, "aligned": True, "err_cm": round(100 * mean, 1)})
            elif now - self._t_phase >= cfg.close_align_s:      # never close unaligned: back to the pre-grasp (shared retry budget), then abort
                if getattr(self, "_retries_left", cfg.close_retries) > 0:
                    self._retries_left = getattr(self, "_retries_left", cfg.close_retries) - 1
                    self.log.append({"t": now, "retry": f"not aligned: {100 * mean:.1f} cm"})
                    self._enter("pregrasp", now, retry=True)
                    return self._out(self._open(self._last_targets))
                return self._abort(now, f"hand not aligned with the grasp pose: {100 * mean:.1f} cm after {cfg.close_align_s:.1f} s (retried)")
            return st
        if now - self._close_t < cfg.close_s:
            return st
        cl = self._right_closure([obs.joints[n] for n in RIGHT_HAND_JOINTS])
        hist = getattr(self, "_cl_hist", [])
        hist = [(t, c) for t, c in hist if t >= now - 0.5] + [(now, cl)]
        self._cl_hist = hist
        rate = abs(hist[-1][1] - hist[0][1]) / (hist[-1][0] - hist[0][0]) if hist[-1][0] - hist[0][0] >= 0.2 else None
        verdict = PS.classify_grasp(cl, rate, empty_closure=cfg.empty_closure, min_closure=cfg.grasp_min_closure, stable_rate=cfg.grasp_stable_rate)
        if verdict == PS.G_MOVING and now - self._close_t < cfg.close_s + cfg.grasp_stable_wait_s:
            return st                                                        # the fingers still move: no verdict yet (bounded wait)
        held, txt = self._one_hand_held(obs)
        if verdict == PS.G_MOVING:
            held, txt = False, txt + ", still moving after the wait"
        if not held and verdict == PS.G_NOT_CLOSED:
            txt += " (the fingers hardly closed)"
        self._cl_hist = []
        if not held:
            if getattr(self, "_retries_left", cfg.close_retries) > 0:
                self._retries_left = getattr(self, "_retries_left", cfg.close_retries) - 1
                self.log.append({"t": now, "retry": f"closed on nothing ({txt})"})
                self._enter("pregrasp", now, retry=True)                     # the pre-grasp move opens the hand and backs off
                return self._out(self._open(self._last_targets))
            self.phase = "approach"                                          # nothing is held: the open-hand fallback applies
            return self._abort(now, f"closed on nothing ({txt})")
        self._enter("lift", now, closure=round(cl, 2))
        return st

    def _held_ok(self, obs) -> str:
        if not self.two_hand:
            ok, txt = self._one_hand_held(obs)
            return "" if ok else f"object lost: the fingers closed ({txt})"
        qr = self._q(obs.joints, WAIST_JOINTS + RIGHT_ARM_JOINTS)
        pr = self._fk_contact(self.kin_r, qr, self.pocket, obs, self.bias)
        pl = self._fk_contact(self._kin_left(qr[:3]), self._q(obs.joints, LEFT_ARM_JOINTS), self.pocket_l, obs, self.bias * np.array([1, -1, 1]))
        sep = float((pl - pr) @ self.lat)
        w = self.obj.size_m[1]
        # with the box between them the palms stop at its faces (sep ~ w); without it they reach their squeeze targets (w - 2 squeeze)
        if sep < w - self.cfg.squeeze_m:
            return f"box lost: palms {100 * sep:.1f} cm apart for a {100 * w:.0f} cm box"
        if sep > w + self.cfg.box_slip_m:
            return f"box lost: palms opened to {100 * sep:.1f} cm"
        return ""

    def _p_grip(self, now, obs):
        """Two hands, before the lift (R24): hold the squeeze, close both hands to box_probe_closure. With the box faces against the palms
        the fingers stall; on air they close. Held = both measured closures < box_probe_held AND the palms not closer than the box width
        minus the squeeze (_held_ok). Not held: abort into the open-hand fallback (nothing is lifted)."""
        cfg = self.cfg
        qr, ql, reached, err, info = self._servo(now, obs, self._goals(obs, self._c0, 0.0), 0.0)
        c = cfg.box_probe_closure if now - self._t_phase >= 0.2 else 0.0
        arm = self._targets(qr, ql, c, c)
        self._last_targets = arm
        if err:
            return self._abort(now, err)
        if now - self._t_phase < cfg.box_probe_s:
            return self._out(arm, info)
        cl = {s: self.hands[s].joints_to_closure([obs.joints[n] for n in (LEFT_HAND_JOINTS if s == "left" else RIGHT_HAND_JOINTS)])
              for s in ("left", "right")}
        why = self._held_ok(obs)
        if not why and max(cl.values()) >= cfg.box_probe_held:
            why = f"box not held: the fingers closed to {max(cl.values()):.2f} (left {cl['left']:.2f}, right {cl['right']:.2f})"
        if why:
            return self._abort(now, why + " before the lift")
        self._enter("lift", now, probe={k: round(v, 2) for k, v in cl.items()})
        return self._out(self._targets(qr, ql, 0.0, 0.0), info)

    def _p_lift(self, now, obs):
        g = self._held_ok(obs)
        if g:
            return self._abort(now, g)
        nxt = "rise" if self._squat_h is not None else ("carry" if self.cfg.carry else "place")
        st = self._move(now, obs, self._c0 + np.array([0, 0, self.cfg.lift_m]), 0.0, self.cfg.setpoint_speed_mps / 2, 1.0, nxt)
        if self.phase == "rise":
            self.posture = None                        # stand up with the object held (arms keep their joint targets)
        return st

    def _p_carry(self, now, obs):
        """Hold the object: the arms keep their last joint targets (they move with the body, in the pelvis frame), the grip is checked
        every tick; place_at() starts the put-down."""
        g = self._held_ok(obs)
        if g:
            return self._abort(now, g)
        if self._place_goal is not None:
            self._set = {k: v for k, v in self._fk_now(obs).items()}       # servo from where the hands are now
            self._corr = {k: np.zeros(3) for k in self._set}
            self._place_sub, self._slip_touchdown = "over", False
            self._enter("place", now, place=[round(float(v), 3) for v in self._place_goal])
        arm = self._last_targets
        if self.cfg.carry_overdrive < 1.0:
            arm = self._capped(arm, obs, self.cfg.carry_overdrive)           # lower squeeze for the carry (off by default)
        return self._out(arm, {"carrying": True})

    def _p_place(self, now, obs):
        g = self._held_ok(obs)
        if g:
            return self._abort(now, g)
        base_goal = self._place_goal if self._place_goal is not None else self._c0 + np.asarray(self.cfg.place_offset, float)
        goal = base_goal + np.array([0, 0, 0.005])
        sub = getattr(self, "_place_sub", "over")
        if sub == "over":
            st = self._move(now, obs, goal + np.array([0, 0, self.cfg.lift_m]), 0.0, self.cfg.setpoint_speed_mps / 2, 1.0, None)
            if self._reached_last(obs, goal + np.array([0, 0, self.cfg.lift_m])):
                self._place_sub = "down"
            return st
        cfg = self.cfg
        det = getattr(self, "_contact", None)
        if det is None or getattr(self, "_contact_t", None) != self._t_phase:
            det = self._contact = PS.ContactDetector(cfg.place_contact_lag_m, cfg.place_contact_s)
            self._contact_t = self._t_phase
            self._touched = getattr(self, "_slip_touchdown", False)
        lag = float(self._fk_now(obs)["right"][2] - self._set["right"][2]) if "right" in self._set else 0.0
        if lag >= cfg.place_contact_lag_m or self._touched:
            self._freeze_corr = True                                   # touching the surface: stop descending and stop winding up the correction
        st = self._move(now, obs, goal, 0.0, 0.0 if (self._touched or lag >= cfg.place_contact_lag_m) else cfg.setpoint_speed_mps / 4, 1.0, None)
        self._freeze_corr = False
        if det.update(now, lag):
            self._touched = True
        touched = self._touched                                            # sticky: the lag detector or a grip jump at touchdown
        at_height = self._reached_last(obs, goal)
        if (touched or at_height) and self.status == RUNNING:
            if tilt_deg(obs.roll, obs.pitch) > cfg.place_release_max_tilt_deg:
                return st                                              # unsteady: hold the pose, do not open the hand yet (the phase timeout bounds it)
            self.log.append({"t": now, "release_on": "contact" if touched else "height", "lag_cm": round(100 * lag, 1)})
            self._rel_c0 = self._right_closure([obs.joints[n] for n in RIGHT_HAND_JOINTS])
            self._enter("release", now)
            self._place_c = goal
        return st

    def _reached_last(self, obs, centre, back_off: float = 0.0):
        """The settled reach test of the servo call just made (same goals; noise-tolerant, see goal_tol_m / reach_settle_ticks)."""
        return bool(getattr(self, "_last_reached", False))

    def _p_release(self, now, obs):
        if self.two_hand:
            return self._move(now, obs, self._place_c, self.cfg.pre_distance_m, self.cfg.approach_speed_mps, 0.0, "retreat")
        cfg = self.cfg
        el = now - self._t_phase
        c0 = getattr(self, "_rel_c0", 1.0)
        c = max(0.0, c0 * (1.0 - el / cfg.release_s))                          # the right hand opens over release_s (no jerk on the object)
        la = self._last_targets
        arm = ArmTargets(la.body, tuple(float(v) for v in self.hands["left"].closure_to_joints(0.0)), tuple(float(v) for v in self._right_hand_q(c)))
        self._last_targets = arm
        if el >= cfg.release_s:
            cl = self._right_closure([obs.joints[n] for n in RIGHT_HAND_JOINTS])
            if cl <= cfg.release_open_closure:
                self._enter("retreat", now)
            elif el >= cfg.release_s + cfg.release_wait_s:
                return self._fail(now, f"the hand did not open after the release (closure {cl:.2f}): arm held, not retreating", arm,
                                  self._stand_hold_info("release_stuck"))
        return self._out(arm)

    def _p_retreat(self, now, obs):
        st = self._move(now, obs, self._place_c, self.cfg.pre_distance_m, 2 * self.cfg.approach_speed_mps, 0.0, None)
        if self.status == RUNNING and self.phase == "retreat" and self._reached_last(obs, self._place_c, self.cfg.pre_distance_m):
            self._home_from = self._chain_from_targets(self._last_targets)
            self._enter("home", now)
        return st

    def _p_home(self, now, obs):
        trail = getattr(self, "_trail", None)
        if trail:                                 # a table: to where the way up ended, then the same joint positions backwards
            if getattr(self, "_back", None) is None:
                self._back = (now, self._home_from)
            t0, (qa, la) = self._back
            s = (now - t0) / self.cfg.home_s
            end = trail[-1][0]
            if s < 1.0:
                qr, ql = (1 - s) * qa + s * trail[-1][1], (1 - s) * la + s * trail[-1][2]
            else:
                at = end - (now - t0 - self.cfg.home_s)
                k = max(0, int(np.searchsorted([e[0] for e in trail], at, side="right")) - 1)
                qr, ql = trail[k][1], trail[k][2]
                if at <= trail[0][0]:
                    self._home_from, self._t_phase, self._trail = (qr, ql), now, []
            arm = self._targets(qr, ql, 0.0, 0.0)
            self._last_targets = arm
            return self._out(arm)
        s = min(1.0, (now - self._t_phase) / self.cfg.home_s)
        qr0, ql0 = self._home_from
        qr = (1 - s) * qr0 + s * np.array((0.0, 0.0, 0.0) + tuple(GS.SONIC_ARM_DEFAULT))
        ql = (1 - s) * ql0 + s * (self._q_home_l if not self.two_hand else np.array(LEFT_DEFAULT))
        arm = self._targets(qr, ql, 0.0, 0.0)
        self._last_targets = arm
        if s >= 1.0:
            if getattr(self, "_aborting", False):
                return self._fail(now, self.reason, None)
            self.status = SUCCEEDED
            self._final = None
            self.log.append({"t": now, "succeeded": True})
            return self._out(None)
        return self._out(arm)


@dataclass(frozen=True)
class ArmStep:
    base: tuple
    arm: ArmTargets | None
    phase: str
    status: str
    reason: str = ""
    info: dict = field(default_factory=dict)


def reach_sweep(obj_kind: str = "cylinder", radius_m: float = 0.035, height_m: float = 0.10, z_m: float = 0.80, limits=None,
                xs=(0.22, 0.25, 0.275, 0.30, 0.33), ys=(-0.10, -0.15, -0.20, -0.25, -0.30), cfg: PickConfig | None = None):
    """Offline: for an object at body-frame (x, y, z) (robot at the origin, facing +x), the plan's joint margin (None = no plan).
    Returns ((x, y) best, {(x, y): margin}). The executor docks so the object lands at the best pose (ExecutorConfig.reach_x_m/_y_m)."""
    from types import SimpleNamespace as _NS

    from ..manipulation.kinematics import default_limits
    from ..g1_layout import LEFT_HAND_JOINTS as _LH, RIGHT_HAND_JOINTS as _RH, UPPER_BODY_JOINTS as _UB

    limits = limits or default_limits()
    joints = {n: 0.0 for n in _UB + _LH + _RH}
    for n, v in zip(RIGHT_ARM_JOINTS, GS.SONIC_ARM_DEFAULT):
        joints[n] = v
    for n, v in zip(LEFT_ARM_JOINTS, LEFT_DEFAULT):
        joints[n] = v
    table = {}
    for x in xs:
        for y in ys:
            spec = (ObjectSpec("cylinder", (x, y, z_m), radius_m=radius_m, height_m=height_m) if obj_kind == "cylinder"
                    else ObjectSpec("box", (x, y, z_m), size_m=(radius_m, height_m, 0.05)))
            sk = PickObjectSkill(spec, cfg or PickConfig(), limits)
            st = sk.start(0.0, DoorObservation(0.0, (0.0, 0.0, 0.0), joints))
            table[(x, y)] = round(sk.margin, 3) if st.status == RUNNING else None
    ok = {k: v for k, v in table.items() if v is not None}
    return (max(ok, key=ok.get) if ok else None), table
