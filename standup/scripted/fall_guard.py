"""Fall guard: a supervisor next to the standing controller (numpy only, runs on the robot PC as well; 50 Hz like Player).

While ARMED it outputs nothing (step() returns None): the standing controller (in sim the Player balancer at the end of a
get-up plan, on the robot SONIC) stays in control. It watches an unavoidable-fall detector; when that fires it takes over
the 29 joint targets / kp / kd and plays a REFLEX that shapes the fall so that the Dex3 hands (hand_*, wrist_pitch,
wrist_yaw bodies) touch neither the floor nor the body:
  backward: sit down (hips/knees flexed), waist forward, arms forward/up, land on buttocks then back  -> supine
  forward : knees flexed (COM down), elbows bent ~90 deg, forearms in front, hands up/away          -> prone
  sideways: arm on the falling side abducted + elbow bent (upper arm/shoulder takes the impact)     -> side, then roll to supine

step(t, q, dq, quat, gyro, tau=None, q_cmd=None) -> None | dict(q, kp, kd, state, ...)
  q, dq: 29 joint positions / velocities (hardware order, robot_params.JOINTS); quat (w,x,y,z) of the pelvis IMU; gyro body
  rates (rad/s); tau: optional measured joint torque (not used by the detector; reserved); q_cmd: the joint targets the
  standing controller sent last tick (only to start the reflex without a jump; falls back to the measured q).
state: 'armed' | 'falling' | 'landed' | 'done' ('disarmed' while a get-up plan runs). .direction (deg, heading frame, 0 =
  forward, 90 = left), .pose ('supine'|'prone'|'side_L'|'side_R'), .next_getup ('back'|'face_down'|None).

Detector (all from base orientation + gyro + joint kinematics, no height / contact sensor):
  - COM position estimate = balance.Balancer's: a fixed point in the pelvis frame (plan values) rotated by the IMU, relative
    to the centre of the soles from the leg FK; auto-zeroed on the first quiet ticks (the model offset of the real robot).
  - capture point xi = com + com_vel / omega (omega = sqrt(g / h)); signed distance of xi to the convex hull of the soles
    (heading frame): fire when it exceeds `xi_margin` (negative = fire before the edge) for `confirm` consecutive ticks;
  - tilt backup: tilt > tilt_hard, or tilt > tilt_soft with a tilt rate along the lean above rate_soft.
  - stance awareness: while a foot is lifted by the joints (sole height difference along the pelvis z > step_dz) or COMMANDED to lift (the
    same difference of the standing controller's last joint targets, q_cmd, risen by more than step_dz within the last step_cmd_s, so a
    steady offset or a slow drift of the targets is no step, and only while the body is calm, |gyro| < step_cmd_gyro: the commanded lift
    leads the measured one by ~0.1 s, and the weight shift before a swing already moves the capture point to the edge of the sole hull;
    a hit (gyro above the bound) is not a planned step: the capture-point test stays on), or the feet move
    apart faster than step_v (a step / scripted step / trip recovery), the capture-point test is off (a one-leg stance is not
    an unavoidable fall); only a tilt above tilt_step can fire then. (Without this the first version induced 13 extra falls in
    the step/trip experiments.)
  - optional alert stage (cfg alert_roll > 0, off by default): early partial takeover of the two shoulder rolls only.
Reflex poses/gains: TUNED_POSES / DEFAULT_CLASS_GAINS (CMA-ES in MuJoCo, 2026-12-13, self-collision on); 8 direction classes
blended with a von Mises kernel; the diagonals still use the hand-guessed poses.
Arming: arm() / disarm() (call disarm() while a get-up plan runs; the guard only looks again after arm()).
"""
import collections
import math

import numpy as np

from balance import quat_to_rot, sole_points, _axis_rot

G = 9.81
LO_HI = None   # set lazily from player_core.JOINT_RANGE (kept out of the import so this file stays importable alone)


def _joint_range():
    global LO_HI
    if LO_HI is None:
        from player_core import JOINT_RANGE
        LO_HI = (JOINT_RANGE[:, 0] + 0.02, JOINT_RANGE[:, 1] - 0.02)
    return LO_HI


# ----------------------------------------------------------------------------------------------------------- geometry
def sole_lift(pts_b) -> float:
    """Height difference of the two soles along the pelvis z axis (m); pts_b: the 8 sole points (left 4, right 4) in the pelvis frame."""
    return abs(float(pts_b[:4, 2].min() - pts_b[4:, 2].min()))


def hull(P):
    P = sorted(map(tuple, np.asarray(P, float)))
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def signed_dist(H, x):
    """signed distance of point x to the convex polygon H (counter-clockwise): > 0 outside, < 0 inside (-depth)."""
    n = len(H)
    inside = True
    dmin_out = 1e9
    dmax_in = -1e9
    for i in range(n):
        a, b = H[i], H[(i + 1) % n]
        e = b - a
        L = math.hypot(*e)
        nrm = np.array([e[1], -e[0]]) / L          # outward normal for a CCW polygon
        s = float(nrm @ (x - a))
        dmax_in = max(dmax_in, s)
        if s > 0:
            inside = False
        t = float(np.clip((x - a) @ e / (L * L), 0, 1))
        dmin_out = min(dmin_out, float(np.linalg.norm(x - (a + t * e))))
    return dmin_out if not inside else dmax_in


def heading_rot(R):
    yaw = math.atan2(R[1, 0], R[0, 0])
    return _axis_rot((0, 0, 1), -yaw) @ R


# ----------------------------------------------------------------------------------------------------------- poses
def _arm(sp, sr, sy, el, wr=0.0, wp=0.0, wy=0.0):
    """left-arm values (7); the right arm mirrors roll/yaw."""
    return np.array([sp, sr, sy, el, wr, wp, wy], float)


def mirror_arm(a):
    return a * np.array([1, -1, -1, 1, -1, 1, -1], float)


def mirror_leg(l):
    return l * np.array([1, -1, -1, 1, 1, -1], float)


def build_pose(leg_l, leg_r, waist, arm_l, arm_r):
    q = np.zeros(29)
    q[0:6], q[6:12] = leg_l, leg_r
    q[12:15] = waist
    q[15:22], q[22:29] = arm_l, arm_r
    return q


STAND = build_pose(np.array([-0.3, 0, 0, 0.62, -0.36, 0]), np.array([-0.3, 0, 0, 0.62, -0.36, 0]), np.zeros(3),
                   _arm(0.2, 0.2, 0, 0.6), mirror_arm(_arm(0.2, 0.2, 0, 0.6)))


def mirror_pose(q):
    """left <-> right image of a 29-vector (legs, arms swapped with the sign flips; waist yaw/roll negated)."""
    o = np.zeros(29)
    o[0:6], o[6:12] = mirror_leg(q[6:12]), mirror_leg(q[0:6])
    o[12:15] = q[12:15] * np.array([-1, -1, 1])
    o[15:22], o[22:29] = mirror_arm(q[22:29]), mirror_arm(q[15:22])
    return o


# start pose of the hands-free back get-up (row 0 of the earlier plan v9): lying on the back, arms straight, shoulder roll +-0.25 (hands clear)
REST_POSE = [0.0] * 16 + [0.25] + [0.0] * 6 + [-0.25] + [0.0] * 5


def expand8(p4):
    """4 poses (forward, left, backward, right) -> 8 (diagonals = mean of the neighbours)."""
    f, l, b, r = p4
    return [f, (f + l) / 2, l, (l + b) / 2, b, (b + r) / 2, r, (r + f) / 2]


def default_cfg():
    """All tunables in one flat dict (json-able). Poses are stored per class as joint vectors (lists)."""
    c = {
        # detector
        "omega": 3.8, "xi_margin": 0.0, "confirm": 2, "ev_alpha": 0.4,
        "tilt_hard": 28.0, "tilt_soft": 14.0, "rate_soft": 0.9,
        "rate_fast": 0.8,                   # impulse trigger: lean rate (rad/s) of a hard shove; a recoverable push stays below ~0.55
        "tilt_fast_min": 0.8,
        "alert_roll": 0.0, "alert_rate": 0.3, "alert_sd": -0.05, "alert_hold": 0.6,   # alert stage (off by default)
        "step_dz": 0.02, "step_v": 0.30, "step_hold": 0.25, "step_cmd_s": 1.0, "step_cmd_gyro": 1.0,   # stance awareness: sole height difference (m), foot speed (m/s), hold-off (s) after a step
        "tilt_step": 30.0,                  # while stepping only a large tilt counts as a fall
        "calib_ticks": 25, "quiet_tilt": 4.0, "quiet_gyro": 0.25,
        "e_nom": [0.017, 0.0],                # COM - sole-centre at the quiet stand (sim; the auto-zero maps the robot onto it)
        "com_b": [0.0338222, 0.0000714, -0.0714703],   # COM in the pelvis frame (standing pose, last row of the earlier plan v9)
        # reflex timing / gains
        "rate": 0.20,                       # max joint target change per tick (10 rad/s)
        "dir_refine_max": 40.0,            # the direction is refined only while the tilt is below this (heading frame degenerates when lying)
        "dir_kappa": 6.0,                   # width of the direction blend (von Mises)
        "kp_leg": 1.0, "kp_leg_land": 0.35, "kp_arm": 1.0, "kp_waist": 1.0, "kd_scale": 1.0,
        "land_tilt": 55.0,                  # tilt (deg) from which the legs/waist go soft for the landing
        "land_gyro": 0.6, "land_ticks": 12,  # landed: tilt > 60 and |gyro| < this for this many ticks
        "t_unsettled": 3.0, "t_settle": 2.5, "recover_tilt": 15.0,      # not lying after 3 s: settle softly up to 2.5 s; upright (< 15 deg) again for 0.5 s: hand back
        "t_done": 1.0,
        # optional per-class gains (8 rows as the poses; columns kp_leg, kp_leg_land, kp_arm, land_tilt):
        # blended with the same direction weights as the poses; None = the scalar values above for every class
        "class_gains": globals().get("DEFAULT_CLASS_GAINS"),
        # after landing: supine -> rest_pose (the start pose of the back get-up, arms clear of the body); side -> roll to supine
        # with roll_pose (29-vector for lying on the LEFT side; the mirror image for the right side), then rest_pose
        "rest_pose": REST_POSE, "roll_pose": None, "roll_stages": globals().get("DEFAULT_ROLL_STAGES"), "roll_t_max": 4.0, "roll_kp": [0.6, 1.0], "roll_rate": 0.1,
        "arm_roll_first": 0.0, "arm_wait_max": 0.2,              # arms leave the hip region first: shoulder roll goes out to this angle (rad) before pitch/yaw/elbow/wrist move
        # Dex3 fingers (14 joints in the MuJoCo model order = rt/dex3 motor order, left 7 then right 7; unverified on the robot): opt-in compact
        # fist while the reflex runs. hand_curl 0 = off (no 'hand_q' key in the output); 0..1 scales hand_fist; hand_rate = max change per tick (rad)
        "hand_curl": 0.0, "hand_fist": globals().get("DEFAULT_HAND_FIST"), "hand_rate": 0.3,
        "passive": False,                   # test mode: do not drive during the fall itself (the standing controller keeps running)
    }
    return c


# class poses: 8 directions, 0 forward, 45 front-left, 90 left, 135 back-left, 180 backward, 225, 270 right, 315 (heading frame angle, deg);
# the right-hand classes are the mirror images of the left ones (315 of 45, 270 of 90, 225 of 135)
def hand_poses():
    """the hand-guessed starting poses (CMA-ES initialisation), 8 directions"""
    fwd = build_pose(np.array([-1.0, 0, 0, 1.3, -0.4, 0]), np.array([-1.0, 0, 0, 1.3, -0.4, 0]), np.array([0, 0, 0.2]),
                     _arm(-1.2, 0.35, 0.0, 1.45), mirror_arm(_arm(-1.2, 0.35, 0.0, 1.45)))
    bwd = build_pose(np.array([-1.3, 0, 0, 1.7, -0.5, 0]), np.array([-1.3, 0, 0, 1.7, -0.5, 0]), np.array([0, 0, 0.25]),
                     _arm(-1.4, 0.3, 0.0, 0.5), mirror_arm(_arm(-1.4, 0.3, 0.0, 0.5)))
    left = build_pose(np.array([-0.9, 0, 0, 1.3, -0.4, 0]), np.array([-0.9, 0, 0, 1.3, -0.4, 0]), np.zeros(3),
                      _arm(0.0, 1.4, 0.0, 1.2), mirror_arm(_arm(-0.6, 0.3, 0.0, 1.0)))
    right = mirror_pose(left)
    return expand8([fwd, left, bwd, right])


def default_poses():
    """tuned poses (CMA-ES on pelvis pushes, self-collision on) for the classes forward, backward, left, right;
    the diagonals keep the hand-guessed poses (the CMA-ES diagonal poses made the forward class worse and are not used)"""
    return [np.array(p, float) for p in TUNED_POSES]


# tuned class poses (rows: 0 fwd, 45, 90 left, 135, 180 back, 225, 270 right, 315) and per-class gains [kp_leg, kp_leg_land, kp_arm, land_tilt]
TUNED_POSES = [
    [-1.484, 0.0, 0.0, 1.33, -0.849, 0.0, -1.484, 0.0, 0.0, 1.33, -0.849, 0.0, 0.0, 0.0, -0.195, -2.748, 0.947, 1.765, -0.989, -0.182, -0.999, 0.0, -2.748, -0.947, -1.765, -0.989, 0.182, -0.999, -0.0],
    [-0.349, 0.488, 0.0, 2.364, -0.792, 0.0, -0.349, -0.488, -0.0, 2.364, -0.792, -0.0, 0.0, -0.107, -0.196, -3.056, 1.202, -1.731, 1.03, -0.626, 0.292, 0.0, -0.021, -1.103, -1.491, 1.888, 0.738, -0.999, -0.0],
    [-0.484, 0.499, 0.0, 2.261, 0.135, 0.0, -0.484, -0.499, -0.0, 2.261, 0.135, -0.0, 0.0, 0.122, 0.118, -1.383, 0.984, -0.906, -0.751, -0.473, 0.46, 0.0, -0.366, -0.799, -0.891, 0.909, 0.999, 0.378, -0.0],
    [-0.412, 0.244, 0.0, 2.316, -0.016, 0.0, -0.412, -0.244, -0.0, 2.316, -0.016, -0.0, 0.0, 0.184, -0.027, 0.427, 1.046, -0.058, 0.516, 0.002, -0.146, 0.0, -0.124, -0.527, -1.157, -0.377, 0.398, 0.353, -0.0],
    [-0.679, 0.0, 0.0, 2.385, -0.866, 0.0, -0.679, 0.0, 0.0, 2.385, -0.866, 0.0, 0.0, 0.0, -0.149, -0.431, 0.094, 0.971, 0.107, 0.443, -1.0, 0.0, -0.431, -0.094, -0.971, 0.107, -0.443, -1.0, -0.0],
    [-0.412, 0.244, 0.0, 2.316, -0.016, 0.0, -0.412, -0.244, -0.0, 2.316, -0.016, -0.0, -0.0, -0.184, -0.027, -0.124, 0.527, 1.157, -0.377, -0.398, 0.353, 0.0, 0.427, -1.046, 0.058, 0.516, -0.002, -0.146, -0.0],
    [-0.484, 0.499, 0.0, 2.261, 0.135, 0.0, -0.484, -0.499, -0.0, 2.261, 0.135, -0.0, -0.0, -0.122, 0.118, -0.366, 0.799, 0.891, 0.909, -0.999, 0.378, 0.0, -1.383, -0.984, 0.906, -0.751, 0.473, 0.46, -0.0],
    [-0.349, 0.488, 0.0, 2.364, -0.792, 0.0, -0.349, -0.488, -0.0, 2.364, -0.792, -0.0, -0.0, 0.107, -0.196, -0.021, 1.103, 1.491, 1.888, -0.738, -0.999, 0.0, -3.056, -1.202, 1.731, 1.03, 0.626, 0.292, -0.0],
]
DEFAULT_CLASS_GAINS = [[0.999, 0.145, 1.075, 74.91], [0.99, 0.203, 1.117, 74.979], [0.945, 0.827, 1.177, 61.333], [0.836, 0.574, 1.148, 70.09], [0.738, 0.817, 1.152, 54.238], [0.836, 0.574, 1.148, 70.09], [0.945, 0.827, 1.177, 61.333], [0.99, 0.203, 1.117, 74.979]]


# roll from lying on the LEFT side to supine (waist yaw twist, then back): [duration s, 29-vector]; the mirror image is used for the right side.
# Kinematically verified in sim (19/19 passive side landings end supine); the hands are NOT clear of the floor during the roll
DEFAULT_ROLL_STAGES = [[1.2, [0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 1.5, 0.0, 0.0, -1.5, 0.3, 0.0, 1.4, 0.0, 0.0, 0.0, -1.5, -0.3, -0.0, 1.4, -0.0, 0.0, -0.0]], [1.5, [0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, -1.5, 0.3, 0.0, 1.4, 0.0, 0.0, 0.0, -1.5, -0.3, -0.0, 1.4, -0.0, 0.0, -0.0]]]


# compact fist, model order: left [thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1], right [thumb_0, thumb_1, thumb_2, index_0, index_1,
# middle_0, middle_1] (right = sign-flipped image). Measured with MuJoCo kinematics (round 3): palm-frame reach 0.265 -> 0.168 m
DEFAULT_HAND_FIST = [0.0, -0.7, 2.0, -1.5, -1.7, -1.5, -1.7] + [0.0, 0.7, -2.0, 1.5, 1.7, 1.5, 1.7]

CLASS_DIR = np.radians([0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0])


class FallGuard:
    def __init__(self, cfg=None, poses=None, com_b=None, e_nom=None):
        self.cfg = default_cfg()
        if cfg:
            self.cfg.update(cfg)
        c = self.cfg
        self.poses = [np.asarray(p, float) for p in (poses if poses is not None else default_poses())]
        self.com_b = np.asarray(com_b if com_b is not None else c["com_b"], float)
        self.e_nom = np.asarray(e_nom if e_nom is not None else c["e_nom"], float)
        self.reset()

    # ------------------------------------------------------------------------------------------------ supervisor API
    def reset(self):
        self.state = "armed"
        self.enabled = True
        self.direction = None
        self.pose = None
        self.next_getup = None
        self.e0 = None
        self._cal = []
        self._lift_cmd_hist = collections.deque(maxlen=int(self.cfg["step_cmd_s"] / 0.02))   # sole height difference of the standing controller's targets
        self._ev = np.zeros(2)
        self._e_prev = None
        self._conf = 0
        self._alert_t = None
        self._alert_cmd = None
        self.alert = False
        self._rel_prev = None
        self._vrel = 0.0
        self._step_hold = 0
        self.stepping = False
        self._t_fire = None
        self._land_n = 0
        self.propped = False
        self.recovered = False
        self._t_cur, self._R_cur = 0.0, np.eye(3)
        self._cmd = None
        self._t_land = None
        self._phi_acc = None
        self._hq = np.zeros(14)
        self.feat = {}
        self.reason = None

    def disarm(self):
        """call while a get-up plan runs (or any controller that is not standing)."""
        self.state = "disarmed" if self.state == "armed" else self.state

    def arm(self):
        if self.state in ("disarmed", "done"):
            self.reset()

    # ------------------------------------------------------------------------------------------------ estimation
    def estimate(self, q, quat, gyro, q_cmd=None):
        """features of this tick: e (COM - sole centre, heading frame), xi, signed distance, tilt, lean vector. `q_cmd`: the joint targets the
        standing controller sent last (None = unknown): a step it COMMANDS counts as a step before the joints have moved."""
        c = self.cfg
        R = quat_to_rot(quat)
        Rh = heading_rot(R)
        pts_b = np.vstack([sole_points(q, "left"), sole_points(q, "right")])      # pelvis frame
        pts = pts_b @ Rh.T
        ctr = pts[:, :2].mean(axis=0)
        com = (Rh @ self.com_b)[:2]
        e = com - ctr
        # stance: a foot that the JOINTS lift (sole height difference along the pelvis z axis) or move relative to the other foot is a
        # step (a deliberate swing or a recovery step), not a tipping body: a tipping body has stiff legs, both soles keep the same
        # kinematic height and foot separation, whatever the pelvis tilt
        dz = sole_lift(pts_b)                                       # in the PELVIS frame: joint-made lift only, not the roll of a tipping body
        rel = pts[:4, :2].mean(axis=0) - pts[4:, :2].mean(axis=0)
        if self._rel_prev is not None:
            self._vrel = 0.7 * self._vrel + 0.3 * float(np.linalg.norm(rel - self._rel_prev)) / 0.02
        self._rel_prev = rel
        cmd_step = False
        if q_cmd is not None:
            lift_cmd = sole_lift(np.vstack([sole_points(np.asarray(q_cmd, float), s) for s in ("left", "right")]))
            cmd_step = (bool(self._lift_cmd_hist) and lift_cmd - min(self._lift_cmd_hist) > c["step_dz"]
                        and float(np.linalg.norm(gyro)) < c["step_cmd_gyro"])
            self._lift_cmd_hist.append(lift_cmd)
        moving = dz > c["step_dz"] or self._vrel > c["step_v"]      # a commanded step has no hold-off: a hit ends it at once
        if moving:
            self._step_hold = int(c["step_hold"] / 0.02)
        elif self._step_hold > 0:
            self._step_hold -= 1
        was = self.stepping
        self.stepping = moving or self._step_hold > 0 or cmd_step
        if self.stepping:
            # the sole centre jumps and moves with the feet: no COM velocity from it; restart the estimate after the step
            self._e_prev = None
            self._ev = np.zeros(2)
        if self.stepping and not was:
            self._conf = 0
        if self._e_prev is not None:
            v = (e - self._e_prev) / 0.02
            a = c["ev_alpha"]
            self._ev = (1 - a) * self._ev + a * v
        self._e_prev = e
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
        lean = Rh[:2, 2].copy()                       # horizontal part of the pelvis z axis: (forward, left)
        gh = Rh @ np.asarray(gyro, float)             # body rates in the heading frame (y: pitch forward positive)
        # lean rate: forward lean d(lean_x)/dt = +gyro_y (pitch about y), lean_y rate = -gyro_x
        lean_rate = np.array([gh[1], -gh[0]])
        return R, Rh, pts, ctr, e, tilt, lean, lean_rate

    def step(self, t, q, dq, quat, gyro, tau=None, q_cmd=None):
        c = self.cfg
        q = np.asarray(q, float)
        if self.state in ("disarmed",):
            return None
        R, Rh, pts, ctr, e, tilt, lean, lean_rate = self.estimate(q, quat, gyro, q_cmd)
        gyro = np.asarray(gyro, float)
        if self.state == "armed":
            return self._armed(t, q, quat, gyro, R, pts, ctr, e, tilt, lean, lean_rate, q_cmd)
        return self._reflex(t, q, dq, quat, gyro, R, Rh, tilt, q_cmd)

    # ------------------------------------------------------------------------------------------------ detector
    def _armed(self, t, q, quat, gyro, R, pts, ctr, e, tilt, lean, lean_rate, q_cmd):
        c = self.cfg
        gn = float(np.linalg.norm(gyro))
        if self.e0 is None:
            # auto-zero: mean of e over the first quiet ticks (the COM point model of the real robot is off by a few cm)
            if tilt < c["quiet_tilt"] and gn < c["quiet_gyro"] and not self.stepping:
                self._cal.append(e.copy())
            else:
                self._cal = []
            if len(self._cal) >= c["calib_ticks"]:
                self.e0 = np.mean(self._cal, axis=0)
            else:
                self.feat = dict(tilt=tilt, calib=len(self._cal))
                # before the zero is known only the tilt backup is active
                if tilt > c["tilt_hard"]:
                    return self._fire(t, q, quat, gyro, R, e, lean, q_cmd, "tilt(uncalibrated)")
                return None
        com_rel = e - self.e0 + self.e_nom                       # COM relative to the sole centre, zeroed
        xi = com_rel + self._ev / c["omega"]
        H = hull(pts[:, :2] - ctr)
        sd = signed_dist(H, xi)
        sd_com = signed_dist(H, com_rel)
        lean_dir = lean / (np.linalg.norm(lean) + 1e-9)
        rate_al = float(lean_rate @ lean_dir)
        self.feat = dict(tilt=tilt, sd=sd, sd_com=sd_com, xi=xi.copy(), com=com_rel.copy(), ev=self._ev.copy(), rate=rate_al)
        reason = None
        if self.stepping:
            if tilt > c["tilt_step"] and rate_al > 0.0:
                reason = "tilt(step)"
        elif sd > c["xi_margin"]:
            reason = "capture-point"
        elif float(np.linalg.norm(lean_rate)) > c["rate_fast"] and tilt > c["tilt_fast_min"]:
            reason = "impulse"
        elif tilt > c["tilt_hard"]:
            reason = "tilt"
        elif tilt > c["tilt_soft"] and rate_al > c["rate_soft"]:
            reason = "tilt-rate"
        self._conf = self._conf + 1 if reason else 0
        if self._conf >= c["confirm"]:
            self._xi_dir = xi - 0.0
            return self._fire(t, q, quat, gyro, R, e, lean, q_cmd, reason, xi=xi, com=com_rel)
        # ALERT (optional, alert_roll > 0): a disturbance that may become a fall -> only the two shoulder rolls go out (hands off the
        # hip links, 2 cm clear when standing) while the standing controller keeps every other joint; state stays 'armed'
        if c["alert_roll"] > 0 and not self.stepping:
            if float(np.linalg.norm(lean_rate)) > c["alert_rate"] or sd > c["alert_sd"]:
                self._alert_t = t
        if c["alert_roll"] > 0 and self._alert_t is not None and t - self._alert_t < c["alert_hold"] and q_cmd is not None:
            if self._alert_cmd is None:
                self._alert_cmd = np.asarray(q_cmd, float).copy()
            a = np.asarray(q_cmd, float).copy()
            for r, sg in ((16, 1.0), (23, -1.0)):
                a[r] = float(np.clip(sg * c["alert_roll"], self._alert_cmd[r] - 0.2, self._alert_cmd[r] + 0.2)) if abs(self._alert_cmd[r]) < c["alert_roll"] else sg * c["alert_roll"]
                self._alert_cmd[r] = a[r]
            kp, kd = base_gains()
            self.alert = True
            return {"q": a, "kp": kp, "kd": kd, "state": "armed", "alert": True, "mask": _ARM_ROLL_MASK.copy()}
        self.alert = False
        self._alert_cmd = None
        return None

    def _fire(self, t, q, quat, gyro, R, e, lean, q_cmd, reason, xi=None, com=None):
        self.state = "falling"
        self.reason = reason
        self._t_fire = t
        self._cmd = np.asarray(q_cmd if q_cmd is not None else q, float).copy()
        if self._alert_cmd is not None:
            self._cmd[[16, 23]] = self._alert_cmd[[16, 23]]
        v = lean / (np.linalg.norm(lean) + 1e-9)
        if xi is not None:
            vx = (xi - 0.0)
            v = v + vx / (np.linalg.norm(vx) + 1e-9)
        self._phi = math.atan2(v[1], v[0])
        self.direction = math.degrees(self._phi)
        return self._reflex(t, q, None, quat, gyro, R, None, None, q_cmd, first=True)

    def _land(self):
        c = self.cfg
        self.state = "landed"
        self._t_land = self._t_cur
        self.pose = classify_pose(self._R_cur)
        if self.pose in ("upright", "other"):
            self.pose = "supine" if self._R_cur[2, 0] >= 0 else "prone"
            self.propped = True
        self.next_getup = {"supine": "back", "prone": "face_down"}.get(self.pose)
        if self.pose in ("side_L", "side_R") and (c["roll_stages"] is not None or c["roll_pose"] is not None):
            self.state = "rolling"
            self._sup_n = 0

    def reset_soft(self):
        self._conf = 0
        self._alert_t = None
        self._alert_cmd = None

    # ------------------------------------------------------------------------------------------------ reflex
    def _weights(self, phi):
        k = self.cfg["dir_kappa"]
        w = np.exp(k * (np.cos(phi - CLASS_DIR) - 1.0))
        return w / w.sum()

    def _reflex(self, t, q, dq, quat, gyro, R, Rh, tilt, q_cmd, first=False):
        c = self.cfg
        lo, hi = _joint_range()
        if R is None:
            R = quat_to_rot(quat)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
        if Rh is None:
            Rh = heading_rot(R)
        tf = t - self._t_fire
        self._t_cur, self._R_cur = t, R
        # keep refining the direction while the lean grows (the first estimate is early and noisy)
        lean = Rh[:2, 2]
        if 8.0 < tilt < c["dir_refine_max"] and self.state == "falling" and tf < 0.6:
            ph = math.atan2(lean[1], lean[0])
            d = (ph - self._phi + math.pi) % (2 * math.pi) - math.pi
            self._phi += 0.3 * d
            self.direction = math.degrees(self._phi)
        w = self._weights(self._phi)
        qk = sum(wi * p for wi, p in zip(w, self.poses))
        rate = c["rate"]
        if self.state == "falling":
            if tilt > 60.0 and float(np.linalg.norm(gyro)) < c["land_gyro"]:
                self._land_n += 1
            else:
                self._land_n = 0
            if self._land_n >= c["land_ticks"]:
                self._land()
            elif tf > c["t_unsettled"]:
                # not lying after t_unsettled s (propped on knees/arms, still upright, or very slow): settle / hand back, never leave it undefined
                self.state = "settling"
                self._t_settle = t
                self._rest_n = 0
                self._up_n = 0
        if self.state == "settling":
            gn = float(np.linalg.norm(gyro))
            lying = tilt > 60.0 and gn < c["land_gyro"]
            self.next_getup = "back" if R[2, 0] >= 0 else "face_down"      # provisional answer while settling (the plan choice depends only on the side the chest faces)
            self._rest_n = self._rest_n + 1 if gn < 0.5 else 0
            self._up_n = self._up_n + 1 if (tilt < c["recover_tilt"] and gn < 0.5) else 0
            if lying:
                self._land()
            elif self._up_n >= 25:
                # standing again (the reflex did not end in a fall): give the joints back to the standing controller
                self.state = "armed"
                self.recovered = True
                self.reset_soft()
                return None
            elif t - self._t_settle > c["t_settle"]:
                # at rest but not flat (propped): decide by the side the chest faces; the get-up plan choice does not depend on the exact tilt
                self.pose = "supine" if R[2, 0] >= 0 else "prone"
                self.propped = True
                self.next_getup = {"supine": "back", "prone": "face_down"}[self.pose]
                self.state = "done"
                self._t_land = t
            else:
                qk = self._cmd.copy()                       # hold where it is, but soft: the body sinks onto the floor
                rate = c["rate"]
            if c["passive"] and self.state == "falling":
                return None
        if self.state == "rolling":
            lying_left = self.pose == "side_L"
            if c["roll_stages"] is not None:
                te = t - self._t_land
                acc = 0.0
                rp = None
                for dur, pose in c["roll_stages"]:
                    acc += dur
                    if te < acc:
                        rp = np.asarray(pose, float)
                        break
                if rp is None:
                    rp = np.asarray(c["roll_stages"][-1][1], float)
            else:
                rp = np.asarray(c["roll_pose"], float)
            qk = rp if lying_left else mirror_pose(rp)
            rate = c["roll_rate"]
            pz = classify_pose(R)
            self._sup_n = self._sup_n + 1 if (pz == "supine" and float(np.linalg.norm(gyro)) < c["land_gyro"]) else 0
            if self._sup_n >= 10:
                self.pose, self.next_getup, self.state = "supine", "back", "landed"
                self._t_land = t
            elif t - self._t_land > c["roll_t_max"]:
                self.state = "done"                      # could not roll: pose stays side_*, no get-up proposed
                self.next_getup = None
        if self.state == "landed":
            if self.pose == "supine":
                qk = np.asarray(c["rest_pose"], float)
                rate = c["roll_rate"]
            if t - self._t_land >= c["t_done"]:
                self.state = "done"
        if self.state == "done":
            if self.pose == "supine":
                qk = np.asarray(c["rest_pose"], float)
                rate = c["roll_rate"]
            elif self.pose in ("side_L", "side_R") and (c["roll_stages"] is not None or c["roll_pose"] is not None):
                rp = np.asarray(c["roll_stages"][-1][1] if c["roll_stages"] is not None else c["roll_pose"], float)
                qk = rp if self.pose == "side_L" else mirror_pose(rp)
        # target: rate-limited approach to the key pose
        tgt = np.clip(qk, lo, hi)
        if c["arm_roll_first"] > 0 and self.state == "falling" and tf < c["arm_wait_max"]:
            # the arms leave the hip region first (hands hang right next to the hip links): hold everything except the two shoulder rolls
            # until both shoulders are out (or arm_wait_max s), then the whole pose goes at once
            clear = all(abs(q[r]) >= c["arm_roll_first"] - 0.1 for r in (16, 23))
            if not clear:
                keep = np.ones(29, bool)
                keep[[16, 23]] = False
                tgt = tgt.copy()
                tgt[keep] = self._cmd[keep]
                tgt[16] = max(tgt[16], c["arm_roll_first"])
                tgt[23] = min(tgt[23], -c["arm_roll_first"])
        cmd = np.clip(tgt, self._cmd - rate, self._cmd + rate)
        self._cmd = cmd
        # gains: SONIC-scale per joint group (the stand plan's own gains are not known here)
        kp, kd = base_gains()
        if c["class_gains"] is not None:
            kl, kll, ka, lt = (np.asarray(c["class_gains"], float).T @ w)
        else:
            kl, kll, ka, lt = c["kp_leg"], c["kp_leg_land"], c["kp_arm"], c["land_tilt"]
        soft = tilt >= lt or self.state in ("settling", "landed", "done")
        legs = np.r_[0:12]
        kp[legs] *= kll if soft else kl
        kp[12:15] *= c["kp_waist"]
        kp[15:29] *= ka
        if self.state in ("rolling", "landed", "done"):
            kp[legs] = base_gains()[0][legs] * c["roll_kp"][0]
            kp[12:15] = base_gains()[0][12:15] * c["roll_kp"][0]
            kp[15:29] = base_gains()[0][15:29] * c["roll_kp"][1]
        kd = kd * c["kd_scale"] * np.sqrt(kp / base_gains()[0])
        out = {"q": cmd, "kp": kp, "kd": kd, "state": self.state, "direction": self.direction, "pose": self.pose,
               "tilt": tilt, "t_fall": tf}
        if c["hand_curl"] > 0 and c["hand_fist"] is not None:
            tgt_h = float(c["hand_curl"]) * np.asarray(c["hand_fist"], float)
            self._hq = np.clip(tgt_h, self._hq - c["hand_rate"], self._hq + c["hand_rate"])
            out["hand_q"] = self._hq.copy()
        return out


def classify_pose(R):
    """supine / prone / side_L / side_R from the pelvis axes (R = pelvis -> world)."""
    ax, ay = R[2, 0], R[2, 1]
    if R[2, 2] > 0.8:
        return "upright"
    if ax > 0.6:
        return "supine"
    if ax < -0.6:
        return "prone"
    if abs(ay) > 0.6:
        return "side_L" if ay < 0 else "side_R"
    return "other"


_ARM_ROLL_MASK = np.zeros(29, bool)
_ARM_ROLL_MASK[[16, 23]] = True
_KP = np.array([198, 198, 80, 198, 57, 57, 198, 198, 80, 198, 57, 57, 161, 114, 114] + [43] * 5 + [17, 17] + [43] * 5 + [17, 17], float)
_KD = np.array([8.9, 8.9, 3.6, 8.9, 2.6, 2.6, 8.9, 8.9, 3.6, 8.9, 2.6, 2.6, 5.1, 3.6, 3.6] + [1.6] * 5 + [1.1, 1.1] + [1.6] * 5 + [1.1, 1.1], float)


def base_gains():
    return _KP.copy(), _KD.copy()
