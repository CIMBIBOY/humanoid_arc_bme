#!/usr/bin/env python3
"""Get-up runner for the Unitree G1 (29 DoF): runs an ONNX get-up policy over rt/lowstate -> rt/lowcmd, then hands over to SONIC.

    getup_runner.py check   --layout L.yaml                                  # parse the layout, load the policy, time inference; no robot
    getup_runner.py dry-run --layout L.yaml --iface eth0 [--seconds 20]      # robot: READ ONLY, computes actions, never creates a publisher
    getup_runner.py record  --iface eth0 --seconds 10 --out ls.npz           # robot: READ ONLY, saves lowstate for replay
    getup_runner.py replay  --layout L.yaml --replay ls.npz [--keys 3.0:x]   # no robot: open-loop replay of a recorded lowstate file
    getup_runner.py run     --layout L.yaml --iface eth0 --allow-lowcmd      # robot: COMMANDS the motors (typed confirmation)

NOTHING HERE HAS RUN ON A ROBOT. Written 2026-12-11 for the 2026-12-12 tests; see ROBOT_TEST_PLAN.md for the order.

Phases (one state machine, the same code in every mode):
  PRECHECK -> RAMP (gains from damping to the policy gains, targets = pose at start, ramp_s) -> POLICY -> (done)
  HOLD_FOR_SONIC (the policy keeps balancing; optional start-gate touch) -> RELEASED (SONIC's first rt/lowcmd: stop publishing
  at once, keep logging lowstate for post_log_s) -> exit.
  Other ends: DAMP (kp 0, kd 8 on every motor, the SONIC deploy's 'O' command), POLICY_HOLD (standing, sequence stopped, the
  policy keeps balancing), ESTOP_HOLD (freeze the last command; only the planned --ramp-only stop of a lying robot).
  No stiff "statue" hold of a standing robot anywhere: agent 2 measured in Isaac (2026-12-11) that a PD hold at the default
  pose with SONIC's gains lets a free G1 fall in about 1.4 s.

E-stop decision (decide_estop):
  * another rt/lowcmd writer appeared       -> stop publishing at once (never fight another controller; success if after done)
  * 'd' key or remote L2+B                  -> DAMP in every phase
  * robot lying or half-risen               -> DAMP (low, nothing to fall from far; damping needs no state so it also works blind)
  * robot standing, operator stop (any key, remote B) in POLICY / HOLD_FOR_SONIC
                                            -> POLICY_HOLD (the policy keeps balancing, no hand-over; next stop -> DAMP)
  * robot standing, any other fault         -> DAMP (the policy cannot be trusted or cannot run; a freeze would only delay
                                               a stiff fall by ~1.4 s; damping lets it fold down)
  * an exception in the loop while commanding -> DAMP sent 10 times, then exit 3.

Watchdog (checked every tick before anything is sent): lowstate older than 0.1 s or its tick frozen; one loop period > 3x dt or three in a row
> 2x dt, or a tick's compute time > 2x dt; a measured joint outside its range +- margin; a joint speed above 0.9x its motor limit; motor temperature >= 75 C;
motor error bits != 0 (meaning unknown; as the repo runtime); tilt beyond tilt_limit_deg once the robot has stood; get-up not done
within getup_timeout_s; a non-finite action; any key (stdin) or remote B; another rt/lowcmd writer.

Per-step clamps on what is sent (in order): raw action clip -> EMA smoothing (as trained) -> joint range (minus 0.02 rad) -> target
rate (max_target_rate rad/s) -> predicted torque |kp (q_t - q) - kd dq| <= effort limit x torque_scale (moves q_t, since only q, kp,
kd are sent; dq target and tau are always 0) -> joint range again -> finite check.

Pelvis height (the robot has no height sensor): forward kinematics of both legs from the joint angles (SONIC's g1_29dof.xml chain),
rotated by the IMU roll/pitch (yaw does not change height); height = pelvis origin above the lowest of the 8 sole points. Valid only
with a foot on the floor; a robot held up in the air by a person reads as standing (see ROBOT_TEST_PLAN.md).
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------------------------------------- robot constants
MOTOR_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint",
    "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
N = 29
assert len(MOTOR_JOINTS) == N
JIDX = {n: i for i, n in enumerate(MOTOR_JOINTS)}

# Joint ranges (rad) and effort limits (Nm): gear_sonic_deploy/g1/g1_29dof.xml (read 2026-12-11). The repo's kinematics URDF has
# narrower waist ranges (yaw +-0.52, roll/pitch +-0.26) and 139 Nm hip roll; this table follows SONIC's model. Override per layout.
JOINT_RANGE = np.array([
    (-2.5307, 2.8798), (-0.5236, 2.9671), (-2.7576, 2.7576), (-0.087267, 2.8798), (-0.87267, 0.5236), (-0.2618, 0.2618),
    (-2.5307, 2.8798), (-2.9671, 0.5236), (-2.7576, 2.7576), (-0.087267, 2.8798), (-0.87267, 0.5236), (-0.2618, 0.2618),
    (-2.618, 2.618), (-0.52, 0.52), (-0.52, 0.52),
    (-3.0892, 2.6704), (-1.5882, 2.2515), (-2.618, 2.618), (-1.0472, 2.0944), (-1.97222, 1.97222), (-1.61443, 1.61443), (-1.61443, 1.61443),
    (-3.0892, 2.6704), (-2.2515, 1.5882), (-2.618, 2.618), (-1.0472, 2.0944), (-1.97222, 1.97222), (-1.61443, 1.61443), (-1.61443, 1.61443),
])
EFFORT = np.array([88, 88, 88, 139, 50, 50] * 2 + [88, 50, 50] + [25, 25, 25, 25, 25, 5, 5] * 2, dtype=float)
# Motor speed limits (rad/s), URDF velocity per motor class: 7520-22 20, 7520-14 32, 5020 37, 4010 22.
_MOTOR = ([("7520_22", 1), ("7520_22", 1), ("7520_14", 1), ("7520_22", 1), ("5020", 2), ("5020", 2)] * 2
          + [("7520_14", 1), ("5020", 2), ("5020", 2)] + ([("5020", 1)] * 5 + [("4010", 1)] * 2) * 2)
VELOCITY = np.array([{"7520_22": 20.0, "7520_14": 32.0, "5020": 37.0, "4010": 22.0}[m] for m, _ in _MOTOR])

# SONIC deploy default pose and gains (policy_parameters.hpp: kp = armature w^2, kd = 4 armature w, w = 2 pi 10 Hz).
SONIC_DEFAULT = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
                          0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0], dtype=float)
_W = 2.0 * math.pi * 10.0
_ARM = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}
SONIC_KP = np.array([_ARM[m] * _W * _W * k for m, k in _MOTOR])
SONIC_KD = np.array([4.0 * _ARM[m] * _W * k for m, k in _MOTOR])
DAMPING_KD = 8.0  # the deploy's CreateDampingCommand and the vendor damping (kp 0, kd 8)

# ----------------------------------------------------------------------------------------------------------- kinematics
# Leg chain (g1_29dof.xml): per body (pos in parent, quat wxyz or None, joint axis). Pelvis origin is the free-joint frame.
_LEG = {
    "left": [((0, 0.064452, -0.1027), None, (0, 1, 0)), ((0, 0.052, -0.030465), (0.996179, 0, -0.0873386, 0), (1, 0, 0)),
             ((0.025001, 0, -0.12412), None, (0, 0, 1)), ((-0.078273, 0.0021489, -0.17734), (0.996179, 0, 0.0873386, 0), (0, 1, 0)),
             ((0, -9.4445e-05, -0.30001), None, (0, 1, 0)), ((0, 0, -0.017558), None, (1, 0, 0))],
    "right": [((0, -0.064452, -0.1027), None, (0, 1, 0)), ((0, -0.052, -0.030465), (0.996179, 0, -0.0873386, 0), (1, 0, 0)),
              ((0.025001, 0, -0.12412), None, (0, 0, 1)), ((-0.078273, -0.0021489, -0.17734), (0.996179, 0, 0.0873386, 0), (0, 1, 0)),
              ((0, 9.4445e-05, -0.30001), None, (0, 1, 0)), ((0, 0, -0.017558), None, (1, 0, 0))],
}
_SOLE = np.array([(-0.05, 0.025, -0.03), (-0.05, -0.025, -0.03), (0.12, 0.03, -0.03), (0.12, -0.03, -0.03)])  # sphere centres
_SOLE_R = 0.005


def quat_to_rot(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not n > 0:
        raise ValueError("zero quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _axis_rot(axis, a) -> np.ndarray:
    ax = np.asarray(axis, float)
    k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)


def projected_gravity(quat) -> np.ndarray:
    """Gravity direction in the body (pelvis IMU) frame, as Isaac Lab's projected_gravity_b."""
    return quat_to_rot(quat).T @ np.array([0.0, 0.0, -1.0])


def tilt_deg(quat) -> float:
    """Angle between the pelvis z axis and world up (0 = upright, 90 = lying)."""
    return math.degrees(math.acos(max(-1.0, min(1.0, quat_to_rot(quat)[2, 2]))))


def sole_points(q29, side: str) -> np.ndarray:
    """The 4 sole sphere centres of one foot in the pelvis frame."""
    off = 0 if side == "left" else 6
    R, p = np.eye(3), np.zeros(3)
    for k, (pos, bq, axis) in enumerate(_LEG[side]):
        p = p + R @ np.asarray(pos, float)
        if bq is not None:
            R = R @ quat_to_rot(bq)
        R = R @ _axis_rot(axis, float(q29[off + k]))
    return p + _SOLE @ R.T


def estimate_height(q29, quat) -> tuple[float, float]:
    """(pelvis height above the lowest sole point, height difference between the two feet's lowest points), metres.
    Assumes the lowest sole point touches the floor; IMU roll/pitch from the quaternion (yaw does not change z)."""
    R = quat_to_rot(quat)
    zl = (sole_points(q29, "left") @ R.T)[:, 2].min()
    zr = (sole_points(q29, "right") @ R.T)[:, 2].min()
    return float(-min(zl, zr) + _SOLE_R), float(abs(zl - zr))


# ----------------------------------------------------------------------------------------------------------- layout
class LayoutError(ValueError):
    pass


@dataclasses.dataclass
class SafetyCfg:
    stale_s: float = 0.10              # lowstate older than this -> fault
    overrun_factor: float = 2.0        # loop period > factor * dt -> fault
    joint_margin: float = 0.10         # rad outside the range table -> fault
    target_margin: float = 0.02        # targets kept this far inside the range (as in training)
    vel_frac: float = 0.9              # joint speed > frac * motor limit -> fault
    torque_scale: float = 1.0          # predicted torque clamp = scale * effort limit
    max_target_rate: float = 10.0      # rad/s per joint (0.2 rad per tick at 50 Hz)
    temp_max_c: float = 75.0           # as operator_runtime.motor_temp_max_c
    tilt_limit_deg: float = 30.0       # after the robot has stood once
    getup_timeout_s: float = 20.0      # POLICY phase longer than this without done -> fault
    stale_hold_max_s: float = 2.0      # ESTOP_HOLD with no lowstate for this long -> damping
    lying_tilt_deg: float = 60.0       # posture classes
    stand_tilt_deg: float = 20.0
    stand_height_m: float = 0.60


@dataclasses.dataclass
class DoneCfg:
    tilt_deg: float = 10.0
    height_m: float = 0.70             # SONIC default pose reads about 0.75 by FK (tests)
    gyro_rad_s: float = 0.5            # |IMU angular rate|
    joint_vel_rad_s: float = 1.0       # max |dq| over the legs and waist
    height_rate_m_s: float = 0.10      # |d height / dt| (filtered)
    feet_level_m: float = 0.03         # both feet on the floor
    hold_s: float = 1.0                # all of the above continuously for this long


@dataclasses.dataclass
class HandoverCfg:
    """handover/PROTOCOL.md (agent 2, 2026-12-11 01:23): the get-up policy balances until the gate check below holds for
    gate_hold_s; then the runner STOPS publishing, touches the gate, and SONIC's first rt/lowcmd must follow within
    sonic_wait_s, else the runner takes over again (policy). Never two writers on purpose."""
    post_log_s: float = 10.0           # keep logging lowstate after release
    gate_tilt_deg: float = 5.0         # PROTOCOL section 2
    gate_gyro_rad_s: float = 0.25
    gate_dq_rad_s: float = 0.25        # largest joint speed, all 29 motors
    gate_height_m: float = 0.70        # PROTOCOL's 0.72 m is on agent 2's FK scale (0.788 m at the default pose); this FK reads
                                       # 0.757 m there (agent 1's MuJoCo FK agrees). The offset is 1.6-3.1 cm inside the gate
                                       # range (Sonnet check), so 0.70 here = about 0.72-0.73 on agent 2's scale
    gate_leg_err_rad: float = 0.15     # largest leg joint distance from SONIC's default angles
    gate_hold_s: float = 0.5
    sonic_wait_s: float = 0.08         # longest silence from our LAST command to taking back over if SONIC has not written
                                       # (PROTOCOL section 4 says 0.1 s after the gate; the sim's motors go passive after 0.1 s)


@dataclasses.dataclass
class Layout:
    name: str
    policy_path: Path | None
    control_hz: float
    policy_joints: list[int]           # motor index of each policy joint, policy order
    default: np.ndarray                # 29, motor order (action offset for policy joints, fixed target for the others)
    kp: np.ndarray                     # 29
    kd: np.ndarray                     # 29
    action_scale: np.ndarray           # n policy joints
    action_clip: float
    action_ema: float                  # 1.0 = no smoothing
    obs_terms: list[dict]
    history: int
    history_order: str                 # term_major (Isaac Lab) | frame_major
    obs_clip: float | None
    start_orientation: str             # supine | prone | any
    ramp_s: float
    joint_range: np.ndarray
    effort: np.ndarray
    velocity: np.ndarray
    safety: SafetyCfg
    done: DoneCfg
    handover: HandoverCfg
    onnx_input: str | None = None

    @property
    def dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def n_act(self) -> int:
        return len(self.policy_joints)

    def obs_dim(self) -> int:
        return sum(_term_dim(t, self.n_act) for t in self.obs_terms) * self.history


OBS_TERMS = {"base_ang_vel": 3, "projected_gravity": 3, "joint_pos_rel": None, "joint_pos": None, "joint_vel": None,
             "last_action": None, "base_quat_wxyz": 4}


def _term_dim(t, n_act):
    if t["name"] == "constant":
        return len(t["value"])
    d = OBS_TERMS[t["name"]]
    return n_act if d is None else d


def _per_joint(val, names, what, n_expected=None, allow_scalar=True):
    """A scalar, a list in `names` order, or a {joint: value} dict covering all names -> np.array in names order."""
    if isinstance(val, (int, float)) and allow_scalar:
        return np.full(len(names), float(val))
    if isinstance(val, dict):
        missing = [n for n in names if n not in val]
        extra = [k for k in val if k not in names]
        if missing or extra:
            raise LayoutError(f"{what}: missing {missing} / unknown {extra}")
        return np.array([float(val[n]) for n in names])
    if isinstance(val, (list, tuple)):
        if len(val) != len(names):
            raise LayoutError(f"{what}: {len(val)} values for {len(names)} joints")
        return np.array([float(v) for v in val])
    raise LayoutError(f"{what}: need a number, a list or a dict")


def layout_from_dict(d: dict, base_dir: Path | None = None) -> Layout:
    if not isinstance(d, dict):
        raise LayoutError("layout must be a mapping")
    known = {"name", "policy", "control_hz", "joint_order", "default_pose", "kp", "kd", "action_scale", "action_clip", "action_ema",
             "obs", "fixed_joints", "start", "ramp_s", "limits", "safety", "done", "handover", "onnx_input"}
    unknown = set(d) - known
    if unknown:
        raise LayoutError(f"unknown layout keys {sorted(unknown)} (typo?)")
    for k in ("joint_order", "default_pose", "kp", "kd", "action_scale", "obs", "control_hz"):
        if k not in d:
            raise LayoutError(f"layout needs '{k}'")
    order = list(d["joint_order"])
    bad = [n for n in order if n not in JIDX]
    if bad:
        raise LayoutError(f"unknown joints {bad}")
    if len(set(order)) != len(order):
        raise LayoutError("joint_order has duplicates")
    pj = [JIDX[n] for n in order]
    fixed = d.get("fixed_joints") or {}
    if set(fixed) & set(order):
        raise LayoutError(f"joints both in joint_order and fixed_joints: {sorted(set(fixed) & set(order))}")
    uncovered = [n for n in MOTOR_JOINTS if n not in order and n not in fixed]
    if uncovered:
        raise LayoutError(f"every motor must be in joint_order or fixed_joints; not covered: {uncovered}")
    default, kp, kd = np.zeros(N), np.zeros(N), np.zeros(N)
    default[pj] = _per_joint(d["default_pose"], order, "default_pose", allow_scalar=False)
    kp[pj] = _per_joint(d["kp"], order, "kp")
    kd[pj] = _per_joint(d["kd"], order, "kd")
    for n, spec in fixed.items():
        if n not in JIDX:
            raise LayoutError(f"fixed_joints: unknown joint {n}")
        try:
            default[JIDX[n]], kp[JIDX[n]], kd[JIDX[n]] = float(spec["q"]), float(spec["kp"]), float(spec["kd"])
        except (KeyError, TypeError) as e:
            raise LayoutError(f"fixed_joints.{n}: need q, kp, kd") from e
    if (kp < 0).any() or (kd < 0).any():
        raise LayoutError("negative gain")
    if not (np.isfinite(default).all() and np.isfinite(kp).all() and np.isfinite(kd).all()):
        raise LayoutError("non-finite default/kp/kd")
    hz = float(d["control_hz"])
    if not 10 <= hz <= 500:
        raise LayoutError(f"control_hz {hz} outside 10..500")
    obs = d["obs"]
    terms = obs.get("terms") if isinstance(obs, dict) else None
    if not terms:
        raise LayoutError("obs.terms: need a list of terms")
    norm_terms = []
    for t in terms:
        t = {"name": t} if isinstance(t, str) else dict(t)
        if t.get("name") not in OBS_TERMS and t.get("name") != "constant":
            raise LayoutError(f"obs term {t.get('name')!r} not supported (supported: {sorted(OBS_TERMS)} + constant)")
        if t["name"] == "constant" and not isinstance(t.get("value"), (list, tuple)):
            raise LayoutError("obs term constant needs value: [..]")
        dim = _term_dim(t, len(order))
        sc = t.get("scale", 1.0)
        t["scale"] = np.full(dim, float(sc)) if isinstance(sc, (int, float)) else np.asarray(sc, float)
        if t["scale"].shape != (dim,):
            raise LayoutError(f"obs term {t['name']}: scale length {t['scale'].shape} != {dim}")
        norm_terms.append(t)
    history = int(obs.get("history_length", 1))
    horder = obs.get("history_order", "term_major")
    if history < 1 or horder not in ("term_major", "frame_major"):
        raise LayoutError("obs.history_length >= 1, obs.history_order term_major|frame_major")
    rng, eff, vel = JOINT_RANGE.copy(), EFFORT.copy(), VELOCITY.copy()
    for n, spec in (d.get("limits") or {}).items():
        if n not in JIDX:
            raise LayoutError(f"limits: unknown joint {n}")
        i = JIDX[n]
        if "range" in spec:
            rng[i] = [float(spec["range"][0]), float(spec["range"][1])]
        if "effort" in spec:
            eff[i] = float(spec["effort"])
        if "velocity" in spec:
            vel[i] = float(spec["velocity"])

    def sub(cls, key):
        raw = d.get(key) or {}
        names = {f.name for f in dataclasses.fields(cls)}
        bad = set(raw) - names
        if bad:
            raise LayoutError(f"{key}: unknown keys {sorted(bad)}")
        return raw

    safety = SafetyCfg(**{k: float(v) for k, v in sub(SafetyCfg, "safety").items()})
    done = DoneCfg(**{k: float(v) for k, v in sub(DoneCfg, "done").items()})
    ho = HandoverCfg(**{k: float(v) for k, v in sub(HandoverCfg, "handover").items()})
    start = (d.get("start") or {}).get("orientation", "supine")
    if start not in ("supine", "prone", "any"):
        raise LayoutError("start.orientation: supine | prone | any")
    pol = d.get("policy")
    ppath = None
    if pol:
        ppath = Path(pol)
        if not ppath.is_absolute() and base_dir is not None:
            ppath = base_dir / ppath
    ema = float(d.get("action_ema", 1.0))
    if not 0 < ema <= 1:
        raise LayoutError("action_ema in (0, 1]")
    lay = Layout(name=str(d.get("name", "unnamed")), policy_path=ppath, control_hz=hz, policy_joints=pj, default=default, kp=kp,
                 kd=kd, action_scale=_per_joint(d["action_scale"], order, "action_scale"),
                 action_clip=float(d.get("action_clip", 100.0)), action_ema=ema, obs_terms=norm_terms, history=history,
                 history_order=horder, obs_clip=(float(obs["clip"]) if obs.get("clip") is not None else None),
                 start_orientation=start, ramp_s=float(d.get("ramp_s", 2.0)), joint_range=rng, effort=eff, velocity=vel,
                 safety=safety, done=done, handover=ho, onnx_input=d.get("onnx_input"))
    out = [MOTOR_JOINTS[i] for i in range(N) if not (rng[i, 0] - 1e-9 <= default[i] <= rng[i, 1] + 1e-9)]
    if out:
        raise LayoutError(f"default pose outside the joint range: {out}")
    if lay.ramp_s < 0.5:
        raise LayoutError("ramp_s < 0.5 s is not allowed")
    return lay


def load_layout(path) -> Layout:
    import yaml
    p = Path(path)
    with open(p) as f:
        d = yaml.safe_load(f)
    return layout_from_dict(d, p.parent)


# ----------------------------------------------------------------------------------------------------------- state / commands
@dataclasses.dataclass
class Sample:
    t: float                     # receive time (link clock)
    q: np.ndarray                # 29
    dq: np.ndarray
    tau: np.ndarray
    quat: np.ndarray             # w x y z
    gyro: np.ndarray
    acc: np.ndarray
    tick: int = -1
    temp: np.ndarray | None = None
    err: np.ndarray | None = None
    mode_pr: int = 0
    mode_machine: int = 0
    buttons: int = 0             # wireless remote button word (bit 5 L2, bit 9 B)


@dataclasses.dataclass
class Cmd:
    q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray

    @staticmethod
    def damping(q=None):
        return Cmd(np.zeros(N) if q is None else np.asarray(q, float).copy(), np.zeros(N), np.full(N, DAMPING_KD))


BTN_L2, BTN_B = 1 << 5, 1 << 9  # gamepad.hpp xKeySwitchUnion bit order (R1 L1 start select R2 L2 F1 F2 A B X Y up right down left)


def buttons_from_remote(raw) -> int:
    """Button word from the 40-byte wireless_remote array (bytes 2-3, little endian)."""
    b = bytes(int(x) & 0xFF for x in raw[:4])
    return int.from_bytes(b[2:4], "little") if len(b) >= 4 else 0


def sample_from_lowstate(msg, t: float) -> Sample:
    m = msg.motor_state
    temps, errs = [], []
    for i in range(N):
        tv = getattr(m[i], "temperature", None)
        try:
            temps.append(max(float(x) for x in tv) if hasattr(tv, "__len__") else float(tv))
        except (TypeError, ValueError):
            temps.append(float("nan"))
        errs.append(int(getattr(m[i], "motorstate", 0)))
    return Sample(t=t, q=np.array([m[i].q for i in range(N)], float), dq=np.array([m[i].dq for i in range(N)], float),
                  tau=np.array([getattr(m[i], "tau_est", 0.0) for i in range(N)], float),
                  quat=np.array(msg.imu_state.quaternion, float), gyro=np.array(msg.imu_state.gyroscope, float),
                  acc=np.array(msg.imu_state.accelerometer, float), tick=int(getattr(msg, "tick", -1)),
                  temp=np.array(temps), err=np.array(errs), mode_pr=int(getattr(msg, "mode_pr", 0)),
                  mode_machine=int(getattr(msg, "mode_machine", 0)),
                  buttons=buttons_from_remote(getattr(msg, "wireless_remote", [0] * 40)))


# ----------------------------------------------------------------------------------------------------------- observation
class ObsBuilder:
    def __init__(self, lay: Layout):
        self.lay = lay
        self.hist: list[collections.deque] | None = None

    def frame_terms(self, s: Sample, last_action: np.ndarray) -> list[np.ndarray]:
        lay, pj = self.lay, self.lay.policy_joints
        out = []
        for t in lay.obs_terms:
            n = t["name"]
            if n == "base_ang_vel":
                v = s.gyro
            elif n == "projected_gravity":
                v = projected_gravity(s.quat)
            elif n == "joint_pos_rel":
                v = s.q[pj] - lay.default[pj]
            elif n == "joint_pos":
                v = s.q[pj]
            elif n == "joint_vel":
                v = s.dq[pj]
            elif n == "last_action":
                v = last_action
            elif n == "base_quat_wxyz":
                v = s.quat
            else:
                v = np.asarray(t["value"], float)
            v = np.asarray(v, float) * t["scale"]
            if t.get("clip") is not None:
                v = np.clip(v, -float(t["clip"]), float(t["clip"]))
            out.append(v)
        return out

    def build(self, s: Sample, last_action: np.ndarray) -> np.ndarray:
        terms = self.frame_terms(s, last_action)
        H = self.lay.history
        if self.hist is None:  # Isaac Lab fills the history with the first frame on reset
            self.hist = [collections.deque([v] * H, maxlen=H) for v in terms]
        else:
            for dq_, v in zip(self.hist, terms):
                dq_.append(v)
        if self.lay.history_order == "term_major":
            o = np.concatenate([np.concatenate(list(h)) for h in self.hist])
        else:
            o = np.concatenate([np.concatenate([h[k] for h in self.hist]) for k in range(H)])
        if self.lay.obs_clip is not None:
            o = np.clip(o, -self.lay.obs_clip, self.lay.obs_clip)
        return o.astype(np.float32)


# ----------------------------------------------------------------------------------------------------------- policy
class OnnxPolicy:
    def __init__(self, path, obs_dim: int, n_act: int, input_name: str | None = None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        ins = self.sess.get_inputs()
        if input_name is None:
            if len(ins) != 1:
                raise LayoutError(f"ONNX has {len(ins)} inputs {[i.name for i in ins]}: set onnx_input in the layout")
            input_name = ins[0].name
        self.inp = input_name
        shp = [i.shape for i in ins if i.name == input_name]
        if not shp:
            raise LayoutError(f"ONNX has no input {input_name}")
        if isinstance(shp[0][-1], int) and shp[0][-1] != obs_dim:
            raise LayoutError(f"ONNX input width {shp[0][-1]} != layout obs dim {obs_dim}")
        self.n_act = n_act
        a = self(np.zeros(obs_dim, np.float32))
        if a.shape != (n_act,):
            raise LayoutError(f"ONNX output {a.shape} != ({n_act},)")

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        out = self.sess.run(None, {self.inp: obs.reshape(1, -1).astype(np.float32)})[0]
        return np.asarray(out, float).reshape(-1)


def time_policy(policy, obs_dim: int, n: int = 200) -> dict:
    x = np.zeros(obs_dim, np.float32)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        policy(x)
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1e3
    return {"median_ms": float(np.median(ts)), "p99_ms": float(np.percentile(ts, 99)), "max_ms": float(ts.max())}


# ----------------------------------------------------------------------------------------------------------- safety
CLAMP_KINDS = ("action_clip", "range", "rate", "torque")


def limit_command(lay: Layout, q_des: np.ndarray, kp: np.ndarray, kd: np.ndarray, s: Sample, prev_q: np.ndarray | None,
                  counts: dict | None = None) -> np.ndarray:
    """Per-step clamps on a 29-target vector (see module doc). Returns the targets to send; counts[kind] += joints clamped."""
    sc = lay.safety
    counts = counts if counts is not None else {}
    lo, hi = lay.joint_range[:, 0] + sc.target_margin, lay.joint_range[:, 1] - sc.target_margin
    q = np.clip(q_des, lo, hi)
    counts["range"] = counts.get("range", 0) + int(np.sum(q != q_des))
    if prev_q is not None:
        step = sc.max_target_rate * lay.dt
        q2 = np.clip(q, prev_q - step, prev_q + step)
        counts["rate"] = counts.get("rate", 0) + int(np.sum(q2 != q))
        q = q2
    tlim = lay.effort * sc.torque_scale
    tau = kp * (q - s.q) - kd * s.dq
    over = (np.abs(tau) > tlim) & (kp > 0)
    if over.any():
        q = q.copy()
        q[over] = s.q[over] + (np.sign(tau[over]) * tlim[over] + kd[over] * s.dq[over]) / kp[over]
        counts["torque"] = counts.get("torque", 0) + int(over.sum())
    q = np.clip(q, lo, hi)
    if not np.isfinite(q).all():
        raise FloatingPointError("non-finite target")
    return q


def classify_posture(tilt: float, height: float, sc: SafetyCfg) -> str:
    if tilt > sc.lying_tilt_deg:
        return "lying"
    if tilt < sc.stand_tilt_deg and height > sc.stand_height_m:
        return "standing"
    return "rising"


DAMP_ALWAYS = {"key_d", "remote_L2B"}
OPERATOR_STOP = {"key", "remote_B", "time_limit"}


def decide_estop(reason: str, posture: str, phase: str = "POLICY") -> str:
    """'release' (stop publishing), 'damp', 'policy_hold' (standing: the policy keeps balancing, sequence stopped) or 'hold'
    (freeze the last command; only the planned ramp-only stop on a lying robot). Table in the module doc and README.
    A freeze cannot keep a free standing G1 up (agent 2, Isaac 2026-12-11: PD hold at the default pose with SONIC's gains
    falls in ~1.4 s), so a standing robot either keeps its balancing policy or is damped."""
    if reason == "foreign_lowcmd":
        return "release"
    if reason == "ramp_only":
        return "hold"
    if reason == "done_no_handover":
        return "policy_hold"
    if reason in DAMP_ALWAYS or posture != "standing":
        return "damp"
    if reason in OPERATOR_STOP and phase in ("POLICY", "HOLD_FOR_SONIC", "GATE_OPEN"):
        return "policy_hold"
    return "damp"  # standing + any fault that means the policy cannot be trusted or cannot run (incl. a 2nd stop in POLICY_HOLD)


class DoneDetector:
    def __init__(self, cfg: DoneCfg):
        self.c = cfg
        self.since: float | None = None
        self.h_prev: tuple[float, float] | None = None
        self.h_rate = 0.0

    def update(self, t: float, height: float, feet_diff: float, tilt: float, gyro, dq_legs) -> bool:
        if self.h_prev is not None and t > self.h_prev[0]:
            r = (height - self.h_prev[1]) / (t - self.h_prev[0])
            self.h_rate = 0.8 * self.h_rate + 0.2 * r  # simple low-pass
        self.h_prev = (t, height)
        c = self.c
        ok = (tilt < c.tilt_deg and height > c.height_m and float(np.linalg.norm(gyro)) < c.gyro_rad_s
              and float(np.max(np.abs(dq_legs))) < c.joint_vel_rad_s and abs(self.h_rate) < c.height_rate_m_s
              and feet_diff < c.feet_level_m)
        if not ok:
            self.since = None
            return False
        if self.since is None:
            self.since = t
        return t - self.since >= c.hold_s - 1e-9


# ----------------------------------------------------------------------------------------------------------- links
class ReplayLink:
    """Open-loop replay of a recorded lowstate file (npz: t, q, dq, quat, gyro [, tau, acc, tick, temp, err, mode_pr, buttons,
    foreign_lowcmd_t]). The simulated clock advances by dt per tick (plus `delays`); the robot does not react to commands."""

    def __init__(self, path_or_dict, keys: list[tuple[float, str]] | None = None, delays: dict | None = None,
                 can_command: bool = True):
        d = dict(np.load(path_or_dict)) if not isinstance(path_or_dict, dict) else path_or_dict
        for k in ("t", "q", "dq", "quat", "gyro"):
            if k not in d:
                raise ValueError(f"replay file lacks '{k}'")
        self.d = d
        self.t = np.asarray(d["t"], float)
        self.n = len(self.t)
        self.clock = float(self.t[0])
        self.keys = sorted(keys or [])
        self.delays = dict(delays or {})
        self.foreign_t = np.sort(np.asarray(d.get("foreign_lowcmd_t", []), float))
        self.can_command = can_command
        self.published: list[tuple[float, Cmd]] = []

    def now(self) -> float:
        return self.clock

    def sleep_until(self, t: float):
        extra = 0.0
        for k in list(self.delays):
            if k <= t:
                extra += self.delays.pop(k)
        self.clock = max(self.clock, t) + extra

    def end(self) -> bool:
        return self.clock > self.t[-1]  # stop at the end of the file (otherwise the stale check would always fire last)

    def latest(self) -> Sample | None:
        i = int(np.searchsorted(self.t, self.clock, side="right")) - 1
        if i < 0:
            return None
        d = self.d

        def g(k, default):
            return np.asarray(d[k][i], float) if k in d else default

        return Sample(t=float(self.t[i]), q=g("q", None), dq=g("dq", None), tau=g("tau", np.zeros(N)), quat=g("quat", None),
                      gyro=g("gyro", None), acc=g("acc", np.array([0, 0, 9.81])),
                      tick=int(d["tick"][i]) if "tick" in d else i, temp=g("temp", None),
                      err=np.asarray(d["err"][i]) if "err" in d else None,
                      mode_pr=int(d["mode_pr"][i]) if "mode_pr" in d else 0,
                      buttons=int(d["buttons"][i]) if "buttons" in d else 0)

    def foreign_lowcmd(self) -> int:
        return int(np.searchsorted(self.foreign_t, self.clock, side="right"))

    def poll_keys(self) -> list[str]:
        out = []
        while self.keys and self.keys[0][0] <= self.clock:
            out.append(self.keys.pop(0)[1])
        return out

    def publish(self, cmd: Cmd):
        if not self.can_command:
            raise RuntimeError("publish on a read-only link")
        self.published.append((self.clock, cmd))

    def close(self):
        pass


class KeyReader:
    """stdin keys into a queue (cbreak mode on a terminal). Every key counts; 'd' means damping."""

    def __init__(self):
        self.q: queue.SimpleQueue = queue.SimpleQueue()  # put() is reentrant: safe from signal handlers
        self._old = None
        if sys.stdin.isatty():
            import termios
            import tty
            self._old = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)  # typeahead from the confirmation must not count as a key
        self.alive = True
        self.hup = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            while True:
                ch = sys.stdin.read(1)
                if not ch:
                    break
                self.q.put(ch)
        except Exception:  # noqa: BLE001
            pass
        self.alive = False
        if not self.hup:
            self.q.put("x")  # the keyboard e-stop is gone (terminal closed): that counts as an operator stop (once)

    def poll(self) -> list[str]:
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out

    def restore(self):
        if self._old is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old)


class DdsLink:
    """rt/lowstate subscriber (always), rt/lowcmd subscriber to see other writers (always), rt/lowcmd publisher ONLY with
    allow_lowcmd. Needs unitree_sdk2py. Never constructed by the tests."""

    def __init__(self, iface: str, allow_lowcmd: bool = False, domain: int = 0, keep_all: bool = False):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        ChannelFactoryInitialize(domain, iface)
        self._lock = threading.Lock()
        self._latest: Sample | None = None
        self.count = 0
        self.keep_all = keep_all
        self.all: list[Sample] = []
        self._own_crc: collections.deque = collections.deque(maxlen=400)
        self._foreign = 0
        self.can_command = False
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_state, 10)
        self._cmd_sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
        self._cmd_sub.Init(self._on_cmd, 10)
        self.keys: KeyReader | None = None  # started after the typed confirmation (it would swallow the typing)
        if allow_lowcmd:
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            from unitree_sdk2py.utils.crc import CRC
            self._default_cmd, self._crc = unitree_hg_msg_dds__LowCmd_, CRC()
            self._pub = ChannelPublisher("rt/lowcmd", LowCmd_)
            self._pub.Init()
            self._msc = MotionSwitcherClient()
            self._msc.SetTimeout(5.0)
            self._msc.Init()
            self.can_command = True

    def now(self) -> float:
        return time.monotonic()

    def sleep_until(self, t: float):
        d = t - time.monotonic()
        if d > 0:
            time.sleep(d)

    def end(self) -> bool:
        return False

    def _on_state(self, msg):
        try:
            s = sample_from_lowstate(msg, time.monotonic())
        except Exception:  # noqa: BLE001 - a bad message must not kill the DDS thread; staleness catches it
            return
        with self._lock:
            self._latest = s
            self.count += 1
            if self.keep_all:
                self.all.append(s)

    def _on_cmd(self, msg):
        with self._lock:
            if int(msg.crc) not in self._own_crc:
                self._foreign += 1

    def latest(self) -> Sample | None:
        with self._lock:
            return self._latest

    def foreign_lowcmd(self) -> int:
        with self._lock:
            return self._foreign

    def poll_keys(self) -> list[str]:
        return self.keys.poll() if self.keys is not None else []

    def vendor_mode(self) -> str:
        _status, result = self._msc.CheckMode()
        return (result or {}).get("name", "")

    def release_vendor_mode(self, tries: int = 5) -> bool:
        for _ in range(tries):
            if not self.vendor_mode():
                return True
            self._msc.ReleaseMode()
            time.sleep(1.0)
        return not self.vendor_mode()

    def publish(self, cmd: Cmd):
        if not self.can_command:
            raise RuntimeError("publish on a read-only link")
        s = self.latest()
        m = self._default_cmd()
        m.mode_pr = 0
        m.mode_machine = int(s.mode_machine) if s is not None else 0
        for i in range(N):
            mc = m.motor_cmd[i]
            mc.mode, mc.q, mc.dq, mc.kp, mc.kd, mc.tau = 1, float(cmd.q[i]), 0.0, float(cmd.kp[i]), float(cmd.kd[i]), 0.0
        m.crc = self._crc.Crc(m)
        with self._lock:
            self._own_crc.append(int(m.crc))
        self._pub.Write(m)

    def close(self):
        if self.keys is not None:
            self.keys.restore()


# ----------------------------------------------------------------------------------------------------------- runner
PHASES = ("PRECHECK", "RAMP", "POLICY", "HOLD_FOR_SONIC", "GATE_OPEN", "POLICY_HOLD", "RELEASED", "DAMP", "ESTOP_HOLD", "FINISHED")


class Runner:
    def __init__(self, lay: Layout, policy, link, live: bool, handover: bool = True, log_path=None, verbose: bool = True,
                 max_seconds: float | None = None, gate_file: str | None = None, ramp_only: bool = False,
                 sonic_log: str | None = None, status_file: str | None = None):
        if live and not getattr(link, "can_command", False):
            raise RuntimeError("live mode needs a link that can command")
        self.lay, self.policy, self.link, self.live, self.handover = lay, policy, link, live, handover
        self.log_path, self.verbose, self.max_seconds = log_path, verbose, max_seconds
        self.ramp_only = ramp_only
        self.gate_file, self.gate_t, self.gate_note_t = gate_file, None, -1e9
        self.sonic_log, self.sonic_loaded, self.sonic_log_check_t = sonic_log, sonic_log is None, -1e9
        self.status_file = status_file
        self.gate_since: float | None = None
        self.gate_failed = False
        self.gate_pending: str | None = None
        self.last_pub_t: float | None = None
        self.status_t = -1e9
        self._log_off, self._log_ino, self._log_buf = None, None, ""
        if sonic_log is not None:  # only lines written AFTER the runner started count (an old 'loaded' line must not open the gate)
            try:
                st = os.stat(sonic_log)
                self._log_off, self._log_ino = st.st_size, st.st_ino
            except OSError:
                self._log_off = 0
        self.obs = ObsBuilder(lay)
        self.done_det = DoneDetector(lay.done)
        self.phase = "PRECHECK"
        self.phase_t0 = None
        self.t_start = None
        self.last_action = np.zeros(lay.n_act)
        self.ema_q: np.ndarray | None = None
        self.start_q: np.ndarray | None = None
        self.last_cmd: Cmd | None = None
        self.prev_tick_t: float | None = None
        self.last_compute = 0.0
        self.last_tick_val: int | None = None
        self.tick_changed_t: float | None = None
        self.has_stood = False
        self.posture = "lying"
        self.foreign0 = 0
        self.fault: str | None = None
        self.events: list[tuple[float, str]] = []
        self.exit_code = 0
        self.counts = {k: 0 for k in CLAMP_KINDS}
        self.log: dict[str, list] = collections.defaultdict(list)
        self.release_t = None
        self.last_good_t = None
        self.done_t = None
        self.last_print = -1e9
        self.foreign_noted = False
        self.quit_from_damp = False
        self.exc_count = 0
        self.b_prev = self.b_edge = False
        self.hold_note_t = -1e9
        self.slow_ticks = 0

    # ------------------------------------------------------------------ helpers
    def say(self, t, msg):
        self.events.append((t, msg))
        self.out(f"[{t - (self.t_start or t):7.2f}s] {self.phase:14s} {msg}")

    def out(self, line):
        """Print, but a lost terminal (EIO after SIGHUP / ssh drop) must never raise into the control loop."""
        if not self.verbose:
            return
        try:
            print(line, flush=True)
        except (OSError, ValueError):
            self.verbose = False

    def set_phase(self, t, ph, why=""):
        if ph != self.phase:
            self.say(t, f"-> {ph} {why}".rstrip())
        self.phase, self.phase_t0 = ph, t
        self.write_status(t)
        self.status_t = t

    def publishing(self) -> bool:
        return self.live and self.phase in ("RAMP", "POLICY", "HOLD_FOR_SONIC", "POLICY_HOLD", "DAMP", "ESTOP_HOLD")

    def write_status(self, t):
        """--status-file: one JSON object, replaced atomically on every phase change (for an orchestrator, PROTOCOL 3.6)."""
        if not self.status_file:
            return
        try:
            tmp = str(self.status_file) + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"t": t, "wall_time": time.time(), "phase": self.phase, "publishing": self.publishing(),
                           "done": self.done_t is not None, "fault": self.fault, "gate_touched": self.gate_t is not None,
                           "gate_failed": self.gate_failed}, f)
            os.replace(tmp, self.status_file)
        except OSError:
            pass

    def send(self, cmd: Cmd):
        self.last_cmd = cmd
        if self.live:
            self.link.publish(cmd)
            self.last_pub_t = self.link.now()

    def precheck(self, s: Sample | None, n_rate: float | None = None, foreign_since: int | None = 0) -> list[str]:
        """Reasons not to start (empty = go). n_rate: lowstate messages per second measured by the caller (None = not checked).
        foreign_since: the link's foreign rt/lowcmd count at the start of the listening window (None = not checked)."""
        lay, sc = self.lay, self.lay.safety
        bad = []
        if s is None:
            return ["no lowstate received"]
        if n_rate is not None and n_rate < 100:
            bad.append(f"lowstate rate {n_rate:.0f}/s < 100/s")
        if s.mode_pr != 0:
            bad.append(f"mode_pr {s.mode_pr} != 0 (ankles not in PR mode)")
        lo, hi = lay.joint_range[:, 0] - sc.joint_margin, lay.joint_range[:, 1] + sc.joint_margin
        out = [f"{MOTOR_JOINTS[i]}={s.q[i]:+.3f}" for i in range(N) if not lo[i] <= s.q[i] <= hi[i]]
        if out:
            bad.append("joints outside range: " + ", ".join(out))
        if s.temp is not None and np.nanmax(s.temp) >= sc.temp_max_c:
            bad.append(f"motor temperature {np.nanmax(s.temp):.0f} C >= {sc.temp_max_c}")
        if s.err is not None and np.any(s.err != 0):
            bad.append(f"motor error bits on motors {list(np.nonzero(s.err)[0])}")
        tilt = tilt_deg(s.quat)
        g = projected_gravity(s.quat)
        if tilt < sc.lying_tilt_deg:
            bad.append(f"not lying (tilt {tilt:.0f} deg < {sc.lying_tilt_deg})")
        elif lay.start_orientation == "supine" and not g[0] < -0.7:
            bad.append(f"not face up (gravity in body x = {g[0]:+.2f}, face up is about -1)")
        elif lay.start_orientation == "prone" and not g[0] > 0.7:
            bad.append(f"not face down (gravity in body x = {g[0]:+.2f}, face down is about +1)")
        if s.buttons & BTN_B:
            bad.append("remote B is held")
        if foreign_since is not None and self.link.foreign_lowcmd() > foreign_since:
            bad.append("another program publishes rt/lowcmd (SONIC deploy?)")
        return bad

    # ------------------------------------------------------------------ watchdog
    def watchdog(self, t: float, s: Sample | None, keys: list[str]) -> str | None:
        lay, sc = self.lay, self.lay.safety
        if self.link.foreign_lowcmd() > self.foreign0:
            if self.live:
                return "foreign_lowcmd"
            if not self.foreign_noted:  # dry run: nothing of ours is sent, so another writer is information, not a conflict
                self.foreign_noted = True
                self.say(t, "another program writes rt/lowcmd (dry run: logged only)")
        if "d" in keys or len(keys) >= 2 or (s is not None and (s.buttons & (BTN_L2 | BTN_B)) == (BTN_L2 | BTN_B)):
            # 'd', two stops within one tick (e.g. a double Ctrl-C), or L2+B: damping
            return "remote_L2B" if ("d" not in keys and len(keys) < 2) else "key_d"
        if keys:
            return "key"
        if s is None or t - s.t > sc.stale_s:
            return "stale_lowstate"
        if self.tick_changed_t is not None and s.tick >= 0 and t - self.tick_changed_t > sc.stale_s:
            return "tick_frozen"
        if self.b_edge:  # rising edge only: one press lasts several ticks and must count once
            return "remote_B"
        if self.prev_tick_t is not None:
            period = t - self.prev_tick_t
            self.slow_ticks = self.slow_ticks + 1 if period > sc.overrun_factor * lay.dt else 0
            if period > (sc.overrun_factor + 1.0) * lay.dt or self.slow_ticks >= 3:  # one hiccup must not drop a half-risen robot
                return "overrun_period"
        if self.last_compute > 2.0 * lay.dt:
            return "overrun_compute"
        if s.mode_pr != 0:
            return "mode_pr"
        lo, hi = lay.joint_range[:, 0] - sc.joint_margin, lay.joint_range[:, 1] + sc.joint_margin
        if np.any(s.q < lo) or np.any(s.q > hi) or not np.isfinite(s.q).all():
            return "joint_range"
        if np.any(np.abs(s.dq) > sc.vel_frac * lay.velocity) or not np.isfinite(s.dq).all():
            return "joint_velocity"
        if s.temp is not None and np.nanmax(s.temp) >= sc.temp_max_c:
            return "motor_temp"
        if s.err is not None and np.any(s.err != 0):
            return "motor_error"
        if self.has_stood and tilt_deg(s.quat) > sc.tilt_limit_deg:
            return "tilt"
        if self.phase == "POLICY" and t - self.phase_t0 > sc.getup_timeout_s:
            return "getup_timeout"
        return None

    # ------------------------------------------------------------------ one control tick
    def tick(self, t: float):
        c0 = time.perf_counter()
        s = self.link.latest()
        keys = self.link.poll_keys()
        b_now = bool(s is not None and s.buttons & BTN_B)
        self.b_edge, self.b_prev = b_now and not self.b_prev, b_now
        if s is not None:
            if self.last_tick_val is None or s.tick != self.last_tick_val:
                self.last_tick_val, self.tick_changed_t = s.tick, t
            if t - s.t <= self.lay.safety.stale_s:
                self.last_good_t = t
        height = feet = tilt = float("nan")
        if s is not None:
            tilt = tilt_deg(s.quat)
            height, feet = estimate_height(s.q, s.quat)
            self.posture = classify_posture(tilt, height, self.lay.safety)
            if self.posture == "standing":
                self.has_stood = True
        q_policy = np.full(N, np.nan)
        action = np.full(self.lay.n_act, np.nan)

        if self.phase == "GATE_OPEN":
            self.gate_open_tick(t, s, keys, height, feet, tilt)
        elif self.phase in ("RAMP", "POLICY", "HOLD_FOR_SONIC", "POLICY_HOLD"):
            reason = self.watchdog(t, s, keys)
            if reason is not None:
                self.estop(t, reason)
            else:
                try:
                    q_policy, action = self.control(t, s, height, feet, tilt)
                except Exception as e:  # noqa: BLE001 - always end in damping
                    self.say(t, f"EXCEPTION {e!r}: damping")
                    self.estop(t, "nonfinite" if isinstance(e, FloatingPointError) else "exception", force_damp=True)
        elif self.phase == "ESTOP_HOLD":
            self.estop_hold(t, s, keys, tilt)
        elif self.phase == "DAMP":
            if self.link.foreign_lowcmd() > self.foreign0:
                self.set_phase(t, "RELEASED", "(another controller writes rt/lowcmd: stopped damping)")
                self.release_t = t
            elif "q" in keys:
                self.quit_from_damp = True
                self.set_phase(t, "FINISHED", "(operator quit; damping continues 1 s, then the runner exits)")
            else:
                self.send(Cmd.damping(s.q if s is not None else None))
        elif self.phase == "RELEASED":
            if keys:
                self.set_phase(t, "FINISHED", "(operator ended the post-release log)")
            elif t - self.release_t > self.lay.handover.post_log_s:
                self.set_phase(t, "FINISHED", "(post-release log complete)")
        if self.status_file and t - self.status_t >= 1.0:  # heartbeat: a stale wall_time means the runner is gone
            self.status_t = t
            self.write_status(t)
        self.prev_tick_t = t
        self.last_compute = time.perf_counter() - c0
        self.record(t, s, height, feet, tilt, q_policy, action)
        if self.verbose and t - self.last_print >= 1.0 and s is not None:
            self.last_print = t
            self.out(f"[{t - self.t_start:7.2f}s] {self.phase:14s} tilt {tilt:5.1f} deg  height {height:5.3f} m  posture {self.posture:8s} "
                  f"clamps {self.counts}  compute {self.last_compute * 1e3:4.1f} ms")

    def policy_step(self, s: Sample) -> tuple[np.ndarray, np.ndarray]:
        lay = self.lay
        o = self.obs.build(s, self.last_action)
        a = np.asarray(self.policy(o), float).reshape(-1)
        if a.shape != (lay.n_act,) or not np.isfinite(a).all():
            raise FloatingPointError("policy output non-finite or wrong shape")
        ac = np.clip(a, -lay.action_clip, lay.action_clip)
        self.counts["action_clip"] += int(np.sum(ac != a))
        pj = lay.policy_joints
        des = lay.default.copy()
        des[pj] = lay.default[pj] + lay.action_scale * ac
        if self.ema_q is None:
            self.ema_q = s.q.copy()
        lo, hi = lay.joint_range[:, 0] + lay.safety.target_margin, lay.joint_range[:, 1] - lay.safety.target_margin
        self.ema_q[pj] = np.clip(self.ema_q[pj] + lay.action_ema * (des[pj] - self.ema_q[pj]), lo[pj], hi[pj])
        q = des.copy()
        q[pj] = self.ema_q[pj]
        return q, ac

    def control(self, t, s, height, feet, tilt):
        lay = self.lay
        prev = self.last_cmd.q if self.last_cmd is not None else None
        q_pol, act = np.full(N, np.nan), np.full(lay.n_act, np.nan)
        if self.phase == "RAMP":
            r = min(1.0, (t - self.phase_t0) / lay.ramp_s)
            kp, kd = r * lay.kp, (1 - r) * DAMPING_KD + r * lay.kd
            q = limit_command(lay, self.start_q, kp, kd, s, prev, self.counts)
            self.send(Cmd(q, kp, kd))
            if r >= 1.0 and self.ramp_only:
                self.estop(t, "ramp_only")
            elif r >= 1.0:
                self.set_phase(t, "POLICY", "(gains at full; policy starts)")
                self.ema_q = None  # the EMA starts from the measured pose, as in training
            return q_pol, act
        # POLICY, HOLD_FOR_SONIC, GATE_OPEN, POLICY_HOLD: the get-up policy runs (it is the only thing that balances the robot)
        q_pol, act = self.policy_step(s)
        self.last_action = act
        if self.phase == "HOLD_FOR_SONIC" and self.maybe_open_gate(t, s, height, tilt):
            return q_pol, act                      # gate opened: nothing is sent from now on unless SONIC fails to start
        q = limit_command(lay, q_pol, lay.kp, lay.kd, s, prev, self.counts)
        self.send(Cmd(q, lay.kp.copy(), lay.kd.copy()))
        if self.phase == "POLICY":
            legs = np.r_[0:15]
            if self.done_det.update(t, height, feet, tilt, s.gyro, s.dq[legs]):
                self.done_t = t
                self.say(t, f"DONE: standing (height {height:.3f} m, tilt {tilt:.1f} deg)")
                if self.handover:
                    self.set_phase(t, "HOLD_FOR_SONIC", "(the policy keeps balancing until SONIC's first rt/lowcmd)")
                else:
                    self.estop(t, "done_no_handover")
        return q_pol, act

    def gate_check(self, t, s, height, tilt) -> bool:
        """PROTOCOL.md section 2 'get-up finished', held continuously for gate_hold_s."""
        ho = self.lay.handover
        good = (tilt <= ho.gate_tilt_deg and float(np.linalg.norm(s.gyro)) <= ho.gate_gyro_rad_s
                and float(np.max(np.abs(s.dq))) <= ho.gate_dq_rad_s and height >= ho.gate_height_m
                and float(np.max(np.abs(s.q[:12] - SONIC_DEFAULT[:12]))) <= ho.gate_leg_err_rad)
        if not good:
            self.gate_since = None
            return False
        if self.gate_since is None:
            self.gate_since = t
        return t - self.gate_since >= ho.gate_hold_s - 1e-9

    def sonic_ready(self, t) -> bool:
        """--sonic-log: a '[start-gate] loaded' line written AFTER the runner started (reads only new bytes, once a second;
        a truncated or replaced file is read from the start)."""
        if self.sonic_loaded:
            return True
        if t - self.sonic_log_check_t < 1.0:
            return False
        self.sonic_log_check_t = t
        try:
            st = os.stat(self.sonic_log)
            if st.st_ino != self._log_ino or st.st_size < (self._log_off or 0):
                self._log_off, self._log_ino, self._log_buf = 0, st.st_ino, ""
            with open(self.sonic_log, "rb") as f:
                f.seek(self._log_off or 0)
                new = f.read(1 << 20)
            self._log_off = (self._log_off or 0) + len(new)
            self._log_buf = (self._log_buf + new.decode(errors="replace"))[-4096:]
            self.sonic_loaded = "[start-gate] loaded" in self._log_buf
        except OSError:
            pass
        return self.sonic_loaded

    def maybe_open_gate(self, t, s, height, tilt) -> bool:
        """HOLD_FOR_SONIC, live, gate file given: when the gate check holds and SONIC is loaded, STOP publishing (this tick
        sends nothing), touch the gate and go to GATE_OPEN. Returns True when the gate was opened this tick."""
        if not (self.gate_file and self.live) or self.gate_t is not None:
            if self.gate_failed and t - max(self.phase_t0, self.gate_note_t) > 5.0:
                self.gate_note_t = t
                self.say(t, "SONIC did not take over after the gate; the get-up policy keeps balancing. Check the deploy.")
            return False
        if not self.gate_check(t, s, height, tilt):
            return False
        if not self.sonic_ready(t):
            if t - self.gate_note_t > 5.0:
                self.gate_note_t = t
                self.say(t, f"robot ready, but {self.sonic_log} has no '[start-gate] loaded' line yet: gate not touched")
            return False
        self.gate_t = t
        self.set_phase(t, "GATE_OPEN", "(stopped publishing; touching the SONIC start gate)")
        try:
            Path(self.gate_file).touch()
        except OSError as e:
            self.gate_failed = True
            self.set_phase(t, "HOLD_FOR_SONIC", f"(could not touch the gate: {e!r}; the policy keeps balancing)")
            return False  # this tick still sends the policy command
        self.say(t, f"touched {self.gate_file}; SONIC's first rt/lowcmd must follow (silence limit "
                    f"{self.lay.handover.sonic_wait_s} s from our last command)")
        return True

    def gate_open_tick(self, t, s, keys, height, feet, tilt):
        """GATE_OPEN: send NOTHING (SONIC is starting; never two writers). SONIC's first rt/lowcmd -> RELEASED. Any other fault
        or key is only recorded; if SONIC has not written when the silence limit is reached, the policy takes back over and
        the recorded fault then acts as usual."""
        reason = self.watchdog(t, s, keys)
        if reason == "foreign_lowcmd":
            self.estop(t, reason)
            return
        if reason is not None and self.gate_pending is None:
            self.gate_pending = reason
            self.say(t, f"{reason} during the gate window: held back (SONIC is starting); acts if SONIC does not take over")
        fresh = s is not None and t - s.t <= self.lay.safety.stale_s
        if self.last_pub_t is not None and self.link.now() - self.last_pub_t < self.lay.handover.sonic_wait_s - 1e-9:
            if fresh:
                try:
                    _q, self.last_action = self.policy_step(s)  # keep the policy's history current; nothing is sent
                except Exception:  # noqa: BLE001 - a bad output here is acted on when the window closes
                    self.gate_pending = self.gate_pending or "nonfinite"
            return
        self.gate_failed = True
        self.set_phase(t, "HOLD_FOR_SONIC", "(NO rt/lowcmd from SONIC within the silence limit: the get-up policy takes back over)")
        if self.gate_pending is not None:
            pending, self.gate_pending = self.gate_pending, None
            self.estop(t, pending)
            return
        try:
            self.control(t, s, height, feet, tilt)
        except Exception as e:  # noqa: BLE001
            self.estop(t, "exception", force_damp=True)
            self.say(t, f"EXCEPTION {e!r}")

    def estop(self, t, reason, force_damp=False):
        self.fault = self.fault or reason
        action = "damp" if force_damp else decide_estop(reason, self.posture, self.phase)
        if reason == "foreign_lowcmd":
            ok = self.phase in ("HOLD_FOR_SONIC", "GATE_OPEN", "POLICY_HOLD")
            self.release_t = t
            if ok and self.fault == "foreign_lowcmd":
                self.fault = None  # cleared before set_phase writes the status file
            self.set_phase(t, "RELEASED", "(SONIC took over: stopped publishing)" if ok else
                           "(ANOTHER CONTROLLER WRITES rt/lowcmd before done: stopped publishing, not fighting it)")
            if ok and self.fault == "foreign_lowcmd":
                self.fault = None
            self.exit_code = 0 if ok else 4  # a hand-over after an operator stop is still a hand-over (the stop is in the events)
            return
        if reason not in ("done_no_handover", "ramp_only"):
            self.exit_code = 2
            if self.gate_t is not None:
                self.say(t, "WARNING: the SONIC start gate was already touched: SONIC WILL START. Stop the SONIC deploy if needed.")
        else:
            self.fault = None if self.fault == reason else self.fault
            self.say(t, f"planned stop: {reason}")
        if action == "policy_hold":
            self.set_phase(t, "POLICY_HOLD", f"({reason}; robot standing: the policy keeps balancing, no hand-over; "
                                             "any key, 'd' or L2+B = damping)")
        elif action == "hold" and self.last_cmd is not None:
            self.set_phase(t, "ESTOP_HOLD", f"({reason}; robot {self.posture}: freezing the last command; 'd' or L2+B = damping)")
            self.send(self.last_cmd)
        else:
            self.set_phase(t, "DAMP", f"({reason}; robot {self.posture}: damping kp 0 kd {DAMPING_KD:g}; 'q' quits)")
            s = self.link.latest()
            self.send(Cmd.damping(s.q if s is not None else None))

    def estop_hold(self, t, s, keys, tilt):
        sc = self.lay.safety
        if self.link.foreign_lowcmd() > self.foreign0:
            self.release_t = t
            self.set_phase(t, "RELEASED", "(another controller writes rt/lowcmd: stopped holding)")
            return
        why = None
        if keys or (s is not None and s.buttons & BTN_B):  # any key, remote B or L2+B
            why = "damping requested"
        elif self.last_good_t is None or t - self.last_good_t > sc.stale_hold_max_s:
            why = f"no lowstate for {sc.stale_hold_max_s} s"
        elif s is not None and t - s.t <= sc.stale_s:
            lo, hi = self.lay.joint_range[:, 0] - sc.joint_margin, self.lay.joint_range[:, 1] + sc.joint_margin
            if self.has_stood and tilt > sc.tilt_limit_deg:  # as in the watchdog: tilt counts only once it has stood
                why = f"tilt {tilt:.0f} deg"
            elif np.any(s.q < lo) or np.any(s.q > hi):
                why = "joint out of range"
        if why:
            self.set_phase(t, "DAMP", f"(from hold: {why})")
            self.send(Cmd.damping(s.q if s is not None else None))
        else:
            self.send(self.last_cmd)

    # ------------------------------------------------------------------ log
    def record(self, t, s, height, feet, tilt, q_policy, action):
        L = self.log
        L["t"].append(t)
        L["phase"].append(PHASES.index(self.phase))
        nan29 = np.full(N, np.nan)
        L["q"].append(s.q if s is not None else nan29)
        L["dq"].append(s.dq if s is not None else nan29)
        L["tau"].append(s.tau if s is not None else nan29)
        L["quat"].append(s.quat if s is not None else np.full(4, np.nan))
        L["gyro"].append(s.gyro if s is not None else np.full(3, np.nan))
        L["acc"].append(s.acc if s is not None else np.full(3, np.nan))
        L["tick"].append(s.tick if s is not None else -1)
        L["sample_age"].append(t - s.t if s is not None else np.nan)
        L["temp"].append(s.temp if (s is not None and s.temp is not None) else nan29)
        L["buttons"].append(s.buttons if s is not None else 0)
        L["height"].append(height)
        L["feet_diff"].append(feet)
        L["tilt"].append(tilt)
        L["q_policy"].append(q_policy)
        L["action"].append(action)
        c = self.last_cmd
        sent = self.live and c is not None and self.phase not in ("RELEASED", "FINISHED", "PRECHECK")
        L["q_cmd"].append(c.q if c is not None else nan29)
        L["kp_cmd"].append(c.kp if c is not None else nan29)
        L["kd_cmd"].append(c.kd if c is not None else nan29)
        L["sent"].append(bool(sent))
        L["tau_pred"].append(c.kp * (c.q - s.q) - c.kd * s.dq if (c is not None and s is not None) else nan29)
        L["compute_ms"].append(self.last_compute * 1e3)
        L["foreign_lowcmd"].append(self.link.foreign_lowcmd())

    def save_log(self):
        if not self.log_path:
            return
        arrs = {k: np.asarray(v) for k, v in self.log.items()}
        meta = {"layout": self.lay.name, "live": self.live, "phases": PHASES, "events": self.events, "fault": self.fault,
                "exit_code": self.exit_code, "clamps": self.counts, "done_t": self.done_t}
        tmp = str(self.log_path) + ".tmp.npz"
        np.savez_compressed(tmp, **arrs, meta=json.dumps(meta, default=str))
        os.replace(tmp, self.log_path)

    # ------------------------------------------------------------------ main loop
    def start(self, t):
        s = self.link.latest()
        self.t_start = t
        self.start_q = s.q.copy()
        self.foreign0 = self.link.foreign_lowcmd()
        self.set_phase(t, "RAMP", f"({'LIVE' if self.live else 'DRY RUN: nothing is sent'}; gains ramp {self.lay.ramp_s} s)")

    def on_loop_exception(self, t, e) -> None:
        """An exception outside the policy step: go to DAMP (and keep sending it in the normal loop) unless SONIC already writes."""
        self.exc_count += 1
        self.exit_code = 3
        self.fault = self.fault or "exception"
        self.say(t, f"EXCEPTION in the loop: {e!r}")
        if not self.live or self.phase in ("RELEASED", "FINISHED", "PRECHECK"):
            return
        if self.link.foreign_lowcmd() > self.foreign0:
            self.release_t = t
            self.set_phase(t, "RELEASED", "(exception, but SONIC writes rt/lowcmd: not sending damping into its stream)")
            return
        if self.phase != "DAMP":
            self.set_phase(t, "DAMP", "(exception: damping kp 0 kd 8; 'q' quits)")
        s = self.link.latest()
        try:
            self.link.publish(Cmd.damping(s.q if s is not None else None))
        except Exception:  # noqa: BLE001 - the next tick tries again
            pass

    def run(self) -> int:
        dt = self.lay.dt
        t = self.link.now()
        if self.t_start is None:
            self.start(t)
        next_t = t
        while self.phase != "FINISHED" and not self.link.end():
            t = self.link.now()
            try:
                if self.max_seconds is not None and t - self.t_start > self.max_seconds \
                        and (not self.live or self.phase not in ("DAMP", "ESTOP_HOLD", "POLICY_HOLD")):  # live: never end these by time
                    if self.live and self.phase != "RELEASED":
                        self.estop(t, "time_limit")
                    else:
                        self.set_phase(t, "FINISHED", "(time limit)")
                        break
                self.tick(t)  # the log stays in memory until the end: a compressed save takes tens of ms (review finding)
                if self.phase in ("POLICY_HOLD", "HOLD_FOR_SONIC") and t - max(self.phase_t0, self.hold_note_t) > 30.0:
                    self.hold_note_t = t
                    self.say(t, "still holding: the policy balances the robot; start SONIC, or any key / 'd' for damping")
                self.exc_count = 0
            except Exception as e:  # noqa: BLE001
                self.on_loop_exception(t, e)
                if self.exc_count >= 50:  # 1 s of failing ticks: give up (the motors keep the last command: damping)
                    self.save_log()
                    raise
            next_t += dt
            if self.link.now() - next_t > dt:  # behind: do not burst; the overrun check reports it
                next_t = self.link.now()
            self.link.sleep_until(next_t)
        if self.live and self.quit_from_damp:  # 'q': damping for 1 s more, so the last command the motors saw is surely damping
            for _ in range(int(round(1.0 / dt))):
                if self.link.foreign_lowcmd() > self.foreign0:
                    break  # SONIC writes: never fight it
                s = self.link.latest()
                self.link.publish(Cmd.damping(s.q if s is not None else None))
                self.link.sleep_until(self.link.now() + dt)
        self.save_log()
        return self.exit_code


# ----------------------------------------------------------------------------------------------------------- CLI
def summarize_log(path) -> str:
    """Plain-text summary of a runner log: what happened, when, and the numbers to look at after an attempt."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    t = z["t"] - z["t"][0]
    out = [f"log {path}: layout {meta['layout']}, live {meta['live']}, exit {meta['exit_code']}, fault {meta['fault']}, "
           f"{len(t)} ticks over {t[-1]:.1f} s"]
    for te, msg in meta["events"]:
        out.append(f"  {te - z['t'][0]:7.2f} s  {msg}")
    ph = z["phase"]
    for k, name in enumerate(meta["phases"]):
        m = ph == k
        if m.any():
            out.append(f"  phase {name:14s} {m.sum() / max(1, len(t)) * t[-1]:6.2f} s")
    tilt, h = z["tilt"], z["height"]
    out.append(f"  tilt start {tilt[0]:.0f} deg, end {tilt[-1]:.0f} deg; height start {h[0]:.3f} m, max {np.nanmax(h):.3f} m, "
               f"end {h[-1]:.3f} m")
    tp = np.abs(z["tau_pred"]) * z["sent"][:, None]
    worst = np.argsort(-np.nanmax(tp, axis=0))[:5]
    out.append("  largest predicted torques (Nm, sent ticks): " + ", ".join(
        f"{MOTOR_JOINTS[i]} {np.nanmax(tp[:, i]):.0f}/{EFFORT[i]:.0f}" for i in worst))
    out.append(f"  max |dq| {np.nanmax(np.abs(z['dq'])):.1f} rad/s; max motor temp {np.nanmax(z['temp']):.0f} C; "
               f"max sample age {np.nanmax(z['sample_age']) * 1e3:.0f} ms; compute max {np.nanmax(z['compute_ms']):.1f} ms")
    out.append(f"  clamps (joint-ticks): {meta['clamps']}; other rt/lowcmd messages: {int(z['foreign_lowcmd'][-1])}")
    return "\n".join(out)


def _load_policy(lay: Layout):
    if lay.policy_path is None:
        raise LayoutError("layout has no policy")
    pol = OnnxPolicy(lay.policy_path, lay.obs_dim(), lay.n_act, lay.onnx_input)
    tm = time_policy(pol, lay.obs_dim())
    print(f"policy {lay.policy_path}: obs {lay.obs_dim()}, actions {lay.n_act}, inference median {tm['median_ms']:.2f} ms, "
          f"p99 {tm['p99_ms']:.2f} ms")
    if tm["p99_ms"] > 0.3 * lay.dt * 1e3:
        raise LayoutError(f"inference p99 {tm['p99_ms']:.2f} ms > 30% of the {lay.dt * 1e3:.0f} ms tick")
    return pol


def _wait_state(link, seconds=1.0):
    c0 = link.count
    time.sleep(seconds)
    return link.latest(), (link.count - c0) / seconds


def make_signal_handlers(r: "Runner", keys: KeyReader) -> dict:
    """Handlers only put into a SimpleQueue (reentrant) or set a flag; the control loop does the rest."""
    def on_sigint(_sig, _frm):  # first: stop; in a hold or in damping: damping / quit
        if r.phase == "DAMP":
            keys.q.put("q")
        else:
            keys.q.put("d" if r.phase in ("ESTOP_HOLD", "POLICY_HOLD") else "x")

    def on_sigterm(_sig, _frm):  # kill: damping, and quit (with 1 s more damping) if already damping
        keys.q.put("q" if r.phase == "DAMP" else "d")

    def on_sighup(_sig, _frm):   # terminal lost: one operator stop, the runner keeps running
        if not keys.hup:
            keys.hup = True
            keys.q.put("x")
    return {signal.SIGINT: on_sigint, signal.SIGTERM: on_sigterm, signal.SIGHUP: on_sighup}


def install_signal_handlers(r, keys):
    for sig, h in make_signal_handlers(r, keys).items():
        signal.signal(sig, h)


def sonic_running() -> bool | None:
    import subprocess
    r = subprocess.run(["pgrep", "-af", "g1_deploy|gear_sonic"], capture_output=True, text=True)
    if r.returncode not in (0, 1):
        return None
    return any("getup_runner" not in ln and "pgrep" not in ln for ln in r.stdout.splitlines())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["check", "dry-run", "record", "replay", "run", "summary"])
    ap.add_argument("--layout")
    ap.add_argument("--iface")
    ap.add_argument("--replay")
    ap.add_argument("--keys", default="", help="replay: scheduled key presses, e.g. '3.0:x,5.0:d' (seconds after the file start)")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--out", help="record: output npz")
    ap.add_argument("--log", help="npz log path (default: getup_<mode>_<time>.npz)")
    ap.add_argument("--allow-lowcmd", action="store_true")
    ap.add_argument("--ramp-only", action="store_true", help="run: ramp the gains on the lying robot, then freeze (no policy); 'd' ends")
    ap.add_argument("--no-handover", action="store_true", help="at done: the policy keeps balancing, no hand-over (S3)")
    ap.add_argument("--sonic-gate-file", help="run: touch this file when the default-pose hold is steady (SONIC deploy with "
                    "agent 2's start-gate patch, SONIC_START_GATE_FILE); omit = the operator starts SONIC by hand")
    ap.add_argument("--sonic-log", help="run: the SONIC deploy's output file; the gate is touched only after its '[start-gate] loaded' line")
    ap.add_argument("--status-file", help="JSON status (phase, publishing, done, fault) rewritten on every phase change")
    ap.add_argument("--force-precheck", action="store_true", help="dry-run only: run even if the precheck fails (it always reports)")
    a = ap.parse_args(argv)
    log = a.log or f"getup_{a.mode}_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    if a.mode == "summary":
        if not a.log:
            ap.error("summary needs --log")
        print(summarize_log(a.log))
        return 0

    if a.mode == "record":
        if not (a.iface and a.out):
            ap.error("record needs --iface and --out")
        link = DdsLink(a.iface, allow_lowcmd=False, keep_all=True)
        time.sleep(a.seconds or 10.0)
        with link._lock:
            ss = list(link.all)
        link.close()
        if not ss:
            print("no lowstate received")
            return 1
        np.savez_compressed(a.out, t=np.array([x.t for x in ss]), q=np.array([x.q for x in ss]), dq=np.array([x.dq for x in ss]),
                            tau=np.array([x.tau for x in ss]), quat=np.array([x.quat for x in ss]), gyro=np.array([x.gyro for x in ss]),
                            acc=np.array([x.acc for x in ss]), tick=np.array([x.tick for x in ss]),
                            temp=np.array([x.temp for x in ss]), err=np.array([x.err for x in ss]),
                            mode_pr=np.array([x.mode_pr for x in ss]), buttons=np.array([x.buttons for x in ss]))
        print(f"saved {len(ss)} samples to {a.out}; foreign rt/lowcmd messages seen: {link.foreign_lowcmd()}")
        return 0

    if not a.layout:
        ap.error("--layout is required")
    lay = load_layout(a.layout)
    print(f"layout {lay.name}: {lay.n_act} policy joints, {N - lay.n_act} fixed, {lay.control_hz:g} Hz, obs {lay.obs_dim()}")
    if a.mode == "check":
        _load_policy(lay)
        return 0
    pol = _load_policy(lay)

    if a.mode == "replay":
        keys = []
        for item in filter(None, a.keys.split(",")):
            ts, k = item.split(":")
            keys.append((float(ts), k))
        link = ReplayLink(a.replay, keys=None, can_command=True)
        t0 = link.t[0]
        link.keys = sorted((t0 + ts, k) for ts, k in keys)
        r = Runner(lay, pol, link, live=True, handover=not a.no_handover, log_path=log, max_seconds=a.seconds)
        bad = r.precheck(link.latest(), foreign_since=0)
        if bad:
            print("precheck (replay, reported only):", "; ".join(bad))
        code = r.run()
        print(f"replay finished: phase {r.phase}, fault {r.fault}, exit {code}, commands {len(link.published)}, log {log}")
        return code

    if not a.iface:
        ap.error("--iface is required")
    live = a.mode == "run"
    if live and not a.allow_lowcmd:
        ap.error("run needs --allow-lowcmd")
    if live and a.sonic_gate_file and os.path.exists(a.sonic_gate_file):
        print(f"REFUSED: the SONIC gate file {a.sonic_gate_file} already exists; delete it (a stale gate could start SONIC early).")
        return 1
    if live and not sys.stdin.isatty():
        print("REFUSED: run needs a terminal on stdin (the keyboard is the operator's e-stop). Use tmux, not nohup.")
        return 1
    if live and a.sonic_gate_file:
        if not a.sonic_log:
            print("REFUSED: --sonic-gate-file needs --sonic-log (the gate may only be touched after the deploy's 'loaded' line).")
            return 1
        gdir = os.path.dirname(os.path.abspath(a.sonic_gate_file))
        if not (os.path.isdir(gdir) and os.access(gdir, os.W_OK)):
            print(f"REFUSED: cannot write the gate file's folder {gdir}.")
            return 1
        if sonic_running() is not True:
            print("REFUSED: --sonic-gate-file: no SONIC deploy is running on this machine (start it, gated, first; PROTOCOL.md 1).")
            return 1
    elif live and sonic_running() is not False:
        print("REFUSED: a SONIC deploy appears to run on this machine (or pgrep failed). Stop it first.")
        return 1
    link = DdsLink(a.iface, allow_lowcmd=live)
    try:
        f0 = link.foreign_lowcmd()
        time.sleep(0.2)
        s0 = link.latest()
        s, rate = _wait_state(link)
        r = Runner(lay, pol, link, live=live, handover=not a.no_handover, log_path=log, max_seconds=a.seconds or (None if live else 20.0),
                   gate_file=a.sonic_gate_file, ramp_only=a.ramp_only, sonic_log=a.sonic_log, status_file=a.status_file)
        vmode = link.vendor_mode() if live else None
        # Before the release the vendor service may own rt/lowcmd itself: only count other writers once it is released.
        bad = r.precheck(s, rate, foreign_since=(f0 if live and not vmode else None))
        if s0 is not None and s is not None and s.tick >= 0 and s.tick == s0.tick:
            bad.append(f"lowstate tick does not advance ({s.tick}): the stale-tick watchdog would stop the run at once")
        print(f"lowstate {rate:.0f}/s; other rt/lowcmd messages in 1 s: {link.foreign_lowcmd() - f0}" + (f"; vendor mode '{vmode}'" if vmode else ""))
        if s is not None:
            h, fd = estimate_height(s.q, s.quat)
            print(f"tilt {tilt_deg(s.quat):.1f} deg, gravity in body {np.round(projected_gravity(s.quat), 2)}, FK pelvis height {h:.3f} m, "
                  f"feet diff {fd:.3f} m, max motor temp {np.nanmax(s.temp) if s.temp is not None else float('nan'):.0f} C")
        if bad:
            print("PRECHECK FAILED:\n  " + "\n  ".join(bad))
            if live or not a.force_precheck:
                return 1
        if live:
            if vmode:
                print(f"vendor motion mode '{vmode}' is active; it will be released (the robot must be lying on the floor).")
            try:
                typed = input("Robot lying face up on a hard floor, 2 m clear, catch person ready, remote in hand. Type getup to start: ").strip()
            except EOFError:
                typed = ""
            if typed != "getup":
                print("not confirmed; nothing sent")
                return 1
            if vmode and not link.release_vendor_mode():
                print("REFUSED: the vendor mode did not release; nothing sent")
                return 1
            f1 = link.foreign_lowcmd()
            s, rate = _wait_state(link, 0.5)
            bad = r.precheck(s, rate, foreign_since=f1)
            if bad:
                print("PRECHECK FAILED after release (nothing sent):\n  " + "\n  ".join(bad))
                return 1
        link.keys = KeyReader()

        install_signal_handlers(r, link.keys)
        if a.sonic_gate_file:
            print(f"SONIC start gate: {a.sonic_gate_file} will be touched once the robot stands steadily after done.")
        print("Any key = stop (lying/half-risen: damping; standing: policy keeps balancing, next key damps); 'd' = damping now; "
              "'q' quits from damping.")
        try:
            code = r.run()
        except BaseException as e:  # noqa: BLE001 - run() has already sent damping and saved the log
            print(f"ABORTED by {e!r}; log {log}")
            return 3
        print(f"finished: phase {r.phase}, fault {r.fault}, exit {code}, log {log}")
        return code
    finally:
        link.close()


if __name__ == "__main__":
    sys.exit(main())
