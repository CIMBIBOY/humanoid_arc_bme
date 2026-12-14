"""NVIDIA Decoupled WBC (GR00T-WholeBodyControl `decoupled_wbc`, gear_wbc version) as the simulated G1's controller: a SECOND selectable
whole-body controller next to the real SONIC deploy (isaac/sonic.py) and the AGILE stand-in (isaac/standin.py). SIMULATION ONLY.

What it is (ported from decoupled_wbc/control/policy/g1_gear_wbc_policy.py + g1_decoupled_whole_body_policy.py, with the deploy settings of
control/main/teleop/configs/g1_29dof_gear_wbc.yaml; same port as scratch_exp/x4/wbc_mj.py, which walks in NVIDIA's MuJoCo model):
  * lower body (12 legs + 3 waist = 15 motors): an RL policy, GR00T-WholeBodyControl-Balance.onnx when |(vx, vy, wz)| < 0.05, else
    GR00T-WholeBodyControl-Walk.onnx (configs.py:80; the yaml's ft92/ft109 names do not exist). Observation 86 values per frame, 6 frames
    oldest first, zero padded at the start: cmd*(2, 2, 0.5) | height_cmd | torso rpy_cmd (3) | gyro*0.5 | gravity in the pelvis frame |
    (q29 - defaults, waist/arms default 0) | dq29*0.05 | last action (15). Target = action*0.25 + default_angles. Run with onnxruntime (CPU).
  * upper body: the commanded arm joints go STRAIGHT to the arm motors (no policy in between). The commanded waist (yaw, roll, pitch) enters
    as the torso orientation command rpy_cmd (FK of the commanded waist: R = Rz(yaw) Rx(roll) Ry(pitch), the G1 waist chain has no rotation
    offsets), the waist motors themselves follow the policy - NVIDIA's `enable_waist` path; with no waist command rpy_cmd = 0 (their default).
  * gains: MOTOR_KP / MOTOR_KD of g1_29dof_gear_wbc.yaml for all 29 motors (legs 150/150/150/200/40/40, waist 250, shoulders 100/100/40,
    elbow 40, wrists 20); effort limits are the asset's (Unitree USD, same values as motor_effort_limit_list).
  * optional arm gravity compensation (decoupled_wbc `enable_gravity_compensation`, joints "arms", off by default there and here): tau_g of
    the 14 arm joints added as feed-forward torque. NVIDIA computes it with pinocchio RNEA (v = a = 0) on its URDF; pinocchio is not in Isaac's
    python, so here it is PhysX's own generalized gravity force of the articulation at the measured configuration (Articulation
    .get_generalized_gravity_forces): a PERFECT mass model, i.e. optimistic against a real robot with a payload or a model error.
    HUMANOID_ARC_WBC_GCOMP=1 turns it on (or WbcDeploy(gravity_comp=True)).

Interface: the same one DeployStandIn offers the simulator (lockstep: `step(LowState, SimState, now) -> LowCmd | None`, `on_message(raw, now)`,
`restart()`, `status()`, `running`), and it reads the SAME planner / command messages the stack sends to SONIC (groot_controller.py):
  * planner `movement` (unit vector, heading-reference frame) x `speed` (m/s; -1 = mode default) -> body-frame (vx, vy); `facing` -> a heading
    loop on the IMU yaw (wz = 2 x heading error, capped), as SONIC's planner turns toward `facing`; mode 0 = IDLE = zero velocity = Balance.
  * `height` (-1 = off) -> base height command, clipped to 0.55-0.78 m (measured range in MuJoCo); squat modes 4-6 = standing, height only.
  * optional `upper_body_position` (17: waist, left arm, right arm = UPPER_BODY_JOINTS order, NO reorder) and `left/right_hand_joints`.
    Cleared after 1 s of silence; then the arms ramp (<= 1 rad/s) back to the rest pose (SONIC's default arm pose, so the skills plan from
    the same rest pose under every controller), the hands hold where they are.
  * waist integrator (ours, default on, HUMANOID_ARC_WBC_WAIST_I=0 off): see WAIST_KI below.
  * a planner message is used once; none for 1 s -> IDLE (zmq_manager PLANNER_TIMEOUT semantics, the stack's HOLD/STOP rely on IDLE).
  * `command` stop = 1: the control loop exits for good (no more rt/lowcmd -> the simulated motors go passive), as the stand-in / deploy.
What it is NOT: NVIDIA's own process (no DDS, no interpolation policy, no keyboard/PICO teleop); the nav command is applied as sent (the stack
already ramps it). No privileged input: unlike the stand-in it does not read the sim-only base velocity.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

from humanoid_arc_bme.isaac.lowlevel import LowCmd, LowState, SimState
from humanoid_arc_bme.onboard.g1_layout import UPPER_BODY_MOTOR_OFFSET

WBC_DIR = Path(os.environ.get("HUMANOID_ARC_WBC_DIR", "~/GR00T-WholeBodyControl/decoupled_wbc")).expanduser()   # NVIDIA GR00T-WholeBodyControl checkout
ORT_PATH = os.environ.get("HUMANOID_ARC_ORT_PATH", "")   # optional: a dir holding ONLY the onnxruntime package (for a python without it)
POLICY_FILES = ("sim2mujoco/resources/robots/g1/policy/GR00T-WholeBodyControl-Balance.onnx",
                "sim2mujoco/resources/robots/g1/policy/GR00T-WholeBodyControl-Walk.onnx")

# g1_29dof_gear_wbc.yaml MOTOR_KP / MOTOR_KD (motor order = onboard.g1_layout.MOTOR_JOINTS: legs L, R, waist, left arm, right arm)
MOTOR_KP = np.array([150, 150, 150, 200, 40, 40, 150, 150, 150, 200, 40, 40, 250, 250, 250,
                     100, 100, 40, 40, 20, 20, 20, 100, 100, 40, 40, 20, 20, 20], float)
MOTOR_KD = np.array([2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2, 5, 5, 5,
                     5, 5, 2, 2, 2, 2, 2, 5, 5, 2, 2, 2, 2, 2], float)
# motor_effort_limit_list (body part; the list interleaves 7 hand values after each arm)
EFFORT = np.array([88, 88, 88, 139, 50, 50, 88, 88, 88, 139, 50, 50, 88, 50, 50,
                   25, 25, 25, 25, 25, 5, 5, 25, 25, 25, 25, 25, 5, 5], float)
# sim2mujoco/resources/robots/g1/g1_gear_wbc.yaml
DEFAULT15 = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0, 0.0, 0.0, 0.0])
DEFAULT29 = np.concatenate([DEFAULT15, np.zeros(14)])          # the observation's q offset (defaults padded with 0)
CMD_SCALE = np.array([2.0, 2.0, 0.5])
HEIGHT_DEFAULT, HEIGHT_RANGE = 0.74, (0.55, 0.78)
ACTION_SCALE, HISTORY, OBS_DIM = 0.25, 6, 86
# rest pose of the arms when nothing commands them: SONIC's default arm pose (gear_sonic_deploy policy_parameters.hpp), see the docstring
REST_ARMS = np.array([0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0])
START_POSE = np.concatenate([DEFAULT15, REST_ARMS])            # Bench teleports the robot into this stance
PLANNER_TIMEOUT_S = UPPER_BODY_TIMEOUT_S = 1.0
MODE_IDLE, SQUAT_MODES = 0, (4, 5, 6)
MODE_DEFAULT_SPEED = {1: 0.4, 2: 0.8}                         # same guess as the stand-in (the planner's defaults are undocumented)
MAX_SPEED = 1.0                                               # tested 0.1-1.0 m/s in MuJoCo (scratch_exp/x4)
K_YAW, WZ_MAX = 2.0, 0.8                                      # heading loop toward `facing`: rad/s per rad, cap
YAW_ON, YAW_OFF, WZ_MIN_TURN = 0.10, 0.03, 0.15               # standing: turn only above 0.10 rad error (hysteresis), at least 0.15 rad/s
TURN_HOLDOFF_S = 1.5        # no turning in place for this long after the speed command went to 0: the heading pulses kept the Walk policy on
                            # 1.25-1.6 s of every stop and the robot stepped on 1.0-1.1 m (wbc_walk3d, YAW_ON 0.06 and no holdoff)
ARM_RAMP_RAD_S = 1.0                                          # arm target rate limit when returning to rest (release / timeout)
POLICY_SWITCH = 0.05                                          # g1_gear_wbc_policy.get_action: Balance if |cmd| < 0.05
# waist integrator (OUR addition, not NVIDIA's): the policy tracks the torso command softly (MuJoCo, scratch_exp/x4/waist_mj.py: 1/12 cases
# within 0.02 rad, max 0.12, +0.065 rad pitch at rest). corr += KI*dt*(waist_cmd - measured waist q), |corr| <= CMAX, rpy_cmd = FK(cmd + corr):
# MuJoCo 12/12 within 0.02 (max 0.007), walking 0.3 m/s unchanged, 0 falls. Uses only lowstate. HUMANOID_ARC_WBC_WAIST_I=0 = NVIDIA's plain path.
# Isaac (wbc_diag1-4): with arm gravity comp ON the pitch correction wound up to -0.25 rad and the Balance policy stepped BACKWARD 0.5-0.85 m
# from a standing start (comp alone or the integrator alone: 0.04 m). A torso command leaned that far back makes the policy step; clip 0.20 (the arm tests were stable at 0.3).
# => gated: integrate only while the stack commands the upper body, the Balance policy runs and >= WAIST_SETTLE_S after the band release; hold it
# while walking; decay at WAIST_DECAY_RAD_S when the upper body is released (no step in the torso command).
WAIST_KI, WAIST_SETTLE_S, WAIST_DECAY_RAD_S = 2.0, 2.0, 0.1
WAIST_CORR_MAX = float(os.environ.get("HUMANOID_ARC_WBC_WAIST_CMAX", "0.20"))
# SIM ONLY: NVIDIA's elastic band. After every (re)start the root is pinned for BAND_S with the motors PD-holding START_POSE and the policy NOT
# running, then released and the policy starts with an empty history (MuJoCo harness: 2 s hold). Without it the policy started cold while the robot
# dropped from the 0.80 m spawn: 0.83-0.85 m start transient, tilt 15 deg (wbc_walk1). On the robot this is the gantry. HUMANOID_ARC_WBC_BAND_S=0 off.
BAND_S, BAND_PELVIS_Z = float(os.environ.get("HUMANOID_ARC_WBC_BAND_S", "2.0")), 0.755


def load_onnxruntime():
    try:
        import onnxruntime as ort                             # noqa: F401
    except ImportError:
        if ORT_PATH and ORT_PATH not in sys.path:
            sys.path.append(ORT_PATH)                          # appended: never shadows the simulator's own packages
        import onnxruntime as ort
    return ort


def gravity_orientation(quat) -> np.ndarray:
    """decoupled_wbc gear_wbc_utils.get_gravity_orientation: quat_rotate_inverse(quat (w, x, y, z), (0, 0, -1))."""
    w, x, y, z = (float(c) for c in quat)
    u, v = np.array([x, y, z]), np.array([0.0, 0.0, -1.0])
    return v - 2.0 * w * np.cross(u, v) + 2.0 * np.cross(u, np.cross(u, v))


def waist_rpy(waist) -> np.ndarray:
    """Torso orientation relative to the (yaw-only) pelvis for the waist joints (yaw, roll, pitch), as roll-pitch-yaw (pinocchio matrixToRpy)."""
    y, r, p = (float(v) for v in waist)
    cz, sz, cx, sx, cy, sy = math.cos(y), math.sin(y), math.cos(r), math.sin(r), math.cos(p), math.sin(p)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    R = Rz @ Rx @ Ry
    return np.array([math.atan2(R[2, 1], R[2, 2]), math.asin(-max(-1.0, min(1.0, R[2, 0]))), math.atan2(R[1, 0], R[0, 0])])


class WbcPolicy:
    """The lower-body step alone (no simulator): observation history, policy choice, action -> 15 joint targets. Testable offline."""

    def __init__(self, wbc_dir: Path = WBC_DIR, threads: int = 1):
        ort = load_onnxruntime()
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        self.sessions = [ort.InferenceSession(str(Path(wbc_dir) / f), so, providers=["CPUExecutionProvider"]) for f in POLICY_FILES]
        for s in self.sessions:
            if s.get_inputs()[0].shape[1] != OBS_DIM * HISTORY:
                raise RuntimeError(f"unexpected WBC policy input {s.get_inputs()[0].shape}")
        self.ort_version = ort.__version__
        self.reset()

    def reset(self) -> None:
        self.hist: list[np.ndarray] = []
        self.action = np.zeros(15)
        self.last_policy = None

    def step(self, cmd, height, rpy, quat, gyro, q29, dq29) -> np.ndarray:
        o = np.zeros(OBS_DIM)
        o[0:3] = np.asarray(cmd, float) * CMD_SCALE
        o[3] = height
        o[4:7] = rpy
        o[7:10] = np.asarray(gyro, float) * 0.5
        o[10:13] = gravity_orientation(quat)
        o[13:42] = np.asarray(q29, float) - DEFAULT29
        o[42:71] = np.asarray(dq29, float) * 0.05
        o[71:86] = self.action
        self.hist = (self.hist + [o])[-HISTORY:]
        obs = np.concatenate([np.zeros(OBS_DIM)] * (HISTORY - len(self.hist)) + self.hist)[None].astype(np.float32)
        k = 0 if float(np.linalg.norm(cmd)) < POLICY_SWITCH else 1
        s = self.sessions[k]
        self.last_policy = ("balance", "walk")[k]
        self.action = s.run(None, {s.get_inputs()[0].name: obs})[0][0].astype(np.float64)
        return self.action * ACTION_SCALE + DEFAULT15


def _yaw(q) -> float:
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap(a: float) -> float:
    return math.remainder(a, 2.0 * math.pi)


class WbcDeploy:
    """Lockstep controller for G1Sim (same surface as DeployStandIn). See the module docstring."""

    name = "wbc"

    def __init__(self, gravity_comp: bool | None = None, running: bool = True, wbc_dir: Path = WBC_DIR):
        from humanoid_arc_bme.onboard.runtime.groot_controller import decode_message
        self._decode = decode_message
        self.policy = WbcPolicy(wbc_dir)
        self.gravity_comp = (os.environ.get("HUMANOID_ARC_WBC_GCOMP", "0") == "1") if gravity_comp is None else bool(gravity_comp)
        self.waist_integrator = os.environ.get("HUMANOID_ARC_WBC_WAIST_I", "1") == "1"
        self.running, self.exited = bool(running), False
        self.robot = self.sim = None
        self._gg_layout = None
        self.stats = {"planner_msgs": 0, "timeouts": 0, "bad_msgs": 0, "steps": 0, "walk_steps": 0, "nonfinite": 0}
        self.restart()
        self.running = bool(running)

    def attach(self, sim, robot) -> None:
        """Called by the Bench once the simulator exists (gravity compensation reads the articulation; the band pins the root)."""
        self.sim, self.robot = sim, robot
        sim.every(sim.dt, self._band_step)

    def _band_step(self, _sim) -> None:
        """Physics callback: pin the root while the band is on (pose captured at the first step after the restart, feet put on the floor)."""
        if not self.holding or self.robot is None:
            return
        art = self.robot.art
        p, q = art.get_world_poses()
        p = np.array(p, float).reshape(1, 3)
        moved = self._hold_pose is not None and float(np.linalg.norm(p[0, :2] - self._hold_pose[0][0, :2])) > 0.05
        if self._hold_pose is None or moved:              # first step, or a driver teleported the robot during the band (pick/door drivers do)
            p[0, 2] = min(p[0, 2], BAND_PELVIS_Z)
            self._hold_pose = (p, np.array(q, float).reshape(1, 4))
            self.stats["band_captures"] = self.stats.get("band_captures", 0) + 1
            self.stats["band_pose"] = [round(float(v), 3) for v in p[0]]
            if moved:
                self._band_until = None                    # the band starts over at the new pose
        art.set_world_poses(*self._hold_pose)
        art.set_velocities(np.zeros((1, 6)))

    def restart(self) -> None:
        """A fresh control process: heading reference, history, mode and arm state start over."""
        self.running, self.exited, self.yaw0 = True, False, None
        self.holding, self._hold_pose, self._band_until = BAND_S > 0, None, None
        self._release_t = None                                 # set at the band release (or the first tick without a band)
        self.policy.reset()
        self.cmd = np.zeros(3)
        self.height = HEIGHT_DEFAULT
        self._turning = False
        self._walk_end_t = -math.inf
        self._plan, self._plan_t, self._upper, self._upper_t = None, -math.inf, None, -math.inf
        self._mode, self._move, self._facing, self._speed, self._height = MODE_IDLE, np.zeros(2), 0.0, -1.0, -1.0
        self._arm_tgt = None                                   # current arm motor targets (14), ramped toward rest when uncommanded
        self.waist_corr = np.zeros(3)
        self._last_now = None

    # ------------------------------------------------------------------ input: the ZMQ topics (same messages as for SONIC)
    def on_message(self, raw: bytes, now: float) -> None:
        try:
            topic, d = self._decode(raw)
        except Exception:  # noqa: BLE001 - a message it cannot read is dropped and counted
            self.stats["bad_msgs"] += 1
            return
        if topic == "command":
            if d.get("stop"):
                self.exited, self.running = True, False
            elif d.get("start"):
                self.running = not self.exited
            return
        self._plan, self._plan_t = d, now
        self.stats["planner_msgs"] += 1

    def _consume(self, now: float) -> None:
        d, self._plan = self._plan, None                       # a planner message is used once
        if d is not None:
            mv = np.asarray(d["movement"][:2], float)
            n = float(np.linalg.norm(mv))
            self._mode, self._move = int(d["mode"]), (mv / n if n > 1e-6 else np.zeros(2))
            f = d["facing"]
            if math.hypot(f[0], f[1]) > 1e-6:
                self._facing = math.atan2(f[1], f[0])
            self._speed, self._height = float(d.get("speed", -1.0)), float(d.get("height", -1.0))
            if "upper_body_position" in d:
                self._upper = {"body": np.asarray(d["upper_body_position"], float),
                               "left": np.asarray(d["left_hand_joints"], float) if "left_hand_joints" in d else None,
                               "right": np.asarray(d["right_hand_joints"], float) if "right_hand_joints" in d else None}
                self._upper_t = now
        elif now - self._plan_t > PLANNER_TIMEOUT_S and self._mode != MODE_IDLE:
            self._mode, self._move = MODE_IDLE, np.zeros(2)    # PLANNER_TIMEOUT: back to IDLE by itself
            self.stats["timeouts"] += 1
        if self._upper is not None and now - self._upper_t > UPPER_BODY_TIMEOUT_S:
            self._upper = None

    # ------------------------------------------------------------------ one control tick (50 Hz)
    def _velocity(self, state: LowState, now: float = 0.0) -> np.ndarray:
        yaw = _yaw(state.quat)
        if self.yaw0 is None:
            self.yaw0 = yaw
        rel = _wrap(yaw - self.yaw0)
        squat = self._mode in SQUAT_MODES
        speed = 0.0 if (self._mode == MODE_IDLE or squat) else min(self._speed if self._speed > 0 else MODE_DEFAULT_SPEED.get(self._mode, 0.4), MAX_SPEED)
        c, s = math.cos(-rel), math.sin(-rel)                  # heading-reference frame -> body frame
        v = speed * np.array([c * self._move[0] - s * self._move[1], s * self._move[0] + c * self._move[1]])
        err = _wrap(self._facing - rel)
        if squat:
            wz, self._turning = 0.0, False
        elif speed > 1e-3:
            wz, self._turning = float(np.clip(K_YAW * err, -WZ_MAX, WZ_MAX)), False
            self._walk_end_t = now
        elif now - self._walk_end_t < TURN_HOLDOFF_S and abs(err) < 0.5:   # just stopped: stand still first (a real turn order is > 0.5 rad)
            wz, self._turning = 0.0, False
        else:                                                  # standing: turn in place only past a deadband (else Balance <-> Walk chatter)
            self._turning = abs(err) > (YAW_OFF if self._turning else YAW_ON)
            wz = math.copysign(max(WZ_MIN_TURN, min(WZ_MAX, K_YAW * abs(err))), err) if self._turning else 0.0
        if 0.3 < self._height < 0.95:
            self.height = float(np.clip(self._height, *HEIGHT_RANGE))
        else:
            self.height = HEIGHT_DEFAULT
        return np.array([v[0], v[1], wz])

    def _arm_targets(self, now: float, dt: float) -> tuple[np.ndarray, np.ndarray, tuple | None]:
        """(waist command 3, arm motor targets 14, hands) for this tick."""
        if self._upper is not None:
            body = self._upper["body"]
            self._arm_tgt = body[3:].copy()
            return body[:3].copy(), self._arm_tgt, (self._upper["left"], self._upper["right"])
        if self._arm_tgt is None:
            self._arm_tgt = REST_ARMS.copy()
        step = ARM_RAMP_RAD_S * dt
        self._arm_tgt = self._arm_tgt + np.clip(REST_ARMS - self._arm_tgt, -step, step)
        return np.zeros(3), self._arm_tgt, None

    def _tau_gravity(self) -> np.ndarray:
        """Feed-forward gravity torque on the 14 arm motors (0 elsewhere) from PhysX's generalized gravity forces."""
        tau = np.zeros(29)
        if not self.gravity_comp or self.robot is None:
            return tau
        g = np.asarray(self.robot.art.get_generalized_gravity_forces(), float).reshape(-1)
        n = len(self.robot.dof_names)
        if self._gg_layout is None:
            self._gg_layout = {"len": int(g.size), "dofs": n}
        off = g.size - n                                       # 6 when the floating base is included in front
        if off < 0:
            raise RuntimeError(f"gravity forces of length {g.size} for {n} dofs")
        gm = g[off:][self.robot.i_motor]
        tau[15:] = np.clip(gm[15:], -EFFORT[15:], EFFORT[15:])
        return tau

    def step(self, state: LowState, sim: SimState | None, now: float) -> LowCmd | None:
        """rt/lowstate in, rt/lowcmd out. None = nothing is published (control stopped). `sim` (truth) is NOT used."""
        if not self.running or state is None:
            return None
        dt = 0.02 if self._last_now is None else max(1e-3, now - self._last_now)
        self._last_now = now
        self._consume(now)
        if self.holding:                                       # band: PD hold of the start pose, no policy, root pinned by _band_step
            if self._band_until is None:
                self._band_until = now + BAND_S
            if now < self._band_until:
                self.stats["band_steps"] = self.stats.get("band_steps", 0) + 1
                return LowCmd(START_POSE.copy(), np.zeros(29), np.zeros(29), MOTOR_KP.copy(), MOTOR_KD.copy(), None, now)
            self.holding, self._hold_pose = False, None
            self._release_t = now
            self.policy.reset()
            self.yaw0 = None
        self.cmd = self._velocity(state, now)
        waist, arms, hands = self._arm_targets(now, dt)
        if self._release_t is None:
            self._release_t = now
        if self.waist_integrator and self._upper is not None:
            if self.policy.last_policy == "balance" and now - self._release_t >= WAIST_SETTLE_S:
                self.waist_corr = np.clip(self.waist_corr + WAIST_KI * min(dt, 0.05) * (waist - np.asarray(state.q[12:15], float)),
                                          -WAIST_CORR_MAX, WAIST_CORR_MAX)
        else:
            step = WAIST_DECAY_RAD_S * min(dt, 0.05)
            self.waist_corr = self.waist_corr - np.clip(self.waist_corr, -step, step)
        rpy = waist_rpy(waist + self.waist_corr)               # waist = 0 when nothing commands it (NVIDIA's default rpy_cmd 0)
        lower = self.policy.step(self.cmd, self.height, rpy, state.quat, state.gyro, state.q, state.dq)
        if not np.all(np.isfinite(lower)):
            self.stats["nonfinite"] += 1
            self.exited, self.running = True, False            # fail closed: stop publishing (motors go passive), never send NaN
            return None
        q = np.concatenate([lower, arms])
        tau = self._tau_gravity()
        self.stats["steps"] += 1
        self.stats["walk_steps"] += self.policy.last_policy == "walk"
        return LowCmd(q, np.zeros(29), tau, MOTOR_KP.copy(), MOTOR_KD.copy(), hands, now)

    def status(self) -> dict:
        return {"running": self.running, "exited": self.exited, "mode": self._mode, "controller": "wbc", "gravity_comp": self.gravity_comp,
                "waist_integrator": self.waist_integrator, "waist_corr": [round(float(v), 3) for v in self.waist_corr], "cmd": [round(float(v), 3) for v in self.cmd], "height_cmd": round(self.height, 3), "policy": self.policy.last_policy,
                "gravity_layout": self._gg_layout, **self.stats}


assert UPPER_BODY_MOTOR_OFFSET == 12 and len(START_POSE) == 29
