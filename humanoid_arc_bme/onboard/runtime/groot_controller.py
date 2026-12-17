"""GR00T / GEAR-SONIC planner-mode adapter: S1-clamped (vx, vy, wz) -> the deploy's ZMQ `planner` topic.

Sources (OPENED 2026-11-06, see docs/plan/groot-behind-s1.md for the quotes):
- gear_sonic/utils/teleop/zmq/zmq_planner_sender.py (encoded in sonic_wire.py): wire format `[topic bytes][1280-byte JSON header, NUL padded]
  [little-endian payload]`; header `{"v":1,"endian":"le","count":1,"fields":[{"name","dtype","shape"},...]}`;
  topic `command` = u8 start / u8 stop / u8 planner (+ optional f32 delta_heading); topic `planner` = i32 mode,
  f32[3] movement, f32[3] facing, f32 speed (-1 = mode default), f32 height (-1 = off).
- gear_sonic_deploy .../input_interface/zmq_manager.hpp (`--input-type zmq_manager`): subscribes to host:port (default
  5556); a planner message is used once; with no planner message for 1000 ms (PLANNER_TIMEOUT) the deploy resets the
  locomotion to IDLE by itself. `movement` and `facing` are unit direction vectors in the deploy's heading-reference
  frame (facing starts at (1,0,0); `I` re-initialises it), not body-frame velocities. Speed is `speed` in m/s.
- Idle is planner mode 0; "turn in place" is a facing change while idle or moving.
- `command` stop=1 is the deploy's "stop control" (the keyboard `O` emergency stop): NOT a clean stand. This class NEVER sends it
  (allow_control_stop is ignored since 2026-11-27); every disarm / STOP / emergency / fault / stalled loop enters STAND HOLD: the IDLE planner
  message (zero speed, current facing, no upper-body or hand fields) streamed at send_hz until re-arm or explicit shutdown (stand_on_disarm
  "stream", default; "burst" = the old idle_burst_s then silence). If the whole process dies, the deploy returns to IDLE by itself after its
  1 s PLANNER_TIMEOUT (it keeps balancing; the arms go back to SONIC's own pose): the worst case this layer can cause.

Our side: the publisher BINDS the port (the streamer in the vendor's own pico_manager_thread_server.py binds `tcp://*:5556`);
the deploy runs with `--input-type zmq_manager --zmq-host <this host> --zmq-port 5556`. The deploy takes over rt/lowcmd
(it releases the vendor motion service), so this controller and `VendorLocoController` are alternatives, never both.

Disarmed by default: `enabled=False` makes `ready()` false and `step()` a no-op, so nothing is published until the
operator constructs it enabled. NEVER RUN ON A ROBOT: untested against a real deploy (whether the planner honours speeds
as low as S1's 0.2 m/s, and the facing-frame convention under heading drift, are UNKNOWN).
"""

from __future__ import annotations

import json
import math
import os
import threading
import time

from .planner_hold import PlannerHold
from ..api.safety import Limits, clamp_joint_targets
from ..g1_layout import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS
from .controllers import Controller
from .sonic_modes import BY_ID
# The wire format: ONE codec, sonic_wire.py (re-exported here; every importer of these names keeps working).
from .sonic_wire import (HEADER_SIZE, MODE_IDLE, OPTIONAL_PLANNER_FIELDS, _header, build_command_message,  # noqa: F401
                         build_planner_message, decode_message)

MODE_SLOW_WALK = 1
MODE_WALK = 2
# SONIC planner speed ranges (gear_sonic_deploy localmotion_kplanner.hpp l.80-82): mode 1 SLOW_WALK 0.1-0.8 m/s, mode 2 WALK 0.8-2.5,
# mode 3 RUN 2.5-7.5. A command outside its mode's range does not walk (the robot ran mode 2 with 0.03-0.86 m/s and did not move).
MODE_SPEED_RANGE = {1: (0.1, 0.8), 2: (0.8, 2.5), 3: (2.5, 7.5)}
AUTO_UP_MPS, AUTO_DOWN_MPS, AUTO_DWELL_S = 0.85, 0.75, 1.0      # walk_mode "auto": 1 <-> 2 with hysteresis and a minimum dwell (never 3)


# Optional planner fields of the deploy (OPTIONAL_PLANNER_FIELDS, sonic_wire.py). Present only while the arms are
# commanded; a message without them leaves the upper body to the planner (and the deploy clears them after 1 s of silence).
# The robot path sends only joint targets that went through the S1 clamp (`_advance_upper_body`). The deploy's task-space fields
# (vr_position / vr_orientation / vr_compliance) and the local trajectory patch (upper_body_trajectory) bypass that clamp: they are NOT
# accepted here; simulation experiments build them with humanoid_arc_bme/isaac/planner_extras.py.
# The SONIC deploy reads the 17 upper-body slots in ITS order: gear_sonic_deploy policy_parameters.hpp
# upper_body_joint_isaaclab_order_in_mujoco_index = {12,13,14,15,22,16,23,17,24,18,25,19,26,20,27,21,28}: slot i of upper_body_position (and
# upper_body_velocity) drives MOTOR SONIC_UB_ORDER_MOTOR[i] (motor 12 + j = UPPER_BODY_JOINTS[j]: waist yaw/roll/pitch, left arm x7, right arm
# x7). Our stack's order is UPPER_BODY_JOINTS (waist, left arm, right arm). Sending ours unchanged moved the WRONG joints on the SONIC deploy
# (day-1 audit 2026-11-26): e.g. slot 4 (our left_shoulder_roll) drives motor 22 (right_shoulder_pitch). upper_body_order="sonic" (the CLASS
# DEFAULT: the real deploy is SONIC, a missed setting must not move the wrong joints) reorders; cli.py serve --groot reads
# robot_runtime.yaml groot.upper_body_order (default sonic). "ours" must be set EXPLICITLY by receivers that take stack order: the
# simulator's stand-in and WBC (isaac/standin.py, isaac/wbc.py; their constructions are owned by the sim side) and cpusim/session.py.
SONIC_UB_ORDER_MOTOR = (12, 13, 14, 15, 22, 16, 23, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28)
UPPER_BODY_ORDERS = ("sonic", "ours")


def to_deploy_order(body, order: str = "sonic") -> list:
    """17 values in UPPER_BODY_JOINTS order -> the planner field's slot order (`order` = sonic | ours)."""
    b = list(body)
    if len(b) != 17:
        raise ValueError("upper body: 17 values")
    if order == "ours":
        return b
    if order != "sonic":
        raise ValueError(f"upper_body_order: one of {UPPER_BODY_ORDERS}")
    return [b[m - 12] for m in SONIC_UB_ORDER_MOTOR]


def from_deploy_order(slots, order: str = "sonic") -> list:
    """Inverse of to_deploy_order (decoding a sent message back to UPPER_BODY_JOINTS order)."""
    s = list(slots)
    if order == "ours":
        return s
    out = [0.0] * 17
    for i, m in enumerate(SONIC_UB_ORDER_MOTOR):
        out[m - 12] = s[i]
    return out


class FakeTransport:
    """Records published messages (tests, UI dry runs)."""

    def __init__(self):
        self.sent: list[bytes] = []

    def send(self, msg: bytes) -> None:
        self.sent.append(msg)

    def close(self) -> None:
        pass

    def decoded(self) -> list:
        return [decode_message(m) for m in self.sent]


class ZmqPubTransport:
    """The real transport: a PUB socket that binds `endpoint` (the deploy's SUB connects to it). pyzmq is imported here only.
    connect=True (config groot.sonic_input_endpoint): CONNECT to the behaviour supervisor's gateway input instead; the supervisor owns
    5556 and forwards these messages to the deploy only while SONIC owns the motors (docs/behaviour_chain.md section 3)."""

    def __init__(self, endpoint: str = "tcp://127.0.0.1:5556", connect: bool = False):
        import zmq

        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.PUB)
        self._sock.setsockopt(zmq.LINGER, 0)
        if connect:
            self._sock.connect(endpoint)
        else:
            self._sock.bind(endpoint)

    def send(self, msg: bytes) -> None:
        self._sock.send(msg)

    def close(self) -> None:
        self._sock.close(0)


def check_walk_mode(walk_mode, limits=None, allow_walk_mode_2: bool = False) -> None:
    """Refuse a planner walk mode that the speed limits cannot serve (ValueError). Only 1 (slow walk), 2 (walk) and "auto": RUN (3, from
    2.5 m/s: far beyond what the obstacle guard can stop) and the posture / boxing / crawling modes are not offered."""
    if walk_mode not in (MODE_SLOW_WALK, MODE_WALK, "auto"):
        raise ValueError("walk_mode: 1 (slow walk, 0.1-0.8 m/s), 2 (walk, 0.8-2.5 m/s) or 'auto'")
    if limits is not None and walk_mode in (MODE_SLOW_WALK, MODE_WALK):
        vx_cap = float(limits.base_vel_max[0])
        lo, hi = MODE_SPEED_RANGE[walk_mode]
        if walk_mode == MODE_WALK and vx_cap < lo:
            raise ValueError(f"walk_mode 2 (SONIC WALK, {lo}-{hi} m/s) with a vx cap of {vx_cap} m/s: every command is below the mode's "
                             "range and the robot will not move; use walk_mode 1 (or auto)")
        if walk_mode == MODE_SLOW_WALK and vx_cap > hi:
            raise ValueError(f"walk_mode 1 (SONIC SLOW_WALK, {lo}-{hi} m/s) with a vx cap of {vx_cap} m/s: commands above {hi} m/s are "
                             "outside the mode's range; cap vx at <= 0.8 or use walk_mode auto")
    if walk_mode == "auto" and limits is not None and float(limits.base_vel_max[0]) > MODE_SPEED_RANGE[1][1] and not allow_walk_mode_2:
        raise ValueError("walk_mode auto with a vx cap above 0.8 m/s would select SONIC WALK (up to 2.5 m/s): set allow_walk_mode_2 "
                         "explicitly or cap vx at <= 0.8")


# Steady upper body (operator, 2026-12-14: the planner's own waist and arm motion swayed the robot and the hands touched the body):
# waist upright, arms in the measured standing pose with the shoulders 8 deg further out. Order: g1_layout.UPPER_BODY_JOINTS. The deploy
# hands these to the policy as the pose to FOLLOW, not as motor commands: the policy still balances. Untried on the robot.
SWING_KNEE_UP, SWING_KNEE_DOWN, SWING_MAX_S = 0.5, 0.45, 0.35     # rad, rad, s: a knee this bent and rising = that leg is in the air
STEADY_BODY = (0.0, 0.0, 0.0,
               -0.037, 0.373, -0.642, 1.071, -0.114, 0.006, 0.063,
               0.023, -0.369, 0.671, 1.164, -0.231, 0.144, -0.126)


class GrootPlannerController(Controller):
    name = "groot"
    _message_builder = staticmethod(build_planner_message)   # simulation subclasses may swap in isaac/planner_extras.py; the robot never does

    def __init__(self, transport, send_hz: float = 20.0, step_deadline_s: float = 0.15, enabled: bool = False,
                 select_planner: bool = True, start_control: bool = False, allow_control_stop: bool = False,
                 walk_mode: int = MODE_SLOW_WALK, min_walk_speed: float = 0.0, move_eps: float = 0.02,
                 turn_eps: float = 0.02, clock=time.monotonic, threaded: bool = True, limits: Limits | None = None,
                 upper_body_order: str = "sonic", stand_on_disarm: str = "stream", walk_hysteresis: dict | None = None,
                 facing_state_path: str | None = None, max_facing_lead_rad: float = 0.5, allow_walk_mode_2: bool = False,
                 deploy_identity=None, imu_max_age_s: float = 0.5, deploy_age=None, identity_off: bool = False,
                 max_restart_age_s: float = 600.0, facing_resync: bool = False, walk_wz_max: float | None = None, steady_upper_body: bool = False,
                 auto_deploy_restart: bool = False):
        """upper_body_order: "sonic" (default) = the SONIC deploy (the real robot; slots reordered by SONIC_UB_ORDER_MOTOR); "ours" =
        UPPER_BODY_JOINTS order, ONLY for receivers that read stack order (the simulator's stand-in / WBC, cpusim) - set it explicitly
        there. Hand fields are the Dex3 7-joint order either way (unchanged)."""
        if stand_on_disarm not in ("stream", "burst"):
            raise ValueError("stand_on_disarm: stream | burst")
        # STAND HOLD (user requirement 2026-11-27: SONIC cannot get up after a fall, our layer must never cut it loose): after STOP / disarm /
        # fault / a stalled control loop / a sender error the IDLE planner message (zero speed, current facing, NO upper-body / hand fields)
        # is streamed at send_hz until the operator re-arms (on_arm) or shuts down explicitly (shutdown_stand_hold / close). "burst" = the
        # old behaviour: IDLE for idle_burst_s, then silence (the deploy itself returns to IDLE after its 1 s PLANNER_TIMEOUT).
        self.stand_on_disarm = stand_on_disarm
        self._stand_hold = False
        if upper_body_order not in UPPER_BODY_ORDERS:
            raise ValueError(f"upper_body_order: one of {UPPER_BODY_ORDERS}")
        self.upper_body_order = upper_body_order
        if not (send_hz >= 5.0):
            raise ValueError("send_hz >= 5 (the deploy resets to IDLE after 1 s and uses each planner message once)")
        if not (0 < step_deadline_s <= 0.5):
            raise ValueError("0 < step_deadline_s <= 0.5 s (well under the deploy's 1 s PLANNER_TIMEOUT)")
        self._mode_limits, self._allow_walk_mode_2 = limits, bool(allow_walk_mode_2)
        check_walk_mode(walk_mode, limits, allow_walk_mode_2)
        self._auto_mode, self._auto_since = MODE_SLOW_WALK, -math.inf
        # FACING REFERENCE (safety review BLOCKER-1): the deploy's planner facing is ABSOLUTE in the heading frame it fixed when the policy was
        # first started, and our layer never stops the policy, so the frame survives our STOP / re-arm / serve restarts. self.yaw is the
        # facing in THAT frame: never reset on re-arm; with the measured IMU yaw it is set to the robot's current heading in the deploy frame
        # (yaw_imu - yaw0, yaw0 = the IMU yaw at the policy's first start), persisted in facing_state_path so a restarted serve recovers it.
        # Without the file (deploy possibly restarted by someone else) the controller is not ready: "restart the SONIC deploy, then ARM"
        # with confirm_deploy_restarted() (serve --deploy-restarted).
        # Review P4 BLOCKER-A: yaw0 is bound to the deploy INSTANCE. `deploy_identity()` returns (pid, starttime) of the running SONIC deploy
        # (find_deploy(): a /proc scan; the runtime container runs with --pid host) or None; the identity is stored with yaw0 (file and
        # memory) and checked at every ARM: a different or missing deploy refuses ARM ("restart the SONIC deploy, then ARM"). With a
        # facing_state_path the IMU is REQUIRED at ARM (fresh within imu_max_age_s); never yaw0 = 0. A facing lead that stays saturated
        # for >= 1 s without a turn command (a wrong frame dragging the target) faults into stand hold, facing = the measured heading.
        self.facing_state_path = facing_state_path
        self.max_facing_lead = float(max_facing_lead_rad)
        # FACING RESYNC (opt-in, default OFF; sim gates p3 2026-11-28): without a turn command the facing target is never moved, so SONIC keeps
        # turning the robot toward the last sent facing even in IDLE (truth yaw swung 56 -> 75 -> 90 -> 57 deg with a zero command). With
        # facing_resync, when no turn command has been active for RESYNC_HOLD_S and a fresh IMU yaw + yaw0 are known, the target approaches the
        # measured heading (deploy frame) at <= RESYNC_RATE rad/s, like the SONIC deploy's reinitialize_heading (reference relative to the
        # measured base heading). Guards (a wrong frame must still be caught): no resync in the first RESYNC_ARM_S after ARM, none while the
        # lead is within 10 % of saturation (the BLOCKER-A timer keeps running there), a dead band (IMU noise is not tracked) and a leaky
        # budget of corrections: with a WRONG frame every correction makes the deploy turn the robot by the frame offset, which would be
        # corrected again (a staircase spin); the budget fault stops that (stand hold, same message family as BLOCKER-A).
        self.facing_resync = bool(facing_resync)
        self._last_turn_t = -math.inf
        self._arm_t = -math.inf
        self._resync_budget, self._resync_t, self._turn_credit = 0.0, None, 0.0
        self.deploy_identity = deploy_identity
        self.imu_max_age_s = float(imu_max_age_s)
        self._yaw0: float | None = None
        self._deploy_id = None
        self._cleared_id = None                            # the deploy instance the operator said was restarted (must differ at ARM)
        self._ref_unknown = False
        self._no_imu_frame = False                         # this process started the policy without an IMU: never use IMU facing
        self._synced = False                               # HIGH-B: this process armed once (until then stand hold sends nothing)
        self._sat_since = None
        # Review P6 MEDIUM-3: `deploy_age(identity)` -> (age_s, start_wall) of that deploy process (deploy_start()); with it, the ARM after
        # --deploy-restarted requires a YOUNG deploy (< max_restart_age_s, started after the facing file's previous stamp). LOW-3:
        # identity_off = the operator configured deploy_identity none on the robot (bench only): loud in ready() / status.
        self.deploy_age, self.identity_off, self.max_restart_age_s = deploy_age, bool(identity_off), float(max_restart_age_s)
        self._restart_confirmed, self._prev_wall = False, None
        # AUTO RESTART (2026-12-15, operator: "detected by default"): at ARM, a SONIC deploy that is not the one the facing frame belongs to (or
        # a missing facing file) counts as `--deploy-restarted` by itself. The same process as before is still refused. The policy is started by THIS ARM (start_control), so the new frame is
        # the heading now. Only our own ARM starts the policy and it writes the deploy identity first, so a deploy that is neither the one in the file nor
        # the cleared one has never run our policy: the age (10 min) and 'newer than the file' checks of the manual flag are skipped here (the operator took
        # longer than 10 min between starting the deploy and ARM, and every confirm rewrote the file's stamp). Off by default in the class (older tests); robot_runtime.yaml groot.auto_deploy_restart (default true) turns it on.
        self.auto_deploy_restart, self.last_auto_restart = bool(auto_deploy_restart), None
        self._ref_why = None
        if facing_state_path is not None:
            self._yaw0, self._deploy_id, self._cleared_id = self._load_state()
            self._ref_unknown = self._yaw0 is None
            if self._yaw0 is not None and self._deploy_id is None and deploy_identity is not None:
                # Review P6 HIGH-1: a yaw0 WITHOUT a deploy identity (a file from a package before the identity fix, or written under
                # deploy_identity none) cannot be checked against the running deploy: UNKNOWN reference, never "no check"
                self._ref_unknown = True
                self._ref_why = ("facing state file has no SONIC deploy identity (older package or deploy_identity none): the frame "
                                 "cannot be checked: restart the SONIC deploy, then serve --deploy-restarted, then ARM")
        # walk-start hysteresis (opt-in, default off): start at >= start_speed from standing, keep walking down to continue_speed
        if walk_wz_max is not None and not (math.isfinite(walk_wz_max) and walk_wz_max > 0.0):
            raise ValueError("walk_wz_max: > 0 rad/s, or unset")
        self.walk_wz_max = None if walk_wz_max is None else float(walk_wz_max)    # turn rate while WALKING; in place is not limited
        # G1_WALK2_SLOW=1: send normal walk (mode 2) below its 0.8 m/s range AS ASKED. Operator 2026-12-14, for the arm position. An
        # earlier run on the robot did not move there; whether the policy steps, or how fast, is untested.
        self.slow_mode_2 = os.environ.get("G1_WALK2_SLOW") == "1"
        self._last_state = None                       # newest robot state seen by step() / idle() (set_deploy_heading)
        # Walking card switch: click-to-go sends normal walk (mode 2) at the asked speed. driving_nav is set by the runtime every tick.
        self.nav_normal_walk, self.driving_nav = False, False
        # follow hand: the arms follow nav/hand_follow's compliant reference (17 upper-body values) instead of the steady pose
        self.follow_arms, self.follow_ref = False, None
        self.steady_upper_body = bool(steady_upper_body) and os.environ.get("G1_STEADY") != "0"
        self._steady: list[float] | None = None       # last applied steady pose (None = the planner's own upper body)
        self._blocked_s, self._yield = 0.0, None      # an arm held off the steady pose: stop pushing (_arms_blocked)
        self._posture = None
        wh = dict(walk_hysteresis or {})
        self.wh_enabled = bool(wh.get("enabled", False))
        self.wh_start, self.wh_continue = float(wh.get("start_speed", 0.3)), float(wh.get("continue_speed", 0.1))
        self.wh_hold_s = float(wh.get("hold_s", 0.0))      # minimum walk hold (see _planner_msg); the shipped config sets 1.5 s
        if not (0.0 <= self.wh_hold_s <= 5.0):
            raise ValueError("walk_hysteresis.hold_s: 0..5 s")
        self._walk_t0 = -math.inf
        # Walking card switches (operator, 2026-12-16; on by default in the runtime): a stop sent mid-swing made the robot jump.
        self.no_slow_stop = False    # a request that only slowed below continue_speed keeps walking (never a zero or a guard-limited one)
        self.finish_swing = False    # a soft stop waits for the swinging leg to come down, at most SWING_MAX_S; never brake_now / disarm
        self._knees: list = []       # recent (left, right) knee angles from step()
        self._swing_since, self._urgent, self._last_rel = None, False, 0.0
        self.guard_limited = False                         # set by the runtime each tick: the obstacle stage limited this command
        if self.wh_enabled and not (0.1 <= self.wh_continue <= self.wh_start <= 0.8):
            raise ValueError("walk_hysteresis: 0.1 <= continue_speed <= start_speed <= 0.8 (SONIC SLOW_WALK range)")
        self._walking = False
        self.tx, self.period, self.step_deadline = transport, 1.0 / send_hz, float(step_deadline_s)
        self.enabled, self.select_planner, self.start_control = bool(enabled), select_planner, start_control
        self.allow_control_stop, self.walk_mode = allow_control_stop, walk_mode
        self.default_mode, self.mode_height = walk_mode, 0.8          # arm / disarm / STOP return to default_mode (never arm into a special mode)
        self.min_walk_speed, self.move_eps, self.turn_eps = float(min_walk_speed), float(move_eps), float(turn_eps)
        self.clock = clock
        self.hold = PlannerHold(clock)             # G1_MESSAGE_HOLD=1 (planner_hold.py); off = no effect
        self.limits = limits                       # S1 joint limits for the arm/hand targets; without them the arms are refused
        self._ub: dict[str, list[float]] | None = None   # last applied arm/hand targets, streamed until released
        self._ub_goal: dict[str, list[float]] | None = None
        self._hold_arms = False                       # arms left out at a disarm, still being sent
        self._lower, self._lower_t = None, None       # "arms down" in progress: {"ref", "goal"} eased at LOWER_RAD_S, never a jump
        self._ub_blocked_s, self._ub_yield, self._ub_seen_t = 0.0, None, None   # a task's arm held off its target (_yield_arms)
        self._ub_dt = 1.0 / send_hz
        self._lock = threading.Lock()
        self.yaw = 0.0  # facing angle in the deploy's heading-reference frame, integrated from wz (open loop)
        # HEADING FOLLOW (G1_HEADING_FOLLOW=1, off by default): walk where the body POINTS, not where it was asked to point. Without it a
        # body turned off the commanded facing walks sideways by that angle (2026-12-11 navigation log: up to 25 deg). Facing is unchanged.
        self.heading_follow = os.environ.get("G1_HEADING_FOLLOW") == "1"
        self._body_yaw: float | None = None      # measured heading in the deploy frame, low-passed against gait sway
        self.walk_correction = 0.0               # rad added to the last walking direction
        self._cmd = (0.0, 0.0, 0.0)
        self._streaming = False
        self.idle_burst_s = 1.0      # STOP / disarm: IDLE is re-sent at send_hz for this long
        self._idle_until = -math.inf
        self._last_send = -math.inf
        self._last_step = -math.inf
        self.sent = 0
        self.last_planner: dict | None = None    # what the last planner message said (logged in cmd.jsonl)
        self.last_command: dict | None = None    # the last start/stop/planner command message (sent on ARM)
        self._fault: str | None = None
        self._stop_evt = threading.Event()
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._run, name="groot-sender", daemon=True)
            self._thread.start()

    # ---- message construction
    def _facing(self) -> tuple:
        return (math.cos(self.yaw), math.sin(self.yaw), 0.0)

    def _optional(self) -> dict:
        ub = self._ub
        if ub is None:
            if self._steady is not None and self.walk_mode in (1, 2):     # no hand fields: the planner keeps the hands
                return {"upper_body_position": to_deploy_order(self._steady, self.upper_body_order)}
            return {}
        hands = {f"{side}_hand_joints": ub[side] for side in ("left", "right") if side in ub}
        return {"upper_body_position": to_deploy_order(ub["body"], self.upper_body_order), **hands}

    BLOCKED_RAD, BLOCKED_S = 0.45, 3.0
    SQUAT_MODES = (4, 5, 6)                 # IDEL_SQUAT, IDEL_KNEEL_TWO_LEGS, IDEL_KNEEL (deploy localmotion_kplanner.hpp)
    posture_height_range = (0.35, 0.80)     # m, GUESS; the deploy clamps squat heights at >= 0.2

    def set_posture(self, posture) -> None:
        """None = standing (IDLE / walking as commanded). (mode, height): a static lowered posture of the deploy's planner (squat for a
        floor pick). While a posture is set the base never walks: translation is dropped (turning too). Raises ValueError out of range."""
        if posture is not None:
            mode, h = int(posture[0]), float(posture[1])
            lo, hi = self.posture_height_range
            if mode not in self.SQUAT_MODES or not (math.isfinite(h) and lo <= h <= hi):
                raise ValueError(f"posture: mode in {self.SQUAT_MODES}, height {lo}..{hi} m, got {posture!r}")
            posture = (mode, h)
        with self._lock:
            self._posture = posture

    def _planner_msg(self) -> bytes:
        vx, vy, _wz = self._cmd
        # Never pure sideways (operator's rule 2026-11-13): sideways speed only together with forward speed, at most diagonal (45 deg).
        vy = max(-vx, min(vx, vy)) if vx > 0 else 0.0
        v = math.hypot(vx, vy)
        posture = getattr(self, "_posture", None)
        if posture is not None:                                    # lowered: no walking, the deploy holds the posture
            self.hold.reset()
            self.last_planner = {"mode": posture[0], "movement": [0.0, 0.0, 0.0], "speed": -1.0}
            return self._message_builder(posture[0], (0.0, 0.0, 0.0), self._facing(), -1.0, posture[1], **self._optional())
        special = BY_ID.get(self.walk_mode) if self.walk_mode != "auto" else None
        if special is not None and special.id not in (MODE_SLOW_WALK, MODE_WALK):   # sonic_modes (Walking card): postures, floor gaits, styles
            return self._special_msg(special, vx, vy, v)
        if self.wh_enabled:                               # hysteresis replaces the dead band: start at start_speed, continue to continue_speed
            was = self._walking
            walking = v >= (self.wh_continue if was else self.wh_start)
            if self.no_slow_stop and was and not walking and v > self.move_eps and not self.guard_limited and not self._urgent:
                walking, v = True, self.wh_continue
            if (was and not walking and self.wh_hold_s > 0.0 and v > self.move_eps and not self.guard_limited
                    and self.clock() - self._walk_t0 < self.wh_hold_s):
                # MINIMUM WALK HOLD (soft cause: the request sagged below continue_speed but is not zero and the obstacle stage did not
                # limit it): keep walking at continue_speed for wh_hold_s after the start. Zero (STOP, release, brake, arrival, a hard
                # stop) is never held; neither is anything the guard limited (the stage's own hold decides those).
                walking, v = True, self.wh_continue
            if walking:
                self._last_rel = math.atan2(vy, vx)
                if self._swing_since is not None and v >= self.wh_continue:
                    self._swing_since = None
            elif self.finish_swing and was and not self.guard_limited and not self._urgent and self._hold_for_swing():
                walking, v = True, self.wh_continue
                vx, vy = v * math.cos(self._last_rel), v * math.sin(self._last_rel)
            else:
                self._swing_since = None
            if walking and not was:
                self._walk_t0 = self.clock()
            self._walking = walking
            idle = not walking
        else:
            idle = v <= self.move_eps or v < self.min_walk_speed
        if self.walk_mode == MODE_WALK and v < MODE_SPEED_RANGE[MODE_WALK][0] and not self.slow_mode_2:
            idle = True                                   # walk mode starts at 0.8 m/s: below it stand (never raised to 0.8; robot rule 2026-12-11)
            self._walking = False
        if idle:
            held = self.hold.release()
            if held is not None and abs(self._cmd[2]) <= self.turn_eps:   # stopping: do not turn on the spot to a heading never sent
                self.yaw = held
        if idle:  # idle (below the planner's minimum speed it would not step anyway): facing may still turn
            self.last_planner = {"mode": MODE_IDLE, "movement": [0.0, 0.0, 0.0], "speed": -1.0}
            return self._message_builder(MODE_IDLE, (0.0, 0.0, 0.0), self._facing(), -1.0, -1.0, **self._optional())
        mode = self._mode_for(v)
        lo, hi = MODE_SPEED_RANGE[mode]
        speed = min(v, hi) if mode == MODE_SLOW_WALK or self.slow_mode_2 else max(min(v, hi), lo)      # (slow_mode_2: never raised)   # dead band below min_walk_speed (never raised), mode range
        if mode == MODE_SLOW_WALK and self.nav_normal_walk and self.driving_nav:
            mode = MODE_WALK          # the speed stays the slow walk one (<= 0.8 m/s): limits and guard distances are unchanged
        speed, yaw, rel = self.hold(mode, speed, self.yaw, math.atan2(vy, vx), self._cmd[2] if abs(self._cmd[2]) > self.turn_eps else 0.0)
        self.walk_correction = 0.0
        if self.heading_follow and self._body_yaw is not None:
            off = math.remainder(self._body_yaw - yaw, 2 * math.pi)
            self.walk_correction = max(-self.FOLLOW_MAX, min(self.FOLLOW_MAX, off))
        walk = yaw + rel + self.walk_correction
        movement = (math.cos(walk), math.sin(walk), 0.0)                # body-frame direction -> heading-reference frame
        self.last_planner = {"mode": mode, "movement": [round(m, 3) for m in movement], "speed": round(speed, 3)}
        return self._message_builder(mode, movement, (math.cos(yaw), math.sin(yaw), 0.0), speed, -1.0, **self._optional())

    def set_walk_mode(self, walk_mode) -> None:
        """Change the planner walk mode (the runtime calls this only while disarmed). Same checks as the constructor."""
        check_walk_mode(walk_mode, self._mode_limits, self._allow_walk_mode_2)
        if walk_mode == MODE_WALK and not self._allow_walk_mode_2:        # the live switch only: a config file is a deliberate choice
            raise ValueError("walk_mode 2 (SONIC WALK) sends at least 0.8 m/s even for a smaller command: set allow_walk_mode_2 explicitly")
        self.walk_mode = self.default_mode = walk_mode   # the operator's base mode: arm / disarm return to it
        self._auto_mode, self._auto_since = MODE_SLOW_WALK, -math.inf

    def _hold_for_swing(self) -> bool:
        """Is a leg in the air, so the stop should wait? Starts when a knee is over SWING_KNEE_UP and rising; ends when both knees are back
        under SWING_KNEE_DOWN, or after SWING_MAX_S. Lock held."""
        if not self._knees:
            return False
        knee, before = max(self._knees[-1]), max(self._knees[0])
        now = self.clock()
        if self._swing_since is None:
            if not (knee > SWING_KNEE_UP and knee > before + 0.01):
                return False
            self._swing_since = now
        return now - self._swing_since < SWING_MAX_S and knee > SWING_KNEE_DOWN

    def _mode_for(self, v: float) -> int:
        """The planner mode for speed v: the configured one, or (walk_mode "auto") 1 below 0.8 / 2 from 0.8 m/s with hysteresis
        (up at >= AUTO_UP_MPS, down at <= AUTO_DOWN_MPS) and a minimum dwell of AUTO_DWELL_S between switches. Never 3."""
        if self.walk_mode != "auto":
            return self.walk_mode
        now = self.clock()
        if now - self._auto_since >= AUTO_DWELL_S:
            if self._auto_mode == MODE_SLOW_WALK and v >= AUTO_UP_MPS:
                self._auto_mode, self._auto_since = MODE_WALK, now
            elif self._auto_mode == MODE_WALK and v <= AUTO_DOWN_MPS:
                self._auto_mode, self._auto_since = MODE_SLOW_WALK, now
        return self._auto_mode

    def _next_send(self, now: float) -> float:
        """Send schedule that keeps the AVERAGE rate at send_hz when pump() is called on a coarser grid (a 50 Hz loop pumping a 20 Hz stream
        sent every 0.06 s = 16.7 Hz); never more than one period behind (no burst after a stall)."""
        last = self._last_send
        return now if not math.isfinite(last) else max(last + self.period, now - self.period + 1e-9)

    def _special_msg(self, mode, vx: float, vy: float, v: float) -> bytes:
        """A mode other than slow walk / walk (sonic_modes): postures hold, floor gaits keep their mode when released, styles walk."""
        moving = mode.kind != "posture" and v > self.move_eps and v >= (mode.vmin or self.min_walk_speed)
        if mode.kind == "walk" and not moving:
            self.last_planner = {"mode": MODE_IDLE, "movement": [0.0, 0.0, 0.0], "speed": -1.0}
            return self._message_builder(MODE_IDLE, (0.0, 0.0, 0.0), self._facing(), -1.0, -1.0, **self._optional())
        movement, speed = (0.0, 0.0, 0.0), -1.0
        if moving:
            h = self.yaw + math.atan2(vy, vx)
            movement, speed = (math.cos(h), math.sin(h), 0.0), min(v, mode.vmax or v)
        height = self.mode_height if mode.height is not None else -1.0
        self.last_planner = {"mode": mode.id, "movement": [round(m, 3) for m in movement], "speed": round(speed, 3), "height": height}
        return self._message_builder(mode.id, movement, self._facing(), speed, height, **self._optional())

    def set_mode(self, mode_id: int, height: float | None = None) -> None:
        """Walking card (operator_runtime.set_walk_settings checks confirmation, joystick tab, limits). Not the base mode: STOP / disarm /
        re-arm return to default_mode."""
        m = BY_ID[int(mode_id)]
        with self._lock:
            if m.height is not None:
                lo, hi = m.height
                self.mode_height = max(lo, min(hi, float(hi if height is None else height)))
            self.walk_mode = m.id
            self._walking = False
            self.hold.reset()

    def _send_idle(self) -> None:
        if not self._synced:                              # HIGH-B: never armed in this process: never send a facing
            return
        held = self.hold.release()                        # STOP / disarm / fault while walking: keep the facing last sent
        if held is not None:
            self.yaw = held
        self.tx.send(build_planner_message(MODE_IDLE, (0.0, 0.0, 0.0), self._facing(), -1.0, -1.0,
                                           **(self._optional() if self._hold_arms else {})))

    def _enter_stand_hold(self, now: float) -> None:
        """Lock held by the caller. Zero command, arm/hand control released at once, posture back to standing, IDLE sent now and then streamed
        (stream) or repeated for idle_burst_s (burst). Never sends the deploy's stop control or anything but the IDLE planner message."""
        self._streaming = False
        self._cmd = (0.0, 0.0, 0.0)
        # Arms a task had out STAY there (operator 2026-12-15: a disarm or STOP never brings them down): the last targets keep being
        # sent with the IDLE messages (the deploy drops them after 1 s of silence) until "arms down" or a new task takes them.
        self._hold_arms = self._ub is not None
        self._lower = None                                        # a disarm in the middle: the arm stays where it is
        self._ub_goal = self._steady = None
        if not self._hold_arms:
            self._ub = None
        self._posture = None
        self._walking = False                             # LOW-1: walk hysteresis starts from standing again
        self.walk_mode = self.default_mode                # disarm / STOP / fault: IDLE now, the base mode next time
        if not self._synced:                              # HIGH-B: never armed in this process: nothing to hold, send NOTHING (a STOP
            self._streaming, self._stand_hold = False, False     # before the first ARM must not turn the robot to a stale facing)
            self._idle_until = -math.inf
            return
        if self.enabled:
            self._send_idle()
            self._last_send = now
            self._idle_until = math.inf if self.stand_on_disarm == "stream" or self._hold_arms else now + self.idle_burst_s
            self._stand_hold = self.stand_on_disarm == "stream"

    def brake_now(self, now: float) -> None:
        """Operator release / arrival: zero command and send the (IDLE) planner message right away instead of at the next send slot."""
        with self._lock:
            if not (self.enabled and self._streaming):
                return
            self._cmd = (0.0, 0.0, 0.0)
            self._urgent = True                  # release, STOP, push, hard stop: nothing delays this message
            try:
                self.tx.send(self._planner_msg())
            finally:
                self._urgent = False
            self._last_send = now
            self.sent += 1

    def shutdown_stand_hold(self) -> None:
        """The operator's explicit shutdown: stop streaming IDLE (the deploy returns to IDLE by itself after its 1 s planner timeout)."""
        with self._lock:
            self._stand_hold = False
            self._idle_until = -math.inf

    @property
    def stand_hold(self) -> bool:
        return self._stand_hold

    # ---- sender
    def pump(self, now: float) -> None:
        with self._lock:
            if not self._streaming:
                # after a STOP / disarm: keep sending IDLE for idle_burst_s (one message can be lost, and the deploy uses each planner
                # message once and only falls back to IDLE by itself after 1 s of silence)
                if self.enabled and now < self._idle_until and now - self._last_send >= self.period - 1e-9:
                    self._send_idle()
                    self._last_send = self._next_send(now)
                return
            if not (-0.05 <= now - self._last_step <= self.step_deadline):  # loop stalled or dead (or clock fault)
                self._fault = f"control loop silent for {now - self._last_step:.3f} s (deadline {self.step_deadline} s)"
                self._enter_stand_hold(now)                   # the robot keeps standing: IDLE continues from this sender thread
                return
            if now - self._last_send < self.period - 1e-9:
                return
            self.tx.send(self._planner_msg())
            self._last_send = self._next_send(now)
            self.sent += 1

    def _run(self):
        while not self._stop_evt.wait(min(self.period / 4, self.step_deadline / 3)):
            try:
                self.pump(self.clock())
            except Exception as e:  # noqa: BLE001 - the sender must survive: stand hold (IDLE keeps streaming), never exit
                self._fault = f"sender error: {type(e).__name__}: {e}"
                try:
                    with self._lock:
                        self._enter_stand_hold(self.clock())
                except Exception:  # noqa: BLE001
                    pass

    # ---- arms and hands (planner-mode upper-body fields)
    def set_upper_body(self, body, left_hand, right_hand) -> None:
        """Command the upper body: 17 joint positions (g1_layout.UPPER_BODY_JOINTS, rad) and 7 Dex3 joints per hand
        (LEFT/RIGHT_HAND_JOINTS, rad). The targets are clamped to the S1 joint range and rate-limited in `step()`; they are
        streamed with every planner message until `release_upper_body()`. Raises ValueError on a wrong length or a
        non-finite value, and RuntimeError without S1 limits (fail closed)."""
        if self.limits is None:
            raise RuntimeError("arm commands need S1 joint limits: construct the controller with limits=")
        goal = {}
        for key, vals, n in (("body", body, 17), ("left", left_hand, 7), ("right", right_hand, 7)):
            if vals is None and key != "body":          # no hands fitted: send no hand fields
                continue
            v = [float(x) for x in vals]
            if len(v) != n or not all(math.isfinite(x) for x in v):
                raise ValueError(f"{key}: expected {n} finite values")
            goal[key] = v
        with self._lock:
            if self._stand_hold:
                return                          # STAND HOLD: no arm / hand control until the operator arms again (ignored, not queued)
            self._ub_goal, self._hold_arms, self._lower = goal, False, None

    def release_upper_body(self) -> None:
        """Stop sending arm/hand fields: the planner's own upper-body motion resumes. Not for arms held since a disarm (lower_arms)."""
        with self._lock:
            if self._lower is not None:
                return                                   # the arm is being eased down: the task loop's "nothing to send" must not make it jump
            self._ub_goal = None
            if not self._hold_arms:
                self._ub = None

    LOWER_RAD_S = 0.2        # "arms down": how fast a raised arm goes back to the hanging pose (as when Follow lets go)

    def lower_arms(self, hang=None) -> None:
        """The operator's "arms down": arms held out (by a task, or since a disarm) are EASED to `hang` (14 arm joints, left then right) at
        LOWER_RAD_S, then given back to the planner's own pose. Without `hang`, or with nothing held: let go at once (the old behaviour)."""
        with self._lock:
            ub = self._ub
            if ub is None or hang is None or len(hang) != 14:
                self._hold_arms, self._lower = False, None
                self._ub = self._ub_goal = self._ub_yield = None
                return
            body = [float(x) for x in ub["body"]]
            self._lower = {"ref": body, "goal": body[:3] + [float(x) for x in hang]}
            self._lower_t, self._ub_yield = None, None
            self._ub_goal = {"body": list(body)}

    def _lower_step(self, now: float) -> None:
        """Lock held. One step of the eased "arms down"; at the end the planner's own pose takes over."""
        lw = self._lower
        if lw is None:
            return
        dt = 0.0 if self._lower_t is None else max(0.0, min(0.1, now - self._lower_t))
        self._lower_t = now
        step = self.LOWER_RAD_S * dt
        lw["ref"] = ref = [r + max(-step, min(step, g - r)) for r, g in zip(lw["ref"], lw["goal"])]
        sent = None if self._ub is None else self._ub["body"]
        if sent is not None and max(abs(g - r) for r, g in zip(ref, lw["goal"])) < 1e-3 and max(abs(a - b) for a, b in zip(sent, lw["goal"])) < 0.02:
            self._lower, self._hold_arms = None, False
            self._ub = self._ub_goal = self._ub_yield = None
            return
        self._ub_goal = {"body": list(ref)}

    def _advance_steady(self, state, dt: float) -> None:
        """Ease the upper body towards STEADY_BODY while walking modes are on and nothing else commands the arms. Joints that are
        not reported: leave the planner's motion alone (never a fault)."""
        if not (self.steady_upper_body and self._streaming and self.limits is not None and self._ub is None and self._ub_goal is None
                and self.walk_mode in (1, 2) and self._posture is None):
            self._steady, self._blocked_s, self._yield = None, 0.0, None
            return
        prev = self._steady
        goal = self.follow_ref if self.follow_arms and self.follow_ref is not None else STEADY_BODY
        if self._arms_blocked(prev, state, dt):
            return
        if prev is None:
            measured = dict(zip(state.joint_names, state.joint_pos)) if state is not None else {}
            prev = [measured.get(n) for n in UPPER_BODY_JOINTS]
            if any(q is None for q in prev):
                return
        self._steady, _events = clamp_joint_targets(UPPER_BODY_JOINTS, list(goal), prev, max(dt, 1e-3), self.limits)

    def _arms_blocked(self, sent, state, dt: float) -> bool:
        """An arm held off the steady pose (resting on a table) is left where it is: pushing on overheated a wrist (2026-12-15).
        Over BLOCKED_RAD off for BLOCKED_S: hold the measured pose until a task takes the arms or the walk modes end."""
        if self._yield is not None:
            self._steady = self._yield
            return True
        if self.follow_arms or sent is None or state is None:
            return False
        measured = dict(zip(state.joint_names, state.joint_pos))
        q = [measured.get(n) for n in UPPER_BODY_JOINTS]
        if any(v is None for v in q):
            return False
        off = max(abs(a - b) for a, b in zip(q[3:], sent[3:]))        # arms only: the waist belongs to the walk
        self._blocked_s = self._blocked_s + dt if off > self.BLOCKED_RAD else 0.0
        if self._blocked_s < self.BLOCKED_S:
            return False
        self._steady = self._yield = q
        return True

    def _yield_arms(self, state, now: float) -> None:
        """The same for arms a task has out (working, holding, or kept at a disarm): held BLOCKED_RAD off the target for BLOCKED_S
        (something is in the way), the target becomes where the arm is, so it stops pushing. A new, different goal takes over."""
        dt = 0.0 if self._ub_seen_t is None else max(0.0, min(0.2, now - self._ub_seen_t))
        self._ub_seen_t = now
        if self._ub is None or state is None:
            self._ub_blocked_s = 0.0
            return
        measured = dict(zip(state.joint_names, state.joint_pos))
        q = [measured.get(n) for n in UPPER_BODY_JOINTS]
        if any(v is None for v in q):
            return
        body = self._ub["body"]
        off = max(abs(a - b) for a, b in zip(q[3:], body[3:]))
        self._ub_blocked_s = self._ub_blocked_s + dt if off > self.BLOCKED_RAD else 0.0
        if self._ub_blocked_s >= self.BLOCKED_S:
            self._ub_yield = list((self._ub_goal or self._ub)["body"])        # the goal that pushed: not resumed
            self._ub = {**self._ub, "body": list(body[:3]) + q[3:]}
            self._ub_blocked_s = 0.0

    def _advance_upper_body(self, state, dt: float) -> None:
        """Rate-limit and clamp the arm/hand goal against the last applied targets (the measured pose on the first tick)."""
        goal = self._ub_goal
        if goal is None:
            return
        names = {"body": UPPER_BODY_JOINTS, "left": LEFT_HAND_JOINTS, "right": RIGHT_HAND_JOINTS}
        measured = dict(zip(state.joint_names, state.joint_pos)) if state is not None else {}
        out = {}
        for key, jn in names.items():
            if key not in goal:
                continue
            prev = self._ub[key] if self._ub is not None else [measured.get(n) for n in jn]
            if any(p is None for p in prev):
                raise ValueError(f"state does not report every {key} joint; refusing to move it")
            out[key], _events = clamp_joint_targets(jn, goal[key], prev, max(dt, 1e-3), self.limits)
        if self._ub_yield is not None:
            if "body" in goal and self._ub is not None and max(abs(a - b) for a, b in zip(goal["body"], self._ub_yield)) < 0.1:
                out["body"] = self._ub["body"]                 # still the goal that was blocked: stay where the arm is
            else:
                self._ub_yield = None
        self._ub = out

    # ---- Controller interface
    # ---- facing reference (BLOCKER-1)
    def _load_state(self):
        try:
            with open(self.facing_state_path) as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            return None, None, None
        def ident(v):
            return tuple(v) if isinstance(v, (list, tuple)) and len(v) == 2 else None
        try:
            y = d.get("yaw0")
            y = float(y) if y is not None else None
            y = y if y is not None and math.isfinite(y) else None
        except (TypeError, ValueError, AttributeError):
            return None, None, None
        return y, ident(d.get("deploy")), ident(d.get("cleared_deploy"))

    def _write_state(self, yaw0, deploy, cleared=None, now=0.0) -> None:
        if self.facing_state_path is None:
            return
        import os
        tmp = f"{self.facing_state_path}.tmp"
        os.makedirs(os.path.dirname(os.path.abspath(self.facing_state_path)), exist_ok=True)
        with open(tmp, "w") as fh:
            json.dump({"yaw0": yaw0, "deploy": None if deploy is None else list(deploy), "cleared_deploy": None if cleared is None else list(cleared),
                       "facing": self.yaw, "stamp_monotonic": now, "wall": time.time()}, fh)
        os.replace(tmp, self.facing_state_path)

    def confirm_deploy_restarted(self) -> None:
        """The operator restarted the SONIC deploy: the next ARM starts the policy, which fixes a NEW heading frame (yaw0 = IMU yaw then).
        The old reference is cleared AT ONCE (file and memory); the old deploy identity is kept as `cleared` so that a flag reused while the
        SAME deploy still runs is refused at ARM."""
        with self._lock:
            self._confirm_restart_locked()

    def _confirm_restart_locked(self) -> None:
        if True:
            cleared = self._deploy_id if self._deploy_id is not None else self._cleared_id
            try:                                            # MEDIUM-3: when the previous reference was written (the deploy must be newer)
                with open(self.facing_state_path) as fh:
                    w = json.load(fh).get("wall")
                self._prev_wall = float(w) if isinstance(w, (int, float)) and math.isfinite(w) else None
            except (OSError, ValueError, TypeError, AttributeError):
                self._prev_wall = None
            self._restart_confirmed, self._ref_why = True, None
            self._yaw0, self._deploy_id, self._cleared_id, self._ref_unknown = None, None, cleared, False
            self._no_imu_frame = False
            self.yaw = 0.0
            self._write_state(None, None, cleared)

    _prescan = None                          # (clock, deploy identity) found by prepare_arm
    PRESCAN_MAX_AGE_S = 3.0

    def prepare_arm(self) -> None:
        """Call WITHOUT the runtime lock, just before on_arm: the /proc scan for the deploy takes over a second in the busy runtime
        (2026-12-11: under the lock it stalled the control loop at every ARM, `watchdog:control_loop_stalled`)."""
        self._prescan = None
        if self.deploy_identity is not None:
            try:
                self._prescan = (self.clock(), self.deploy_identity())
            except Exception:  # noqa: BLE001 - on_arm scans again and reports it
                pass

    def _current_deploy(self):
        if self.deploy_identity is None:
            return None
        pre, self._prescan = self._prescan, None
        if pre is not None and 0.0 <= self.clock() - pre[0] <= self.PRESCAN_MAX_AGE_S:
            return None if pre[1] is None else tuple(pre[1])
        try:
            v = self.deploy_identity()
        except MultipleDeploys:
            raise
        except Exception:  # noqa: BLE001
            return None
        return tuple(v) if v is not None else None

    def _arm_check(self, now, state) -> tuple:
        """(yaw0 to use, deploy identity, error text). Never changes state."""
        imu = self._imu_yaw(state)
        need_imu = self.facing_state_path is not None or self.deploy_identity is not None
        st = getattr(state, "stamp", None)
        fresh = imu is not None and (st is None or not isinstance(st, (int, float)) or 0.0 <= now - st <= self.imu_max_age_s)
        if need_imu and not fresh:
            return None, None, "no fresh IMU yaw at ARM: the facing frame cannot be checked; ARM refused"
        try:
            dep = self._current_deploy()
        except MultipleDeploys as e:                       # P6 HIGH-3: which one owns the frame cannot be told
            return None, None, (f"{len(e.pids)} SONIC deploys are running (pids {', '.join(map(str, e.pids))}): stop all but one "
                                "(an old one may hang after O), restart the SONIC deploy, serve --deploy-restarted, then ARM")
        if self.deploy_identity is not None:
            if dep is None:
                return None, None, "SONIC deploy not found (/proc): cannot verify the facing frame: restart the SONIC deploy, then ARM"
            if self._yaw0 is not None and self._deploy_id is not None and dep != self._deploy_id:
                return None, None, ("the SONIC deploy is not the one this facing frame belongs to (it was restarted): restart serve with "
                                    "--deploy-restarted after restarting the SONIC deploy, then ARM")
            if self._yaw0 is None and self._cleared_id is not None and dep == self._cleared_id:
                return None, None, ("--deploy-restarted, but the SONIC deploy is the same process as before: restart the SONIC deploy, then ARM")
            if self._yaw0 is None and self._restart_confirmed and self.deploy_age is not None and not self.auto_deploy_restart:
                # P6 MEDIUM-3: --deploy-restarted must follow a REAL restart: a young deploy, newer than the previous reference
                try:
                    info = self.deploy_age(dep)
                except Exception:  # noqa: BLE001
                    info = None
                if info is None:
                    return None, None, "--deploy-restarted: the SONIC deploy's start time cannot be read (/proc): ARM refused"
                age, start_wall = info
                if not (0.0 <= age <= self.max_restart_age_s):
                    return None, None, (f"--deploy-restarted, but the SONIC deploy has been running for {age / 60:.0f} min (more than "
                                        f"{self.max_restart_age_s / 60:.0f} min): the deploy was not restarted: restart it, then ARM")
                if self._prev_wall is not None and start_wall <= self._prev_wall:
                    return None, None, ("--deploy-restarted, but the SONIC deploy is older than the previous facing reference: the deploy "
                                        "was not restarted: restart it, then ARM")
        return imu, dep, ""

    @staticmethod
    def _imu_yaw(state) -> float | None:
        try:
            from ..geometry import yaw_from_quat
            y = yaw_from_quat(state.imu.quat)
            return y if math.isfinite(y) else None
        except Exception:  # noqa: BLE001 - no IMU in this state: keep the open-loop facing
            return None

    def _auto_restart(self, now) -> None:
        """ARM, lock held: a deploy that differs from the one the facing frame belongs to (or no facing reference at all) is a restarted
        deploy: confirm it here, the age and 'newer than the previous reference' checks of _arm_check follow."""
        if not (self.auto_deploy_restart and self.deploy_identity is not None and self.facing_state_path is not None):
            return
        why = None
        if self._ref_unknown:
            why = "no usable facing reference"
        else:
            try:
                dep = self._current_deploy()
            except MultipleDeploys:
                return
            self._prescan = (self.clock(), dep)             # _arm_check reuses this scan (the /proc scan is slow under the lock)
            if dep is not None and self._yaw0 is not None and self._deploy_id is not None and dep != self._deploy_id:
                why = "the SONIC deploy was restarted"
        if why:
            self._confirm_restart_locked()
            self.last_auto_restart = (now, why)
            print(f"groot: {why}: treated as --deploy-restarted (new heading frame at this ARM)", file=__import__("sys").stderr, flush=True)

    def ready(self):
        if self.auto_deploy_restart and getattr(self, "_ref_unknown", False) and self.deploy_identity is not None:
            return True, "GR00T planner transport ready (facing reference will be set at ARM: deploy restart detected automatically)"
        if getattr(self, "_ref_unknown", False) and getattr(self, "_ref_why", None):
            return False, self._ref_why
        if getattr(self, "_ref_unknown", False):
            return False, ("facing reference unknown (no facing state file: the SONIC deploy may have been restarted): restart the SONIC "
                           "deploy, then ARM with the deploy-restarted confirmation (serve --deploy-restarted)")
        if self._fault:
            return False, self._fault
        if not self.enabled:
            return False, "GR00T adapter disabled (construct with enabled=True; untested on a robot)"
        if getattr(self, "identity_off", False):
            return True, ("GR00T planner transport ready - WARNING: DEPLOY IDENTITY CHECK OFF (groot.deploy_identity none = bench only): "
                          "a restarted SONIC deploy is NOT detected")
        return True, "GR00T planner transport ready"

    HEADING_SETTLE_S, HEADING_TOL = 1.5, math.radians(2.0)

    def set_deploy_heading(self, yaw: float | None, deploy) -> dict | None:
        """The reference the deploy says it uses (deploy_heading.py). Ours is replaced when it differs, and the facing target becomes
        the CURRENT heading, so the correction itself turns nothing. Not in the first HEADING_SETTLE_S after ARM: the start command makes
        the deploy take a new one, and the line has to arrive. None = nothing to say yet."""
        deg = lambda r: round(math.degrees(r), 1)
        with self._lock:
            now = self.clock()
            if self._yaw0 is None or deploy != self._deploy_id or (self._streaming and now - self._arm_t < self.HEADING_SETTLE_S):
                return None
            if yaw is None:
                return {"state": "unavailable", "why": "no console log of the running deploy (start it with `sonic --deploy`)"}
            diff = math.remainder(yaw - self._yaw0, 2 * math.pi)
            if abs(diff) <= self.HEADING_TOL:
                return {"state": "match", "deploy_deg": deg(yaw)}
            old = self._yaw0
            self._write_state(yaw, self._deploy_id, self._cleared_id, now)
            self._yaw0 = yaw
            imu = self._imu_yaw(self._last_state)
            if imu is not None:
                self.yaw, self._body_yaw = math.remainder(imu - yaw, 2 * math.pi), None
            self._sat_since, self._turn_credit = None, 0.0
            return {"state": "corrected", "deploy_deg": deg(yaw), "was_deg": deg(old), "diff_deg": deg(diff)}

    def on_arm(self, now, state):
        if not self.enabled:
            return
        with self._lock:
            self.hold.reset()
            self._auto_restart(now)
            if self._ref_unknown:
                raise RuntimeError(self.ready()[1])
            imu, dep, err = self._arm_check(now, state)
            if err:
                raise RuntimeError(err)
            self._fault, self._sat_since = None, None
            self.walk_mode = self.default_mode            # never arm into a special mode
            self._arm_t = self._last_turn_t = now
            self._resync_budget, self._resync_t, self._turn_credit = 0.0, None, 0.0
            self._cmd, self._last_send, self._last_step = (0.0, 0.0, 0.0), -math.inf, now
            if self._yaw0 is None and not self._no_imu_frame:  # this ARM starts the policy: its heading frame is the heading now
                if imu is None:
                    self._no_imu_frame = True             # open loop for this process (never yaw0 = 0 with an IMU used later)
                else:
                    self._write_state(imu, dep, None, now)     # LOW-A: the file first; memory only after the save succeeded
                    self._yaw0, self._deploy_id, self._cleared_id = imu, dep, None
                    self._restart_confirmed, self._prev_wall = False, None
                self.yaw = 0.0
            elif self._yaw0 is not None and imu is not None:   # re-arm: facing = the CURRENT heading in the deploy frame (no turn)
                self.yaw = math.remainder(imu - self._yaw0, 2 * math.pi)
            # (no IMU: self.yaw is kept as it is - never reset to 0 on a re-arm)
            self._walking = False
            self._synced = True
            self._posture = None
            if self.select_planner or self.start_control:
                self.tx.send(build_command_message(self.start_control, False, True))
                self.last_command = {"start": bool(self.start_control), "stop": False, "planner": True}
            self._stand_hold = False                      # re-armed (after the runtime's normal preflight): the stand hold ends
            self._idle_until = -math.inf
            self._streaming = True

    def step(self, now, dt, state, cmd):
        cmd = tuple(float(x) for x in cmd)
        if not all(math.isfinite(x) for x in cmd) or not (math.isfinite(dt) and dt >= 0):
            raise ValueError("groot step: non-finite command or dt")
        with self._lock:
            self._last_state = state
            joints = {} if state is None else dict(zip(state.joint_names, state.joint_pos))
            if "left_knee_joint" in joints and "right_knee_joint" in joints:
                self._knees = (self._knees + [(joints["left_knee_joint"], joints["right_knee_joint"])])[-4:]
            if self.walk_wz_max is not None and (self._walking or math.hypot(cmd[0], cmd[1]) >= self.wh_start - 1e-6):
                # turning hard while walking made the policy take huge steps and almost fall (operator, 2026-12-14)
                cmd = (cmd[0], cmd[1], max(-self.walk_wz_max, min(self.walk_wz_max, cmd[2])))
            if self.enabled and self._streaming:
                self._cmd, self._last_step = cmd, now
                if abs(cmd[2]) > self.turn_eps:
                    self.yaw = math.remainder(self.yaw + cmd[2] * dt, 2 * math.pi)
                    self._last_turn_t = now
                    # lead built by COMMANDED turns is explained (the robot lags the reference): removing it is free for the re-sync budget
                    self._turn_credit = max(-self.max_facing_lead, min(self.max_facing_lead, self._turn_credit + cmd[2] * dt))
                imu = self._imu_yaw(state) if self._yaw0 is not None else None
                if imu is None:
                    self._body_yaw = None
                else:
                    now_yaw = math.remainder(imu - self._yaw0, 2 * math.pi)
                    prev = now_yaw if self._body_yaw is None else self._body_yaw
                    self._body_yaw = math.remainder(prev + math.remainder(now_yaw - prev, 2 * math.pi) * min(1.0, dt / self.FOLLOW_TAU_S), 2 * math.pi)
                if imu is not None:                       # MEDIUM-6: the facing target leads the measured heading by at most max_facing_lead
                    meas = math.remainder(imu - self._yaw0, 2 * math.pi)
                    lead = math.remainder(self.yaw - meas, 2 * math.pi)
                    sat = abs(lead) >= self.max_facing_lead - 1e-6
                    if abs(cmd[2]) > self.turn_eps:               # clamp only while the operator turns: with no turn command the
                        self.yaw = math.remainder(meas + max(-self.max_facing_lead, min(self.max_facing_lead, lead)), 2 * math.pi)
                        # facing is never moved, so a wrong frame cannot drag the target around forever (P4 BLOCKER-A spin)
                    if sat and abs(cmd[2]) <= self.turn_eps:      # BLOCKER-A (c): saturated with no turn command = a wrong frame
                        self._sat_since = now if self._sat_since is None else self._sat_since
                        if now - self._sat_since >= 1.0:
                            # keep the facing LAST SENT (its frame may be wrong, so the "measured heading" is not safe to send). With a
                            # CORRECT frame the robot finishes at most the clamp lead (<= max_facing_lead) and stands; with a WRONG frame
                            # (P6 HIGH-1) the deploy may still complete the frame offset (up to pi): that is why ARM refuses an unchecked
                            # reference (no deploy identity, two deploys, an old deploy after --deploy-restarted). On a gantry (the robot
                            # cannot turn) the fault fires after every released turn key: fail safe.
                            self._fault = ("facing lead saturated for 1 s with no turn command (wrong facing frame?): stand hold; "
                                           "restart the SONIC deploy and serve --deploy-restarted, then ARM")
                            self._enter_stand_hold(now)
                    else:
                        self._sat_since = None
                    if self.facing_resync and not self._fault and self._streaming:
                        self._facing_resync_step(now, dt, state, cmd, meas)
                else:
                    self._resync_t = None
                self._lower_step(now)
                self._yield_arms(state, now)
                self._advance_upper_body(state, dt)
                self._advance_steady(state, dt)
        if self._thread is None:
            self.pump(now)
        return {"sent": self.sent, "yaw": self.yaw, "planner": self.last_planner, "command_msg": self.last_command}

    FOLLOW_MAX, FOLLOW_TAU_S = math.radians(30), 0.4     # heading follow: largest correction, low-pass time
    RESYNC_HOLD_S = 0.3      # after the last turn command: the robot lags the reference by up to the lead and finishes that part of the turn
    RESYNC_ARM_S = 3.0       # after ARM: BLOCKER-A (wrong frame) detection runs untouched
    RESYNC_RATE = 1.0        # rad/s: the target approaches the measured heading no faster than this (smooth, never a jump)
    RESYNC_DEADBAND = 0.03   # rad: IMU noise is not tracked
    RESYNC_BUDGET = 0.75     # rad of corrections (leaky, RESYNC_LEAK rad/s) before the wrong-frame fault
    RESYNC_LEAK = 0.02

    def _facing_resync_step(self, now, dt, state, cmd, meas) -> None:
        """Lock held. Called every streaming step with a known yaw0 and an IMU yaw (meas = heading in the deploy frame)."""
        last, self._resync_t = self._resync_t, now
        if last is not None and now > last:
            self._resync_budget = max(0.0, self._resync_budget - self.RESYNC_LEAK * (now - last))
        if abs(cmd[0]) > self.move_eps or abs(cmd[1]) > self.move_eps:
            return                                         # walking: gait sway moves the heading; the lead is left as it is (as without the flag)
        if abs(cmd[2]) > self.turn_eps or now - self._last_turn_t < self.RESYNC_HOLD_S or now - self._arm_t < self.RESYNC_ARM_S:
            return
        st = getattr(state, "stamp", None)
        if isinstance(st, (int, float)) and not (0.0 <= now - st <= self.imu_max_age_s):
            return                                         # stale IMU: hold the facing as it is
        lead = math.remainder(self.yaw - meas, 2 * math.pi)
        if abs(lead) < self.RESYNC_DEADBAND or abs(lead) >= 0.9 * self.max_facing_lead or dt <= 0:
            return                                         # near saturation: leave it to the BLOCKER-A timer
        step = min(abs(lead), self.RESYNC_RATE * dt)
        self.yaw = math.remainder(self.yaw - math.copysign(step, lead), 2 * math.pi)
        sgn = math.copysign(1.0, lead)                     # lead > 0: the target is ahead of the robot (a commanded turn it has not finished)
        free = min(step, max(0.0, self._turn_credit * sgn))
        self._turn_credit -= sgn * free
        self._resync_budget += step - free                 # only UNEXPLAINED corrections (no commanded turn behind them) count
        if self._resync_budget > self.RESYNC_BUDGET:
            self._fault = ("facing re-sync keeps moving the target with no turn command (wrong facing frame?): stand hold; "
                           "restart the SONIC deploy and serve --deploy-restarted, then ARM")
            self._enter_stand_hold(now)

    def idle(self, now, state):
        """Every tick while disarmed: drives the post-STOP IDLE burst when there is no sender thread."""
        self._last_state = state
        if self._hold_arms:
            with self._lock:
                if self._lower is not None:                  # "arms down" while disarmed: the same slow lowering
                    t0 = self._lower_t
                    self._lower_step(now)
                    if self._lower is not None and self.limits is not None:
                        self._advance_upper_body(state, 0.0 if t0 is None else max(0.0, min(0.1, now - t0)))
                self._yield_arms(state, now)
        if self._thread is None:
            self.pump(now)

    def on_disarm(self, now, reason):
        with self._lock:
            self._enter_stand_hold(now)
            self._hold_reason = str(reason)

    def stop(self, now):
        self.on_disarm(now, "stop")

    def emergency_stop(self, now):
        self.on_disarm(now, "emergency")

    def damp(self, now):
        """Never sends the deploy's stop control (command stop=1, keyboard O: the policy exits, the robot is cut loose and SONIC cannot get
        up after a fall). Since 2026-11-27 this holds even with allow_control_stop=True (kept only for API compatibility): stand hold."""
        with self._lock:
            self._enter_stand_hold(now)
        return "not supported: stand hold instead (IDLE streamed); the deploy's stop control is never sent by this layer"

    def fault(self):
        return self._fault

    def clear_fault(self) -> str | None:
        """Operator action (Reset STOP, disarmed): forget a latched stall / sender fault so that arming can be tried again. Never while streaming.
        Returns the fault that was cleared."""
        with self._lock:
            if self._streaming:
                return None
            old, self._fault = self._fault, None
            return old

    def status(self):
        return {"message_hold": self.hold.enabled, "message_clock": self.hold.command_clock, "name": self.name, "enabled": self.enabled, "sent": self.sent, "streaming": self._streaming,
                "stand_hold": self._stand_hold, "stand_on_disarm": self.stand_on_disarm, "hold_reason": getattr(self, "_hold_reason", None),
                "walk_mode": self.walk_mode, "min_walk_speed": self.min_walk_speed, "start_control": bool(self.start_control),
                "walk_hysteresis": {"enabled": self.wh_enabled, "start_speed": self.wh_start, "continue_speed": self.wh_continue},
                "walk_hold_s": self.wh_hold_s,
                "lateral": getattr(self, "lateral", None),        # robot branch option; None = not configured in this tree
                "upper_body": self._ub is not None,
                "yaw": self.yaw, "cmd": list(self._cmd), "step_deadline_s": self.step_deadline, "fault": self._fault,
                "deploy_identity": "off" if getattr(self, "identity_off", False) else ("proc" if self.deploy_identity is not None else None)}

    def close(self):
        """Explicit shutdown (the process is ending): the sender stops; the deploy falls back to IDLE after its 1 s planner timeout."""
        self._stand_hold = False
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        try:
            self.tx.close()
        except Exception:  # noqa: BLE001
            pass


class MultipleDeploys(RuntimeError):
    """More than one SONIC deploy process matches (P6 HIGH-3): the frame owner cannot be told."""

    def __init__(self, pids):
        self.pids = tuple(pids)
        super().__init__(f"{len(self.pids)} SONIC deploys running: pids {', '.join(map(str, self.pids))}")


def find_deploy(names=("g1_deploy", "gear_sonic_deploy"), proc="/proc"):
    """The single running deploy's (pid, starttime) (see find_deploys), None when there is none; raises MultipleDeploys for more than one."""
    found = find_deploys(names, proc)
    if len(found) > 1:
        raise MultipleDeploys([p for p, _ in found])
    return found[0] if found else None


def deploy_start(ident, proc="/proc"):
    """(age_s, start_wall) of the deploy process `ident` = (pid, starttime ticks), from /proc/uptime, /proc/stat btime and CLK_TCK; None if
    unreadable or the pid now has another start time (P6 MEDIUM-3)."""
    import os
    try:
        pid, start = int(ident[0]), int(ident[1])
        with open(f"{proc}/{pid}/stat") as fh:
            st = fh.read()
        if int(st[st.rindex(")") + 2:].split()[19]) != start:
            return None
        with open(f"{proc}/uptime") as fh:
            up = float(fh.read().split()[0])
        btime = None
        with open(f"{proc}/stat") as fh:
            for line in fh:
                if line.startswith("btime "):
                    btime = float(line.split()[1])
        tck = float(os.sysconf("SC_CLK_TCK")) if hasattr(os, "sysconf") else 100.0
        if btime is None or tck <= 0:
            return None
        return up - start / tck, btime + start / tck
    except (OSError, ValueError, IndexError, TypeError):
        return None


def find_deploys(names=("g1_deploy", "gear_sonic_deploy"), proc="/proc"):
    """ALL running SONIC deploys as [(pid, starttime)] by pid, from a /proc scan (starttime = field 22 of /proc/<pid>/stat, clock ticks
    since boot: a restarted deploy has a new pair). [] when none is found or /proc is not readable (e.g. a
    container without --pid host: then ARM is refused by GrootPlannerController.deploy_identity). Match: the basename of argv[0] starts with
    one of `names`. Not `pgrep -x` (comm is cut at 15 chars)."""
    import os
    try:
        pids = sorted((d for d in os.listdir(proc) if d.isdigit()), key=int)
    except OSError:
        return []
    me = os.getpid()
    found = []
    for d in pids:
        if int(d) == me:
            continue
        try:
            with open(f"{proc}/{d}/cmdline", "rb") as fh:
                argv = fh.read().split(b"\0")
            exe = os.path.basename(argv[0].decode(errors="replace")) if argv and argv[0] else ""
            if not any(exe.startswith(n) for n in names):     # the EXECUTABLE, not any argument (a launcher, an editor, `tail -f
                continue                                      # .../gear_sonic_deploy/...` must never become the deploy identity)
            with open(f"{proc}/{d}/stat") as fh:
                st = fh.read()
            start = int(st[st.rindex(")") + 2:].split()[19])
            found.append((int(d), start))
        except (OSError, ValueError, IndexError):
            continue
    return found
