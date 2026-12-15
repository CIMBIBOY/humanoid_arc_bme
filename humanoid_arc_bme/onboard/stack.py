"""RobotStack: the whole onboard chain behind two calls, `say(text)` and `step(frame, dt)`.

    sensors -> perception (detector -> scene) -> TaskExecutor -> PipelineRunner (guard, costmap, caps) -> base command
                                                          \\-> arm / hand joint targets

The stack OUTPUTS a tightened base command and arm targets; the runtime (operator loop, GR00T controller, S1) applies
them. The same object runs against the CPU simulator, Isaac and the real robot: only the SensorFrame source differs.
"""

from __future__ import annotations

import json
import os
import dataclasses
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from humanoid_arc_bme.onboard.command.grammar import LocalGrammarParser
from humanoid_arc_bme.onboard.command.types import Command
from humanoid_arc_bme.onboard.perception.scene import SceneObject, build_scene
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame, LocalizerEstimate, SemanticsModel
from humanoid_arc_bme.onboard.pipeline.manipulation.grasp_analytic import AnalyticGraspProposer
from humanoid_arc_bme.onboard.pipeline.perception.lidar import LidarFrame
from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner, RunnerConfig, TickInput
from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics
from humanoid_arc_bme.onboard.sensors.own_body import shared as shared_body
from humanoid_arc_bme.onboard.task.arm_task import ArmPickPlace, ArmTargets
from humanoid_arc_bme.onboard.task.executor import ExecutorConfig, TaskExecutor, TaskObservation, TaskStatus

ZERO = (0.0, 0.0, 0.0)
JOINTS_MAX_AGE_S = 0.25   # a joint state older than this is not used to correct the camera (fail closed)


def _pose_list(p):
    """Diagnostics only: [x, y, yaw] from a pose tuple or a LocalizerEstimate-like object."""
    try:
        return [round(float(v), 3) for v in p]
    except TypeError:
        pass
    try:
        q = getattr(p, "pose", p)
        pos = getattr(q, "position")
        yaw = getattr(q, "yaw", None)
        return [round(float(pos[0]), 3), round(float(pos[1]), 3), None if yaw is None else round(float(yaw), 3)]
    except Exception:  # noqa: BLE001
        return [str(p)[:80]]


def _jsonable(v):
    """Diagnostics only: a JSON-safe copy (string keys, plain numbers) of a status dict."""
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    try:
        return float(v)
    except Exception:  # noqa: BLE001
        return str(v)


@dataclass(frozen=True)
class SensorFrame:
    stamp: float
    down_depth: DepthFrame | None
    rgb: np.ndarray | None = None
    lidar: LidarFrame | None = None
    pose: LocalizerEstimate | None = None
    roll: float = 0.0
    pitch: float = 0.0
    joints: dict | None = None           # measured joints by name (waist, arms, hands)
    base_speed: float = 0.0              # m/s, measured (or commanded) planar speed
    safe: bool = True                    # estop clear and the runtime's own safety checks pass
    head_depth: DepthFrame | None = None  # forward-looking depth camera (door handle); None = use down_depth
    held: bool = True                    # the operator's HOLD input (hold-to-run); the door skill pauses while it is released
    joints_stamp: float | None = None    # time of that joint state on the frame's clock; None = unknown (not checked for age)
    yaw_rate: float | None = None        # IMU yaw rate (gyro z, rad/s) of a fresh state; None = unknown (the executor's settle gate then uses the pose)
    hand_tau: tuple | None = None        # ((left 7), (right 7)) measured Dex3 joint torque, N m, g1_layout order (HandState_ tau_est); None = not reported.
                                         # Input of manipulation/contact.ContactEstimator


@dataclass(frozen=True)
class StackOutput:
    base: tuple[float, float, float]     # (vx, vy, wz) after the pipeline runner: hand to S1 / the controller
    arm: ArmTargets | None               # joint targets, or None = leave the upper body to the planner
    status: TaskStatus
    safety: str = "ok"                   # runner level: ok | slow | stop
    reasons: tuple[str, ...] = ()
    scene: tuple[SceneObject, ...] = ()
    info: str = ""
    posture: tuple | None = None         # lowered posture requested by a pick (controller.set_posture), None = standing
    brake: bool = False                  # arrival brake: the runtime zeroes its command ramp at once (IDLE next tick)


def default_runner_config() -> RunnerConfig:
    """The profile for a robot with a down-tilted depth camera and a Livox lidar, no neck camera."""
    return RunnerConfig(guard_camera="down", max_range=1.0, require_lidar=False)


class RobotStack:
    def __init__(self, semantics: SemanticsModel | None = None, arm: ArmPickPlace | None = None,
                 runner: PipelineRunner | None = None, executor_cfg: ExecutorConfig | None = None,
                 parser: LocalGrammarParser | None = None, perception_period_s: float = 0.2, max_scene_age_s: float = 0.6, door=None,
                 walk_profile=None, behaviour=None):
        self.behaviour = behaviour                      # optional behaviour.client.SubModeReporter: grab / walk changes to the supervisor
        self.semantics = semantics if semantics is not None else NullSemantics()
        self.runner = runner if runner is not None else PipelineRunner(
            default_runner_config(), semantics=self.semantics, proposer=AnalyticGraspProposer(seed=0))
        self.executor = TaskExecutor(arm, executor_cfg, door=door, walk_profile=walk_profile)
        self.parser = parser if parser is not None else LocalGrammarParser()
        self.period, self.max_scene_age = float(perception_period_s), float(max_scene_age_s)
        self._scene: tuple[SceneObject, ...] = ()
        self._scene_t = -math.inf
        self._last_percept = -math.inf
        self._safety, self._reasons = "ok", ()
        self._cands: Sequence = ()
        self._last_stamp: float | None = None
        self._sensor_t = {"lidar": -math.inf, "camera": -math.inf}   # stamp of the newest frame of each obstacle sensor the guard was given
        self._guard_t = -math.inf                                      # stamp of the last tick in which the guard (runner) ran
        self._guard_off = False                                        # that tick was a grab: the runner's stop and caps did not apply
        self.body = shared_body()                       # the robot's own body, one per process (held object included)
        self.body.clear_held_object()                   # a new stack holds nothing yet (the executor sets it after a grasp)
        self._body_tracker = self.body.tracker()

    # ---------------------------------------------------------------- perception
    def _perceive(self, f: SensorFrame) -> None:
        if f.down_depth is None or f.stamp - self._last_percept < self.period:
            return
        self._last_percept = f.stamp
        try:
            dets = self.semantics.detect(f.rgb, f.down_depth)
            self._scene = tuple(build_scene(dets, f.rgb, f.down_depth))
            self._scene_t = f.stamp
        except Exception:  # noqa: BLE001 - perception must never take the loop down: no scene = nothing seen
            self._scene, self._scene_t = (), -math.inf

    def _fresh_scene(self, stamp: float) -> tuple[SceneObject, ...]:
        return self._scene if stamp - self._scene_t <= self.max_scene_age else ()

    @staticmethod
    def _xyyaw(f: SensorFrame):
        e = f.pose
        if e is None or not e.healthy:
            return None
        return (e.pose.position[0], e.pose.position[1], e.pose.yaw())

    def grabbing(self) -> bool:
        fn = getattr(self.executor, "grabbing", None)
        return bool(fn()) if fn is not None else False

    def _obs(self, f: SensorFrame) -> TaskObservation:
        # a stop that still lets the robot turn (runner reason turn_only) does not block an in-place TURN phase (c2g_sonic_m3: the stop of a
        # wall ahead while turning away from it counted as 'blocked'); a go/approach phase is still blocked by it
        turning_ok = "turn_only" in self._reasons and getattr(self.executor, "_phase", "") == "turn"
        return TaskObservation(f.stamp, self._xyyaw(f), self._fresh_scene(f.stamp), f.joints, f.base_speed,
                               self._safety == "stop" and not turning_ok and not self.grabbing(), f.safe, tuple(self._cands),
                               f.head_depth if f.head_depth is not None else f.down_depth, f.roll, f.pitch, f.held, f.pose,
                               self._gap(), f.yaw_rate, self._cells(), self._scene_t if self._fresh_scene(f.stamp) else None)

    def _cells(self):
        """Occupied cost-map cells ahead for the executor's local avoidance (only when it is enabled; None = none / no healthy map)."""
        if not getattr(self.executor.cfg, "avoid_enabled", False):
            return None
        try:
            return self.runner.local_cells(max(1.6, float(self.executor.cfg.avoid_lookahead_m) + 0.2))
        except Exception:  # noqa: BLE001 - steering hint only
            return None

    def _gap(self):
        """Doorway gap ahead from the runner's costmap (None without a healthy map)."""
        try:
            return self.runner.costmap.gap_ahead()      # None while the map was never updated
        except Exception:  # noqa: BLE001 - steering hint only
            return None

    @property
    def safety(self) -> str:
        """The pipeline runner's level on the last tick: ok | slow | stop."""
        return self._safety

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(self._reasons)

    def safety_status(self, now: float | None = None, fresh_s: float = 1.0) -> dict:
        """Is the obstacle guard armed, on which sensors, and since when it is not? For the page and the video's status strip.
        label: "ARMED (lidar+camera)" | "ARMED (camera only, no lidar)" | "ARMED (lidar only)" | "OFF (grab)" | "NO SENSOR (stops)" | "NOT STARTED".
        A sensor counts when the guard was given one of its frames within `fresh_s` of `now` (default: the newest stamp seen). Grab is the only
        switch-off (grabbing(): executor.grabbing(), reported to the supervisor as sub-mode and to the runtime's obstacle stage, which stands aside);
        a guard that stops (level stop, no sensor, fail-closed) is still ARMED: it is doing its job."""
        t = max(self._guard_t, *self._sensor_t.values()) if now is None else float(now)
        src = [k for k, v in self._sensor_t.items() if t - v <= fresh_s]
        if self._guard_t == -math.inf:
            armed, label = False, "NOT STARTED"
        elif self._guard_off or self.grabbing():
            armed, label = False, "OFF (grab)"
        elif not src:
            armed, label = True, "NO SENSOR (stops)"
        elif src == ["lidar"]:
            armed, label = True, "ARMED (lidar only)"
        elif src == ["camera"]:
            armed, label = True, "ARMED (camera only, no lidar)"
        else:
            armed, label = True, "ARMED (lidar+camera)"
        return {"armed": armed, "label": label, "level": self._safety, "reasons": list(self._reasons), "sources": src,
                "mode": "grab" if self._guard_off or self.grabbing() else "walk"}

    def scene(self, stamp: float) -> tuple[SceneObject, ...]:
        """The newest scene if it is fresh at `stamp`, else nothing."""
        return self._fresh_scene(stamp)

    # ---------------------------------------------------------------- operator input
    def parse(self, text: str) -> Command:
        return self.parser.parse(text)

    def say(self, text: str, f: SensorFrame) -> TaskStatus:
        """Parse one sentence and hand it to the executor. Stop is honoured before anything else."""
        return self.command(self.parser.parse(text), f)

    def command(self, cmd: Command, f: SensorFrame) -> TaskStatus:
        self._perceive(f)   # a command sees the newest frame
        return self.executor.submit(cmd, self._obs(f))

    def update_route(self, cmd: Command, f: SensorFrame, why: str = "", anchor=None) -> tuple:
        """Seamless swap of the running continuous route (executor.update_route): (True, "") or (False, reason); nothing changes on False."""
        self._perceive(f)
        return self.executor.update_route(cmd, self._obs(f), why, anchor)

    def can_swap_route(self) -> str:
        return self.executor.can_swap_route()

    def stop(self, why: str = "stop") -> None:
        self.executor.stop(why)

    def reset_perception(self) -> None:
        """Start perception from "nothing known": runner (map, memory, pose gate, stamp history), scene and grasp candidates. Called when the
        robot is armed again: it may have been carried or pushed while disarmed, and a disarmed gap longer than the runner's stamp-jump
        limit would otherwise latch `bad_stamp` and keep the robot stopped for good."""
        self.runner.reset()
        self._scene, self._scene_t, self._last_percept, self._cands = (), -math.inf, -math.inf, ()
        self._body_tracker.reset()
        self._safety, self._reasons = "ok", ()

    def _lidar_in_body(self, f: SensorFrame):
        """(lidar frame, own-body shapes). With the runner's lidar_waist_correct the lidar points are re-expressed with the measured waist. The
        shapes (sensors/own_body: the robot's links from the measured joints, grown by speed x latency, plus the held object) go to the runner,
        which masks the robot itself from the camera and the lidar with them. Without joints both are skipped (no mask: the guard then sees
        the robot's own body and stops, never the reverse). A failure of either drops the lidar for this tick (the runner then treats it as
        missing: fail closed with require_lidar)."""
        rc = getattr(self.runner, "cfg", None)
        lidar = f.lidar
        if rc is None or not f.joints:
            return lidar, None
        try:
            from humanoid_arc_bme.onboard.g1_layout import WAIST_JOINTS
            from humanoid_arc_bme.onboard.sensors.self_model import waist_correct

            h = float(getattr(self.executor.cfg, "pelvis_height_m", 0.78))
            if lidar is not None and getattr(rc, "lidar_waist_correct", False) and all(n in f.joints for n in WAIST_JOINTS):
                lidar = LidarFrame(lidar.stamp, waist_correct(lidar.points, [f.joints[n] for n in WAIST_JOINTS], h), lidar.n_invalid)
            return lidar, self._body_tracker.update(f.joints, h, f.stamp if f.joints_stamp is None else f.joints_stamp)
        except Exception:  # noqa: BLE001
            return None, None                         # fail closed: no lidar this tick and no self mask (stops on the robot's own body at worst)

    def set_held_object(self, shape: str, size, hand: str = "right", offset=(0.0, 0.0, 0.0)) -> None:
        """The robot carries an object: it is part of the body for every guard from now on (sensors/own_body.OwnBody.set_held_object)."""
        self.body.set_held_object(shape, size, hand, offset)

    def clear_held_object(self) -> None:
        self.body.clear_held_object()

    def _camera_in_body(self, f: SensorFrame) -> DepthFrame | None:
        """The down depth frame with its pose re-expressed with the MEASURED waist (the camera is rigid with the torso; cam_to_body is for the
        waist at zero; roll/pitch come from the pelvis IMU). Same maths as self_model.waist_correct applied to the pose:
        R' = M R, p' = M (p - h) + t + h with M = R_w R_0^T, t = t_w - M t_0, h = (0, 0, pelvis height).
        FAIL CLOSED: with camera_waist_correct on, missing / incomplete / non-finite / stale joints (or any error) give None (the runner then
        reports no_down_depth, speed cap 0); no correction is ever invented. Off: the frame unchanged."""
        d = f.down_depth
        rc = getattr(self.runner, "cfg", None)
        if d is None or rc is None or not getattr(rc, "camera_waist_correct", False):
            return d
        try:
            from humanoid_arc_bme.onboard.g1_layout import WAIST_JOINTS
            from humanoid_arc_bme.onboard.pipeline.interfaces import Pose
            from humanoid_arc_bme.onboard.pipeline.perception.sensing import matrix_to_quat
            from humanoid_arc_bme.onboard.sensors.self_model import _torso, _torso0

            if not f.joints or not all(n in f.joints for n in WAIST_JOINTS):
                return None
            if f.joints_stamp is not None and not (0.0 <= f.stamp - float(f.joints_stamp) <= JOINTS_MAX_AGE_S):
                return None                                   # stale (or from the future): not a measurement of NOW
            q = np.array([float(f.joints[n]) for n in WAIST_JOINTS])
            if not np.all(np.isfinite(q)):
                return None
            if float(np.max(np.abs(q))) < 1e-3:
                return d
            h = np.array([0.0, 0.0, float(getattr(self.executor.cfg, "pelvis_height_m", 0.78))])
            R0, t0 = _torso0()
            Rq, tq = _torso(q)
            M = Rq @ R0.T
            t = tq - M @ t0
            pose = d.cam_to_body
            p = M @ (np.asarray(pose.position, float) - h) + t + h
            return dataclasses.replace(d, cam_to_body=Pose(tuple(float(v) for v in p), matrix_to_quat(M @ pose.rotation_matrix())))
        except Exception:  # noqa: BLE001
            return None

    # ---------------------------------------------------------------- one control tick
    def step(self, f: SensorFrame, dt: float) -> StackOutput:
        """Never raises. On any internal fault the base command is zero and the arm holds its last targets."""
        try:
            if self.behaviour is not None:
                self.behaviour.report(self.grabbing())          # non-blocking; only changes are sent
            if getattr(self.executor, "_phase", "") == "grasp_obj" and self.executor.busy():
                # arm motion: the target is fixed and no guard applies (grabbing), so detection and the runner are skipped. They took
                # over 1 s per step on the robot, and the arm target moved 9 times in 15 s (2026-12-15): the pick timed out.
                out = self.executor.tick(self._obs(f), dt)
                self._guard_t, self._guard_off = f.stamp, True
                return StackOutput((0.0, 0.0, 0.0), out.arm, out.status, "ok", (), self._fresh_scene(f.stamp), out.info,
                                   getattr(out, "posture", None), bool(getattr(out, "brake", False)))
            self._perceive(f)
            out = self.executor.tick(self._obs(f), dt)
            self.runner.set_approach(out.approach)
            if hasattr(self.runner, "set_skill_exemption"):
                self.runner.set_skill_exemption(self.executor.skill_exemption())
            held = self.executor.held_object() if hasattr(self.executor, "held_object") else None
            if held != getattr(self, "_held_set", None):            # the object in the hand is part of the body for every guard
                if held is None:
                    self.clear_held_object()
                else:
                    self.set_held_object(*held)
                self._held_set = held
            if hasattr(self.runner, "set_speed_permit"):
                self.runner.set_speed_permit(getattr(self.executor, "permit", None))   # None: the runner's own envelope
            want = out.want_grasp
            if want != self.runner.grasp_request:
                if want is None:
                    self.runner.end_grasp()
                else:
                    self.runner.start_grasp(want)
            lidar, self_pts = self._lidar_in_body(f)
            self._guard_t, self._guard_off = f.stamp, self.grabbing()
            if lidar is not None:
                self._sensor_t["lidar"] = f.stamp
            if f.down_depth is not None:
                self._sensor_t["camera"] = f.stamp
            r = self.runner.tick(TickInput(f.stamp, None, self._camera_in_body(f), f.pose, f.roll, f.pitch, f.rgb, out.base, lidar, self_pts))
            self._safety, self._reasons = r.safety.level, r.safety.reasons
            self.stop_detail = getattr(r, "stop_detail", None)
            self._cands = r.grasp_candidates
            guarded = out.base if self.grabbing() else r.command_out          # grabbing: the runner's stop and caps do not apply
            base = self.executor.apply_floor(guarded) if hasattr(self.executor, "apply_floor") else tuple(guarded)
            self.executor.last_guard_out = tuple(base)          # for the executor's no-motion message (R27)
            _tl = os.environ.get("HAB_TICK_LOG")                 # diagnostics only: one JSON line per stack tick (executor branch + internals + every command stage)
            if _tl:
                try:
                    with open(_tl, "a") as _f:
                        _f.write(json.dumps({"t": round(float(f.stamp), 3), "pose": _pose_list(f.pose), "why": getattr(self.executor, "why", ""),
                                             "phase": getattr(self.executor, "_phase", ""), "trace": _jsonable(getattr(self.executor, "line_trace", None)),
                                             "avoid": _jsonable(getattr(self.executor, "avoid_status", None)), "exec": [round(float(v), 3) for v in out.base],
                                             "runner": [round(float(v), 3) for v in r.command_out], "floored": [round(float(v), 3) for v in base],
                                             "safety": str(r.safety.level), "reasons": list(r.safety.reasons)[:5],
                                             "stop_detail": _jsonable(getattr(r, "stop_detail", None)), "yaw_rate": getattr(f, "yaw_rate", None)}, default=str) + "\n")
                except Exception as _e:  # noqa: BLE001 - diagnostics must never affect control
                    try:
                        with open(_tl, "a") as _f:
                            _f.write(json.dumps({"t": round(float(f.stamp), 3), "log_error": repr(_e)[:200]}) + "\n")
                    except Exception:  # noqa: BLE001
                        pass
            self.dbg = (tuple(float(v) for v in out.base), tuple(float(v) for v in r.command_out), tuple(float(v) for v in base), str(getattr(out.status, 'message', ''))[:90])   # diagnostics only: executor / runner / floored command
            return StackOutput(tuple(base), out.arm, out.status, r.safety.level, tuple(r.safety.reasons),
                               self._fresh_scene(f.stamp), out.info, getattr(out, "posture", None), bool(getattr(out, "brake", False)))
        except Exception as exc:  # noqa: BLE001
            self.executor.stop(f"internal error: {type(exc).__name__}")
            self._safety, self._reasons = "stop", (f"exception:{type(exc).__name__}",)
            return StackOutput(ZERO, self.executor._arm_hold(None), self.executor.status, "stop", self._reasons)
