"""AutonomyLoop: runs the RobotStack beside the operator runtime and hands its commands to it.

    sensors -> SensorHub -> RobotStack.step -> base command -> runtime.set_external_cmd   (mode "ros")
                                            -> arm / hand targets -> controller.set_upper_body

The runtime stays in charge: nothing moves unless the operator armed it and keeps the HOLD input pressed (the external
command is honoured only then), S1 clamps the base command, the supervisor's deadman / tilt / stale-state trips stop
everything. Autonomy adds one more rule: a disarm, a STOP or a trip cancels the running task, and re-arming never resumes it.
"""

from __future__ import annotations

import dataclasses
import threading
import time

from humanoid_arc_bme.onboard.stack import RobotStack

ZERO = (0.0, 0.0, 0.0)


class AutonomyLoop:
    def __init__(self, runtime, stack: RobotStack, hub, controller=None, hz: float = 20.0, clock=time.monotonic):
        if not hz >= 5.0:
            raise ValueError("hz >= 5")
        self.rt, self.stack, self.hub, self.ctrl = runtime, stack, hub, controller
        self.period, self.clock = 1.0 / hz, clock
        self._last = None
        self.lock = threading.Lock()          # shared with the command gateway: held while the stack steps
        self.latest = None                    # newest SensorFrame (for the gateway; read without the lock)
        self._armed_before = False
        self._last_stop_logged = None
        self.last_error = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def say(self, text: str):
        """Parse and submit one sentence (the same path as the gateway's confirm). Needs a fresh frame."""
        f = self.hub.frame(self.clock(), self.rt.state)
        if f is None:
            return None
        with self.lock:
            return self.stack.say(text, f)

    def tick(self) -> None:
        """One cycle. Never raises: a fault cancels the task and zeroes the external command."""
        now = self.clock()
        dt = self.period if self._last is None else max(1e-3, min(0.5, now - self._last))
        self._last = now
        try:
            armed = bool(self.rt.sup.armed)
            if self._armed_before and not armed:
                with self.lock:
                    why = getattr(self.rt.sup, "disarm_detail", None) or getattr(self.rt.sup, "reason", None)
                    self.stack.stop(f"disarmed ({why})" if why else "disarmed")   # a disarm ends the task (cause in the status, R22 d)
                    ex = getattr(self.stack, "executor", None)
                    if ex is not None and hasattr(ex, "clear_door_arm"):
                        ex.clear_door_arm()                     # the controller released the upper body to SONIC
            if armed and not self._armed_before and hasattr(self.stack, "reset_perception"):
                with self.lock:
                    self.stack.reset_perception()               # re-armed: nothing seen before the disarm is trusted
            self._armed_before = armed
            ex = getattr(self.stack, "executor", None)
            if armed and getattr(self.rt, "mode", "ros") != "ros" and ex is not None and hasattr(ex, "busy") and ex.busy():
                with self.lock:                                 # the operator took over (teleop / waypoints): the task ends here
                    self.stack.stop(f"input mode changed to {self.rt.mode}")
                if hasattr(self.rt, "set_skill_permit"):
                    self.rt.set_skill_permit(None)
            frame = self.hub.frame(now, self.rt.state, safe=armed and not self.rt.fault)
            if frame is not None and hasattr(frame, "held"):
                frame = dataclasses.replace(frame, held=bool(getattr(self.rt.sup, "held", False)))   # unknown = released (fail closed)
            self.latest = frame
            nav = getattr(self.rt, "nav", None)
            est = getattr(frame, "pose", None) if frame is not None else None
            if nav is not None and hasattr(nav, "external_pose") and est is not None and getattr(est, "healthy", False):
                # the map/waypoint follower otherwise dead-reckons its own commands: under SONIC (which steps in place below ~0.3 m/s) it
                # "arrived" after 0.25 m of a 1.0 m goal (Isaac S4). The localizer (DLIO) pose keeps it honest.
                p = est.pose
                nav.external_pose(float(est.stamp), float(p.position[0]), float(p.position[1]), float(p.yaw()))
            if frame is None or not armed:
                self._push(ZERO)
                return
            with self.lock:
                out = self.stack.step(frame, dt)
                permit = getattr(getattr(self.stack, "executor", None), "permit", None)
                sd = getattr(self.stack, "stop_detail", None)
                nsx = getattr(getattr(self.stack, "executor", None), "note_stage", None)
                if nsx is not None:                             # tell the executor what the obstacle stage did (bookkeeping only: no command changes)
                    nsx(getattr(self.rt, "obstacle_info", None), frame.stamp)
            if sd is not None and getattr(out, "safety", "") == "stop" and self._last_stop_logged != sd.get("limiting") and \
                    hasattr(self.rt, "_safe_log"):
                self.rt._safe_log("guard_stop", sd)                   # the run log says what the guard stopped for (once per cause)
            self._last_stop_logged = sd.get("limiting") if sd is not None else None
            runner = getattr(self.stack, "runner", None)
            try:
                cw = runner.clearance_why(frame.stamp) if hasattr(runner, "clearance_why") else None
            except Exception:  # noqa: BLE001 - diagnostic only
                cw = None
            cw = cw if isinstance(cw, str) else None
            if cw != getattr(self, "_clearance_why", None) and hasattr(self.rt, "_safe_log"):
                # why the runner's clearance (the runtime obstacle stage's source on the camera path) is or stops being "no reading"
                self.rt._safe_log("clearance_state", {"state": "fail_closed" if cw else "ok", "why": cw})
            self._clearance_why = cw
            if hasattr(self.rt, "set_skill_permit"):
                self.rt.set_skill_permit(permit)                # None when no confirmed skill task runs: the global envelope
            if getattr(out, "brake", False) and hasattr(self.rt, "brake"):
                self.rt.brake()                                 # arrival: IDLE at once, no speed ramp (SONIC stops fastest from IDLE)
            self._push(out.base)
            ctrl = self.ctrl if self.ctrl is not None else getattr(self.rt, "controller", None)
            if ctrl is not None and hasattr(ctrl, "set_posture"):
                ctrl.set_posture(getattr(out, "posture", None))
            if ctrl is not None and hasattr(ctrl, "set_upper_body"):
                if out.arm is not None:
                    ctrl.set_upper_body(out.arm.body, out.arm.left, out.arm.right)
                else:
                    ctrl.release_upper_body()
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            try:
                with self.lock:
                    self.stack.stop("autonomy fault")
                    arm = getattr(getattr(self.stack, "executor", None), "_arm_targets", None)
                self._push(ZERO)
                if hasattr(self.rt, "set_skill_permit"):
                    self.rt.set_skill_permit(None)
                ctrl = self.ctrl if self.ctrl is not None else getattr(self.rt, "controller", None)
                if arm is not None and ctrl is not None and hasattr(ctrl, "set_upper_body"):
                    ctrl.set_upper_body(arm.body, arm.left, arm.right)   # e.g. a stopped door task: hand open, arm held
            except Exception:  # noqa: BLE001
                pass

    def _push(self, cmd) -> None:
        if getattr(self.rt, "mode", None) == "ros":
            self.rt.set_external_cmd(*cmd)

    def _run(self) -> None:
        while not self._stop.wait(self.period):
            self.tick()

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="autonomy", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._push(ZERO)
