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
        self._stepped = None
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

    def do(self, cmd):
        """Submit an already parsed command (the page's confirmed Move / Pick / Fetch). Needs a fresh frame."""
        f = self.hub.frame(self.clock(), self.rt.state)
        if f is None:
            return None
        with self.lock:
            return self.stack.command(cmd, f)

    def look(self) -> str:
        """"What do you see": the objects in the newest picture with their distance, or why there are none to report."""
        f = self.hub.frame(self.clock(), self.rt.state)
        if f is None:
            return "no depth picture or robot state yet"
        if f.rgb is None:
            return "no colour picture from the camera"
        with self.lock:
            self.stack.say("what do you see", f)                       # perceives the newest picture, moves nothing
            scene = self.stack.scene(f.stamp)
        table = ""
        try:
            from ..perception.table import find_table
            o = scene[0] if scene else None
            seen = find_table(f.down_depth, *(o.position_body if o is not None else (0.5, 0.0, 1.1)))
            if seen is not None:
                table = f". Table {seen[0] * 100:.0f} cm high, edge {seen[1] * 100:.0f} cm ahead"
        except Exception:  # noqa: BLE001 - the table is extra information
            pass
        error = getattr(self.stack.semantics, "last_error", None)
        if error:
            return f"detector fault: {error}"
        if not scene:
            return "I see nothing I know (cup, bottle, bowl)" + table
        return "I see: " + ", ".join(f"{'' if o.color in ('', 'unknown') else o.color + ' '}{o.label} {o.range_m:.1f} m "
                                     f"{'left' if o.position_body[1] > 0 else 'right'} {abs(o.position_body[1]):.1f}, {o.position_body[2] * 100:.0f} cm high"
                                     for o in scene) + table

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
                self._unlatch_stamp(frame.stamp)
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
            st = getattr(out, "status", None)                    # the run log says how every task went
            seen = None if st is None else (st.state, getattr(st, "phase", ""), getattr(st, "message", ""))
            if seen is not None and seen != getattr(self, "_task_seen", None) and hasattr(self.rt, "_safe_log"):
                self._task_seen = seen
                self.rt._safe_log("task_state", {"state": seen[0], "phase": seen[1], "message": seen[2]})
            grab = getattr(self.stack, "grabbing", None)
            grab = bool(grab()) if grab is not None else False
            if hasattr(self.rt, "set_grabbing"):
                self.rt.set_grabbing(grab)                      # the runtime's obstacle stage stands aside (expires by itself)
            self._push(out.base)
            ctrl = self.ctrl if self.ctrl is not None else getattr(self.rt, "controller", None)
            if ctrl is not None and hasattr(ctrl, "set_posture"):
                ctrl.set_posture(getattr(out, "posture", None))
            if ctrl is not None and hasattr(ctrl, "set_upper_body"):
                if out.arm is not None:
                    self._arm(ctrl, out.arm)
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
                    self._arm(ctrl, arm)   # e.g. a stopped door task: hand open, arm held
            except Exception:  # noqa: BLE001
                pass

    def _unlatch_stamp(self, stamp: float) -> None:
        """A pause of over 1 s between two steps latches the runner's `bad_stamp` stop until a reset (on the robot the CPU does
        pause; in the sim the clock waits). Operator 2026-12-14: a gate with nothing flagged must clear: start perception again."""
        runner = getattr(self.stack, "runner", None)
        gap = None if self._stepped is None else stamp - self._stepped
        self._stepped = stamp
        if getattr(runner, "_stamp_fault", False) and hasattr(self.stack, "reset_perception"):
            self.stack.reset_perception()
            if hasattr(self.rt, "_safe_log"):
                self.rt._safe_log("stamp_latch_reset", {"last_gap_s": None if gap is None else round(gap, 2)})

    def _arm(self, ctrl, arm) -> None:
        hands = getattr(self.hub, "hands", None)
        if hasattr(hands, "command"):                  # no hands fitted: the stand-in takes the hand command, none is sent
            hands.command(arm.left, arm.right)
            ctrl.set_upper_body(arm.body, None, None)
        else:
            ctrl.set_upper_body(arm.body, arm.left, arm.right)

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
