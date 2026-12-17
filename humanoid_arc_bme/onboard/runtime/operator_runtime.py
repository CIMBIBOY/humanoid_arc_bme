"""The operator runtime: one control loop (thread) that the web UI and the ROS 2 wrapper drive through a small API.

Per tick (control_hz): read state -> camera at camera_hz -> supervisor checks (deadman, stale state, link loss, tilt,
controller fault) -> if armed: ramped command -> S1 base clamp -> controller.step; else controller.idle -> shadow policy
-> run log + live plots. Nothing is sent to the robot while disarmed (the one exception is the damping stream of the
low-level path after the operator explicitly released the vendor mode, which only resists motion).

API (thread-safe, all logged): heartbeat, request_arm, confirm_arm, disarm, stop, reset_stop, damp, select_controller,
release_vendor, status, plots, preflight. Time is injected (clock, wall) so the loop runs in tests without waiting.

Fail-safe rules (docs/audit/2026-10-30_safety_review.md, UI-01/UI-07, SR-05/SR-08/SR-14):
- Any exception inside a tick (policy NaN, run log "disk full", nav, controller, telemetry) is caught: the fault is
  latched (`fault`), STOP is latched (controller safe state: vendor SetVelocity(0) / policy damping), the cause is logged
  best effort. Arming needs Reset STOP, which also clears the fault.
- A supervisor thread, independent of the control thread, disarms with the controller's `emergency_stop` (which does
  not need the runtime lock) when the control loop has not completed a tick for `tick_deadline_s` (0.2 s) or the control
  thread died. While armed it also refreshes the free-disk value, so the tick never makes that syscall.
- While armed, a latched fault also follows: motor temperature >= motor_temp_max_c, motor error bits != 0, the
  lowstate `tick` not advancing over 3 new samples, free disk below the minimum, a state stamped in the future.
- status() / preflight() / plots() never take the control lock (they read snapshots), so UI polling cannot stall the loop.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import sys
import os
import shutil
import threading
import time

import numpy as np
from dataclasses import dataclass, field
from pathlib import Path

from humanoid_arc_bme.onboard.api.contract import BaseVelocity
from humanoid_arc_bme.onboard.api.safety import SafetyLayer, clamp_base

from ..g1_layout import WAIST_JOINTS
from ..nav.hand_follow import ARMS, FIRMNESS, HANG, HandFollow
from ..geometry import yaw_from_quat
from ..nav import local_route
from ..nav.footprint_guard import without_person
from ..nav.person_track import PersonTrack
from ..pipeline.perception.ground import gravity_align
from ..sensors.hub import roll_pitch
from ..sensors.self_model import waist_correct
from .controllers import Controller
from .operator import ARMED, ZERO, OperatorLimits, Supervisor, finite_number, tilt_deg_from_quat


# `now` is sampled before the control thread may finish a tick, so a fresh tick can read as -0.0003 s old. That is a race, not
# a stall (it tripped the watchdog 9 s after arming on 2026-11-13). Only a clearly negative age (clock jump) still fails.
_AGE_SKEW_S = 0.1

LOWER_RAD_S = 0.2      # follow hand switched off: how fast the raised arm goes back down

class ControlLoopDown(RuntimeError):
    """The control loop is not running: heartbeats are refused (the web server answers 503)."""


@dataclass
class RuntimeConfig:
    control_hz: float = 50.0
    camera_hz: float = 2.0
    plot_seconds: float = 60.0
    min_free_disk_gb: float = 1.0
    motor_temp_max_c: float = 75.0
    external_cmd_timeout_s: float = 0.5
    tick_deadline_s: float = 0.2  # UI-01: no completed tick for this long while armed -> the supervisor thread disarms
    future_stamp_tolerance_s: float = 0.005  # SR-08: a state stamped further in the future is not fresh
    tick_frozen_samples: int = 3  # SR-08 / T-STATE: lowstate `tick` unchanged over this many new samples -> fault
    deadman_action: str = "disarm"  # heartbeat loss > deadman_timeout_s: "disarm" (old) or "inhibit" (stay armed + standing, command zero,
    #                                 IDLE now, motion only after a released heartbeat); robot_runtime.yaml sets inhibit for the day-1 package
    inhibit_max_s: float = 8.0     # deadman_action inhibit: heartbeats absent this long -> disarm (the operator is gone)
    min_loop_hz: float = 30.0      # preflight 'loop_rate' and the UI's "No control loop" threshold. Real robot 2026-11-27: 44-46 Hz with the
    #                                map service on failed the old 0.9 x control_hz (45) rule. A slow loop alone never refuses heartbeats:
    #                                only a STALLED loop does (last good tick older than tick_deadline_s)
    upright_settle_s: float = 0.5  # preflight 'upright': the tilt must have stayed within the limit this long (a robot that is settling,
    #                                e.g. right after a sim teleport, reads "settling", not "not upright"; arming waits either way)
    extra: dict = field(default_factory=dict)

    @staticmethod
    def from_dict(d: dict) -> "RuntimeConfig":
        keys = {"control_hz", "camera_hz", "plot_seconds", "min_free_disk_gb", "motor_temp_max_c", "external_cmd_timeout_s",
                "tick_deadline_s", "future_stamp_tolerance_s", "tick_frozen_samples", "min_loop_hz", "inhibit_max_s"}
        if "deadman_action" in d:
            if d["deadman_action"] not in ("disarm", "inhibit"):
                raise ValueError("deadman_action: disarm | inhibit")
            return RuntimeConfig(**{k: float(v) for k, v in d.items() if k in keys}, deadman_action=str(d["deadman_action"]),
                                 extra={k: v for k, v in d.items() if k not in keys | {"deadman_action"}})
        return RuntimeConfig(**{k: float(v) for k, v in d.items() if k in keys}, extra={k: v for k, v in d.items() if k not in keys})


@dataclass
class Check:
    name: str
    status: str  # ok | fail | unknown
    detail: str
    required: bool = True

    def to_dict(self):
        return {"name": self.name, "status": self.status, "detail": self.detail, "required": self.required}


class OperatorRuntime:
    follow_mode, _follow_moving, _follow_keys, follow = "off", False, False, None     # follow hand (set up in __init__)
    follow_back = True     # follow person: step back when the person comes close (page switch)
    push_on = True                                        # the push guard's page switch (only matters once push_guard is wired)

    def __init__(self, io, controllers: dict, op_limits: OperatorLimits, safety: SafetyLayer, runlog, sink=None, cameras=None,
                 cfg: RuntimeConfig | None = None, shadow=None, nav=None, default_controller: str | None = None,
                 clock=time.monotonic, wall=time.time, sleep=time.sleep, disk_free=None, obstacle=None):
        """`obstacle`: an ObstacleStage (nav/obstacle_stage.py); default = no sensor, speed capped to the S1 limit, rear blocked.
        `controllers`: name -> Controller instance or zero-argument factory (built on first select)."""
        self.io, self.safety, self.runlog, self.sink = io, safety, runlog, sink
        self.cameras = cameras or []
        self.cfg = cfg or RuntimeConfig()
        self.lim = op_limits
        self.clock, self.wall, self.sleep = clock, wall, sleep
        self.dt = 1.0 / self.cfg.control_hz
        self.shadow, self.nav = shadow, nav
        from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage
        self.obstacle = obstacle if obstacle is not None else ObstacleStage(no_sensor_speed=float(safety.limits.base_vel_max[0]))
        self._obstacle_key = None
        self.obstacle_info: dict | None = None if self.obstacle.has_sensor else {
            "distance": None, "cap": None, "scale": 1.0, "reason": "no_sensor", "direction": 0,
            "warning": "NO OBSTACLE SENSOR (forward capped to S1 limit, rear blocked)"}
        self._disk_free = disk_free or (lambda p: shutil.disk_usage(p).free)
        self.lock = threading.RLock()
        self.sup = Supervisor(op_limits, on_transition=self._on_transition)
        self.sup.deadman_action = str(getattr(self.cfg, "deadman_action", "disarm"))
        self.sup.inhibit_max_s = float(getattr(self.cfg, "inhibit_max_s", 8.0))
        self._factories = dict(controllers)
        self._built: dict[str, Controller] = {}
        self.controller_name = default_controller or next(iter(self._factories))
        self.controller: Controller | None = None
        self._select_error: str | None = None
        self.owner: str | None = None  # client id that armed; only it may send heartbeats while armed
        self.mode = "teleop"  # teleop | curvature | waypoints | ros

        self.follow, self.follow_mode = HandFollow(), "off"      # grab the forearm and walk (nav/hand_follow.py)
        self._follow_keys, self._follow_moving, self._follow_log, self._follow_steady = False, False, 0.0, None
        self.person, self._person = PersonTrack(), None
        self.follow_box, self.follow_why = False, ""             # guard ignores the guide's side (page switch); why follow went off
        self._external: tuple | None = None  # (stamp, (vx, vy, wz)) from ROS cmd_vel
        self.state = None
        self.meta = None
        self.state_age: float | None = None
        self._last_state_stamp = None
        self._state_times = collections.deque(maxlen=400)
        self._tick_times = collections.deque(maxlen=400)
        self._tilt_bad_t = None       # last tick time the pelvis tilt was above the limit (preflight upright settle)
        self.max_period = 0.0
        self.ticks = 0
        self.last_cmd = (0.0, 0.0, 0.0)
        # Someone moving the robot (nav/disturbance_guard): the real motion (odometry pose) does not match the command -> zero and stand.
        # Off until the wiring sets both: push_guard (DisturbanceGuard) and push_pose (() -> (x, y, yaw) or None).
        self.push_guard = None
        self.push_pose = None
        self.pushed: dict | None = None
        self._push_blind_log = -math.inf
        self.frames: dict = {}
        self._last_cam = -math.inf
        self._plot = collections.deque(maxlen=int(self.cfg.plot_seconds * 10))
        self._last_plot = -math.inf
        self._events = collections.deque(maxlen=200)
        self._thread = None
        self._sup_thread = None
        self._stop_evt = threading.Event()
        self.started_wall = wall()
        self.last_shadow: dict | None = None
        self.fault: str | None = None  # latched (UI-01); cleared only by reset_stop() while disarmed
        self.fault_detail: str | None = None
        self.tick_errors = 0
        self._last_tick_ok: float | None = None  # clock time of the last tick that completed without an exception
        self._pending_trip: str | None = None  # set by the supervisor thread when it could not take the lock
        self._disk_cache: tuple | None = None  # (clock time, free bytes or None, error)
        self._tick_seen: tuple | None = None  # (lowstate tick, repeats over new samples)
        self._permit = None                   # api.skill_permit.SkillPermit of the running skill task, or None (the global envelope)
        self._permit_revoked: set = set()     # task ids revoked (STOP, disarm, fault, expiry, mode change): never granted again
        self._rear_used = 0.0                 # metres of reverse travel commanded under the current permit
        self.select_controller(self.controller_name)

    # ---------------------------------------------------------------- logging
    def _log_event(self, kind: str, detail: dict | None = None) -> None:
        rec = {"t": self.clock(), "event": kind, **(detail or {})}
        self._events.append(rec)
        self.runlog.event(kind, detail or {})
        if self.sink is not None:
            self.sink.event(kind, detail or {})

    def _on_transition(self, rec: dict) -> None:
        """Never raises. The robot's safe state comes first; logging is best effort (the log may be what failed)."""
        c = self.controller
        now = rec["t"]
        if c is not None:
            try:
                if rec["reason"].startswith("stop:"):
                    c.stop(now)
                elif rec["from"] == ARMED and rec["to"] != ARMED:
                    c.on_disarm(now, rec["reason"])
            except Exception as e:  # noqa: BLE001 - try the lock-free path, then record the failure
                self.fault = self.fault or f"safe_state_failed:{type(e).__name__}"
                try:
                    c.emergency_stop(now)
                except Exception:  # noqa: BLE001 - S0 (remote, power) remains
                    pass
                self._safe_log("safe_state_failed", {"error": f"{type(e).__name__}: {e}", "reason": rec["reason"]})
        if self.nav is not None and rec["from"] == ARMED and rec["to"] != ARMED and hasattr(self.nav, "stop"):
            try:
                self.nav.stop()  # a disarm ends the path: re-arming never resumes motion on its own
            except Exception as e:  # noqa: BLE001
                self._safe_log("nav_stop_failed", {"error": f"{type(e).__name__}: {e}"})
        self._events.append({"event": "transition", **rec})
        try:
            self.runlog.transition(rec)
            if self.sink is not None:
                self.sink.event("transition", rec)
        except Exception as e:  # noqa: BLE001
            self._events.append({"t": now, "event": "log_failed", "error": f"{type(e).__name__}: {e}"})

    def _safe_log(self, kind: str, detail: dict | None = None) -> None:
        try:
            self._log_event(kind, detail)
        except Exception as e:  # noqa: BLE001 - the run log itself may have failed (disk full)
            self._events.append({"t": self.clock(), "event": kind, "log_failed": f"{type(e).__name__}: {e}", **(detail or {})})

    # ---------------------------------------------------------------- controllers
    def controller_names(self) -> list[str]:
        return list(self._factories)

    def set_walk_mode(self, mode) -> tuple[bool, str]:
        """Slow walk (1) / walk (2) / "auto" of the selected controller. Only while disarmed; the controller checks the speed limits."""
        with self.lock:
            if self.sup.armed:
                return False, "disarm first"
            fn = getattr(self.controller, "set_walk_mode", None)
            if fn is None:
                return False, "this controller has no walk modes"
            try:
                fn(mode)
            except ValueError as e:
                return False, str(e)
        self._log_event("walk_mode", {"mode": mode})
        return True, "ok"

    def select_controller(self, name: str) -> tuple[bool, str]:
        with self.lock:
            if self.sup.armed:
                return False, "disarm first"
            if name not in self._factories:
                return False, f"unknown controller {name!r}"
            f = self._factories[name]
            built_from = self.__dict__.setdefault("_built_from", {})
            if name in self._built and built_from.get(name) is not f:     # the factory was replaced (tests, the bench): rebuild
                old = self._built.pop(name)
                if old is not f and hasattr(old, "close"):
                    try:
                        old.close()
                    except Exception:  # noqa: BLE001
                        pass
            if name not in self._built:
                try:
                    self._built[name] = f() if not isinstance(f, Controller) else f
                    built_from[name] = f
                    if hasattr(self._built[name], "finish_swing"):    # operator 2026-12-16: on by default; page switches
                        self._built[name].no_slow_stop = self._built[name].finish_swing = True
                    if hasattr(self._built[name], "hold"):            # calmer walking commands: on by default (operator, robot-tested 2026-12-16)
                        self._built[name].hold.enabled = True
                except Exception as e:  # noqa: BLE001 - e.g. onnxruntime missing: report, keep the old one
                    self._select_error = f"{name}: {type(e).__name__}: {e}"
                    self._log_event("controller_select_failed", {"name": name, "error": self._select_error})
                    return False, self._select_error
            self.controller_name, self.controller, self._select_error = name, self._built[name], None
            self._log_event("controller_selected", {"name": name})
            return True, "ok"

    # ---------------------------------------------------------------- operator API
    def loop_age(self, now: float | None = None) -> float | None:
        """Seconds since the last tick that completed without an exception (None before the first)."""
        last = self._last_tick_ok
        return None if last is None else (self.clock() if now is None else now) - last

    def _locked(self, timeout: float = 0.1):
        """Context manager: take the control lock for at most `timeout` s, else ControlLoopDown (UI-06: a hung control
        thread must not pile up web request threads behind its lock)."""
        rt = self

        class _Ctx:
            def __enter__(self_):
                if not rt.lock.acquire(timeout=timeout):
                    raise ControlLoopDown("control loop busy or hung: request refused")
                return rt

            def __exit__(self_, *exc):
                rt.lock.release()
                return False
        return _Ctx()

    def heartbeat(self, payload: dict, client: str = "local") -> dict:
        """The UI calls this at >= 5 Hz. payload: {mode: teleop|curvature|waypoints|ros, held: bool, vx, vy, wz, v, kappa}.
        While armed only the client that armed (the owner) feeds the deadman; others get PermissionError.
        UI-04: everything is validated before anything changes; a malformed heartbeat does not feed the deadman.
        UI-03: motion only while `held` is true (hold-to-run), and after arming only once a released heartbeat arrived.
        UI-01: while armed and the control loop is down, heartbeats are refused (ControlLoopDown), so the UI shows it."""
        with self._locked(timeout=max(0.1, float(self.cfg.tick_deadline_s))):   # a slow tick must not refuse a heartbeat: only a stalled loop
            now = self.clock()
            if self.sup.armed and client != self.owner:
                raise PermissionError(f"armed by another client ({self.owner}); this one may only STOP")
            age = self.loop_age(now)
            if self.sup.armed and (age is None or not (-_AGE_SKEW_S <= age <= self.cfg.tick_deadline_s)):
                raise ControlLoopDown("no control loop: heartbeat refused")
            mode = payload.get("mode", "teleop")
            if mode not in ("teleop", "curvature", "waypoints", "ros"):
                raise ValueError(f"mode {mode!r}")
            if mode == "waypoints" and self.nav is None:
                raise ValueError("waypoints: no navigation module loaded")
            held = payload.get("held", False)
            if not isinstance(held, bool):
                raise ValueError("held must be true or false")
            # review MEDIUM-1: a monotonic `seq` per client; an OLDER frame (reordered on the wire) never feeds the deadman nor moves the
            # robot: a late held=true frame is dropped, a late release still zeroes the target (the safe direction)
            seq = payload.get("seq")
            seqs = self.__dict__.setdefault("_hb_seq", {})
            if seq is None:
                if client in seqs and client not in self.__dict__.setdefault("_hb_seq_dropped", set()):
                    self._hb_seq_dropped.add(client)          # P4 LOW-B: a client that sent seq stopped sending it: unchecked from now
                    self._safe_log("heartbeat_seq_dropped", {"client": client, "last_seq": seqs[client]})
                if client not in self.__dict__.setdefault("_hb_noseq", set()):
                    self._hb_noseq.add(client)
                    self._safe_log("heartbeat_without_seq", {"client": client})
            else:
                if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
                    raise ValueError("seq must be a non-negative integer")
                hb_age = self.sup.heartbeat_age(now)
                if (client in seqs and seq < seqs[client] - 5000 and (not self.sup.armed or self.sup.inhibited
                                                                       or hb_age is None or hb_age > self.lim.deadman_timeout_s)):
                    # a RESTARTED client (new epoch-ms base far below the old one) after a deadman / while disarmed: a new session
                    self._safe_log("heartbeat_seq_reset", {"client": client, "old": seqs[client], "new": seq})
                    seqs.pop(client)
                if client in seqs and seq <= seqs[client]:
                    if not held and self.sup.armed:
                        self.sup.brake()
                    return {"target": list(self.sup.target), "state": self.sup.state, "held": self.sup.held, "stale_seq": True,
                            "need_neutral": self.sup.status(now)["need_neutral"]}
                seqs[client] = seq
            if mode == "teleop":
                tgt = self.lim.validate(payload.get("vx", 0.0), payload.get("vy", 0.0), payload.get("wz", 0.0))
            elif mode == "curvature":
                tgt = self.lim.validate_curvature(payload.get("v", 0.0), payload.get("kappa", 0.0))
            else:  # waypoints / ros: the control loop recomputes the target every tick (and zeroes it unless held)
                tgt = ZERO
            if mode != self.mode:
                self._log_event("input_mode", {"from": self.mode, "to": mode})
                if self.mode == "waypoints":
                    self._end_path()                          # leaving the tab ends the route: coming back never resumes it
                self.mode = mode
            self._follow_keys = any(abs(v) > 1e-9 for v in tgt)       # drive keys win over the hand
            applied = self.sup.heartbeat(now, tgt, mode, held=held, validated=True)
            back = getattr(self.sup, "heartbeat_back", None)
            if back is not None:
                self.sup.heartbeat_back = None
                self._safe_log("heartbeat_back", {"gap_ms": round(1000 * back[1], 1), "need_release": True})
            gaps = getattr(self.sup, "_hb_gaps", None)
            if gaps and gaps[-1][1] > 0.2 and self.sup.armed:
                self._safe_log("heartbeat_gap", {"gap_ms": round(1000 * gaps[-1][1], 1), "deadman_s": self.lim.deadman_timeout_s})
            if getattr(self.sup, "braked", False) and hasattr(self.controller, "brake_now"):
                self.controller.brake_now(now)                  # UI-LAT 1: IDLE now, not at the next 50 ms send slot
            return {"target": list(applied), "state": self.sup.state, "held": self.sup.held,
                    "need_neutral": self.sup.status(now)["need_neutral"]}

    def _source_target(self, now) -> tuple:
        if self.mode == "ros":
            if self._external is None or now - self._external[0] > self.cfg.external_cmd_timeout_s:
                return (0.0, 0.0, 0.0)
            return self._external[1]
        if self.mode == "waypoints" and self.nav is not None and self.state is not None:
            c = self.nav.command(self.state)
            return (0.0, 0.0, 0.0) if c is None else tuple(c)
        return (0.0, 0.0, 0.0)

    # ---- walking settings (page card): SONIC walking mode and the click-to-go speeds. Operator limits are never changed here.
    def _sync_walk_limits(self) -> None:
        """Forward limit 1.0 m/s exactly while Walk is selected, else the limits file. Called every tick and after a change, so a disarm,
        STOP or re-arm (the controller drops back to slow walk) lowers it again. A special mode outside the Joystick tab is dropped."""
        from . import sonic_modes

        c = self.controller
        mode = getattr(c, "walk_mode", sonic_modes.DEFAULT_ID)
        if mode != sonic_modes.DEFAULT_ID and getattr(self, "mode", "teleop") != "teleop" and hasattr(c, "set_mode"):
            c.set_mode(sonic_modes.DEFAULT_ID)
            mode = sonic_modes.DEFAULT_ID
        base = self.__dict__.setdefault("_base_lim", self.lim)
        want = dataclasses.replace(base, vx_max=max(base.vx_max, sonic_modes.WALK_VX_MAX)) if mode == sonic_modes.WALK_ID else base
        if want != self.lim:
            self.lim = self.sup.lim = want
            self._safe_log("forward_limit", {"vx_max": want.vx_max, "walk_mode": mode})

    def say(self, p: dict) -> dict:
        """POST /api/say {"text": "bring me the cup"}: one sentence to the task stack. {} asks for the task's state."""
        auto = getattr(self, "autonomy", None)
        if auto is None:
            return {"ok": False, "reason": "no task system (start with G1_FETCH=1)"}
        text = str(p.get("text") or "").strip()[:200]
        if text.lower() in ("arms down", "arm down", "lower arm", "lower arms", "lower its arm") and hasattr(self.controller, "lower_arms"):
            auto.stack.stop("arms down")                        # a running or holding task lets go first
            if hasattr(auto.stack.executor, "let_go"):
                auto.stack.executor.let_go()                    # else its carry pose is streamed again and the arm rises back
            self.controller.lower_arms([*HANG["left"], *HANG["right"]])      # eased down, not dropped
            self._safe_log("arms_down", {})
            return {"ok": True, "state": "", "phase": "", "message": "arms going down"}
        if not text:
            st = getattr(auto.stack.executor, "status", None)
            st = st() if callable(st) else st
        elif text.lower() in ("what do you see", "status"):
            message = auto.look()
            self._safe_log("say", {"text": text, "message": message})
            return {"ok": True, "state": "", "phase": "", "message": message}
        else:
            if not self.sup.armed and text.lower() != "stop":
                return {"ok": False, "reason": "ARM first"}
            import dataclasses

            from humanoid_arc_bme.onboard.command.types import Fetch, Move, Pick
            cmd = auto.stack.parser.parse(text)
            if isinstance(cmd, (Move, Pick, Fetch)):
                if not p.get("accept"):                      # the gateway's Confirm: walking at SONIC's minimum speed is the operator's call
                    more = " After the pick it steps straight back, without seeing low things behind it." if isinstance(cmd, Fetch) else ""
                    return {"ok": False, "reason": "not confirmed", "confirm": f"'{text}': the robot may walk at 0.30 m/s for this task "
                            f"only, then reach with its arm. It keeps going without a button held: STOP (Space) stops it.{more}"}
                st = auto.do(dataclasses.replace(cmd, relax=True))
            else:
                st = auto.say(text)
            if st is None:
                return {"ok": False, "reason": "no camera picture or robot state yet"}
            self._safe_log("say", {"text": text, "state": st.state, "message": st.message})
        if st is None:
            return {"ok": True, "state": "idle", "phase": "", "message": ""}
        return {"ok": True, "state": st.state, "phase": st.phase, "message": st.message}

    def set_grabbing(self, on: bool) -> None:
        """From the task loop, every tick. True keeps the obstacle stage off for 2 s: a stalled or dead task loop turns it on again."""
        was = self.clock() <= getattr(self, "_grab_until", -math.inf)
        self._grab_until = self.clock() + 2.0 if on else -math.inf     # the task loop pauses ~1.1 s on the robot
        if on != was:
            self._safe_log("grab_guards", {"off": bool(on)})

    def walk_settings(self) -> dict:
        from . import path_follow, sonic_modes

        out = path_follow.goal_walk_settings()
        base = self.__dict__.get("_base_lim", self.lim)
        out["speed_max"] = max(out["speed_min"], min(out["speed_max"], base.vx_max))
        out["turn_max"] = max(out["turn_min"], min(out["turn_max"], self.lim.wz_max))
        c = self.controller
        out["mode"] = getattr(c, "walk_mode", None)
        out["normal_walk"] = bool(getattr(c, "nav_normal_walk", False))
        out["push_stop"] = None if getattr(self, "push_guard", None) is None else bool(self.push_on)     # None = no odometry: no switch
        out["steady_arms"] = getattr(c, "steady_upper_body", None)
        guard = getattr(getattr(self, "obstacle", None), "distance", None)
        out["no_slow_stop"], out["finish_swing"] = getattr(c, "no_slow_stop", None), getattr(c, "finish_swing", None)
        out["forget_people"] = getattr(guard, "forget_people", None)                                # None = no such guard: no switch
        out["message_hold"] = getattr(getattr(c, "hold", None), "enabled", None)
        out["forget_stale"] = getattr(getattr(self, "mapview", None), "forget_stale", None)       # None = no map: no switch
        out["depth"] = None if getattr(guard, "depth_state", None) is None else {"wanted": guard.depth_wanted, "state": guard.depth_state}
        out["follow"] = {"mode": self.follow_mode, "moving": self._follow_moving, "why_off": getattr(self, "follow_why", ""),
                         **({} if self.follow is None else {**self.follow.info, "arm": self.follow.arm, 
                                                             "firm": next((k for k, v in FIRMNESS.items() if v == self.follow.hold_rad), "")}),
                         "box": getattr(self, "follow_box", False), "back": getattr(self, "follow_back", True), "distance": getattr(getattr(self, "person", None), "stop_m", None), "person": getattr(self, "_person", None)}
        out["height"] = getattr(c, "mode_height", None)
        out["armed"] = bool(getattr(self.sup, "armed", False))
        out["modes"] = [{"id": m.id, "name": m.name, "group": m.group, "kind": m.kind, "min": m.vmin, "max": m.vmax, "height": m.height,
                         "warn": m.warn, "usable": sonic_modes.usable(m, base.vx_max),
                         "confirm": "" if m.id == sonic_modes.DEFAULT_ID else sonic_modes.confirm_phrase(m)} for m in sonic_modes.MODES]
        for m in out["modes"]:
            if m["id"] == sonic_modes.WALK_ID:        # the page shows this note: say why the robot stands (operator, 2026-12-14)
                m["warn"] = ("SLOW normal walk (G1_WALK2_SLOW): never seen to work on this robot." if getattr(c, "slow_mode_2", False) else
                             "THE ROBOT STANDS BELOW 0.8 m/s in this mode: raise the speed slider, or choose slow walk. " + m["warn"])
        out["limits"] = {"vx": self.lim.vx_max, "wz": self.lim.wz_max}
        out["sending"] = getattr(c, "last_planner", None)
        return out

    def set_walk_settings(self, p: dict, client: str = "local") -> dict:
        """Applies to the next goal / replan. Refused while the robot is asked to move. Not saved across restarts."""
        from . import path_follow, sonic_modes

        with self._locked():
            # speed and turn rate only shape the next goal / replan: they may be changed at any time (a refused change looked like the
            # slider jumping back, 2026-12-16). Everything else only while standing.
            other = any(v is not None for k, v in p.items() if k not in ("speed", "turn"))
            if other and self.sup.armed and (self.sup.held or any(abs(v) > 1e-9 for v in self.sup.target)):
                raise PermissionError("change walking settings only while standing: release every key / HOLD first")
            num = lambda k: float(p[k]) if p.get(k) is not None else None
            speed, turn, mode = num("speed"), num("turn"), num("mode")
            if any(v is not None and not math.isfinite(v) for v in (speed, turn, mode)):
                raise ValueError("speed, turn and mode must be finite numbers")
            if mode is not None:
                m = sonic_modes.BY_ID.get(int(mode))
                if m is None or not hasattr(self.controller, "set_mode"):
                    raise ValueError("unknown walking mode, or this controller has none")
                base = self.__dict__.get("_base_lim", self.lim)
                if not sonic_modes.usable(m, base.vx_max):
                    raise ValueError(f"{m.name} starts at {m.vmin} m/s, above the forward limit {base.vx_max} m/s")
                if m.id == sonic_modes.WALK_ID and getattr(self.obstacle, "distance", None) is None:
                    raise PermissionError("walk mode needs the obstacle guard on (config/sonic.yaml ui.obstacle_guard)")
                if m.id != sonic_modes.DEFAULT_ID and p.get("confirm") != sonic_modes.confirm_phrase(m):
                    raise ValueError(f"type exactly: {sonic_modes.confirm_phrase(m)}")
                if m.id != sonic_modes.DEFAULT_ID:
                    if self.mode != "teleop":
                        raise PermissionError("switch to the Joystick tab first: special modes work with the joystick only")
                    if self.nav is not None and hasattr(self.nav, "stop"):
                        self.nav.stop()
                self.controller.set_mode(m.id, num("height"))
                self._sync_walk_limits()
                if self.sup.armed:
                    self.sup._need_neutral = True          # release everything before the new mode moves
            elif p.get("height") is not None and getattr(self.controller, "walk_mode", None) in sonic_modes.BY_ID:
                self.controller.set_mode(self.controller.walk_mode, num("height"))
            keep_turn = path_follow.GOAL_LIMITS["wz_max"]
            if speed is not None:
                path_follow.set_goal_speed(self.lim.vx_max, self.lim.wz_max, env=str(speed))
            path_follow.set_goal_turn(keep_turn if turn is None else turn, self.lim.wz_max)
            if p.get("walk_floor") is not None:
                path_follow.set_walk_floor(p["walk_floor"] is True)
            if p.get("normal_walk") is not None and hasattr(self.controller, "nav_normal_walk"):
                self.controller.nav_normal_walk = p["normal_walk"] is True
            if p.get("push_stop") is not None and self.push_guard is not None:
                self.push_on = p["push_stop"] is True
                self.push_guard.reset()
            if p.get("steady_arms") is not None and hasattr(self.controller, "steady_upper_body"):
                if self.follow_mode != "off":
                    raise PermissionError("follow hand holds the arms: switch it off first")
                self.controller.steady_upper_body = p["steady_arms"] is True
            guard = getattr(getattr(self, "obstacle", None), "distance", None)
            if self.follow is not None:
                if p.get("follow_arm") in ARMS and p["follow_arm"] != self.follow.arm:
                    self.follow.arm = p["follow_arm"]
                    self.follow.reset()                       # raise the other hand from scratch
                if p.get("follow_firm") in FIRMNESS:
                    self.follow.hold_rad = FIRMNESS[p["follow_firm"]]
                if p.get("follow_distance") is not None:
                    d = float(p["follow_distance"])
                    if math.isfinite(d):
                        self.person.stop_m = max(0.5, min(1.5, d))
                if p.get("follow_back") is not None:
                    self.follow_back = p["follow_back"] is True
                if p.get("follow_box") is not None:
                    self.follow_box = p["follow_box"] is True
                if p.get("follow_rezero"):
                    self.follow.rezero()
                self._guide_side()
            for key in ("no_slow_stop", "finish_swing"):
                if p.get(key) is not None and hasattr(self.controller, key):
                    setattr(self.controller, key, p[key] is True)
            if p.get("forget_people") is not None and hasattr(guard, "forget_people"):
                guard.forget_people = p["forget_people"] is True
            hold = getattr(self.controller, "hold", None)
            if p.get("message_hold") is not None and hasattr(hold, "enabled"):
                hold.enabled = p["message_hold"] is True             # planner_hold.py: fewer new walking messages = fewer replans
                hold.reset()
            view = getattr(self, "mapview", None)
            if p.get("forget_stale") is not None and hasattr(view, "set_forget_stale"):
                view.set_forget_stale(p["forget_stale"] is True)
            if p.get("depth") is not None and getattr(guard, "depth_state", None) is not None:
                guard.depth_wanted = p["depth"] is True
                self._safe_log("depth_camera", {"wanted": guard.depth_wanted})
            out = self.walk_settings()
            if (speed is not None or turn is not None) and getattr(self, "walk_file", None):
                try:                                                  # kept for the next start of the page
                    Path(self.walk_file).write_text(json.dumps({"speed": out["speed"], "turn": out["turn"]}))
                except OSError:
                    pass
            self._safe_log("walk_settings", {"client": client, **{k: out[k] for k in ("mode", "height", "speed", "turn", "walk_floor", "normal_walk", "push_stop", "steady_arms", "no_slow_stop", "finish_swing", "forget_people", "forget_stale", "message_hold")},
                                            "follow": {k: out["follow"].get(k) for k in ("arm", "firm", "box")}})
            return out

    def clear_obstacle_memory(self, confirm: str, client: str = "local") -> dict:
        """Operator action: release the obstacle source's short-term memory (nav/footprint_guard) after the operator has SEEN the way is clear.
        Typed confirmation 'CLEAR MEMORY'; logged; never automatic (not on STOP, reset or re-arm); refused while the robot is (asked to be) moving."""
        with self._locked():
            if confirm != "CLEAR MEMORY":
                raise ValueError("type exactly: CLEAR MEMORY")
            if self.sup.armed:
                moving = (any(abs(v) > 1e-9 for v in self.sup.target) or any(abs(v) > 1e-9 for v in self.sup.ramp.value)
                          or any(abs(v) > 1e-9 for v in self.last_cmd))
                if moving or self.sup.held:
                    raise PermissionError("clear the obstacle memory only while standing: release every key / the HOLD button and wait "
                                          "until the robot stands (target zero), or disarm first")
            held = self.obstacle.clear_memory() if hasattr(self.obstacle, "clear_memory") else {}
            if self.sup.armed:
                self.sup._need_neutral = True              # like after STOP: a released heartbeat before any new motion
            self._safe_log("obstacle_memory_cleared", {"client": client, "held": {str(k): v for k, v in (held or {}).items()}})
            return {"cleared": True, "held": {str(k): v for k, v in (held or {}).items()}}

    def brake(self) -> None:
        """Arrival brake from the autonomy stack: zero the external command and the supervisor's ramp at once (IDLE next tick)."""
        with self.lock:
            self._external = (self.clock(), (0.0, 0.0, 0.0))
            self.sup.brake()
            self._safe_log("arrival_brake", {})

    def set_external_cmd(self, vx: float, vy: float, wz: float) -> None:
        """ROS /cmd_vel (or another planner). Used only in mode 'ros', and only while the UI heartbeat keeps arriving
        with the HOLD input pressed. A non-finite value raises and clears the external command (zero)."""
        with self.lock:
            try:
                cmd = tuple(finite_number(float(x) if isinstance(x, int) and not isinstance(x, bool) else x, k)
                            for x, k in ((vx, "vx"), (vy, "vy"), (wz, "wz")))
            except ValueError:
                self._external = None
                raise
            self._external = (self.clock(), cmd)

    # ---------------------------------------------------------------- skill permit (api/skill_permit.py)
    def set_skill_permit(self, permit, now: float | None = None) -> bool:
        """The autonomy loop passes the running skill task's permit every tick (None when no such task runs). Granted only while armed,
        within the hard ceilings, and never again for a task id that was revoked. Returns True when `permit` is the active one."""
        with self.lock:
            now = self.clock() if now is None else now
            cur = self._permit
            if permit is None:
                if cur is not None:
                    self._revoke("task ended", now)
                return False
            if cur is not None and cur.task_id == permit.task_id:
                return self._active_permit(now) is not None
            if cur is not None:
                self._revoke("replaced by another task", now)
            if permit.task_id in self._permit_revoked:
                return False
            why = permit.problems()
            if not self.sup.armed:
                why.append("not armed")
            if permit.expired(now):
                why.append("expired before it was applied")
            if why:
                self._permit_revoked.add(permit.task_id)
                self._safe_log("skill_permit_refused", {**permit.describe(), "why": why})
                return False
            self._permit, self._rear_used = permit, 0.0
            self._safe_log("skill_permit_granted", permit.describe())
            return True

    def _revoke(self, why: str, now: float) -> None:
        p = self._permit
        if p is None:
            return
        self._permit = None
        self._permit_revoked.add(p.task_id)
        self._safe_log("skill_permit_revoked", {"task_id": p.task_id, "why": why, "rear_used_m": round(self._rear_used, 3)})

    def _active_permit(self, now: float):
        """The permit if it applies on this tick: armed, input mode "ros", unexpired. Anything else revokes it for good."""
        p = self._permit
        if p is None:
            return None
        if not self.sup.armed:
            self._revoke("disarmed / STOP / fault", now)
        elif self.mode != "ros":
            self._revoke(f"input mode changed to {self.mode}", now)
        elif p.expired(now):
            self._revoke("expired", now)
        return self._permit

    def request_arm(self) -> dict:
        with self._locked():
            now = self.clock()
            code = self.sup.request_arm(now, self.controller_name)
            return {"code": code, "expires_in_s": self.lim.arm_challenge_ttl_s, "type_this": f"ARM {code}"}

    def confirm_arm(self, text: str, client: str = "local") -> tuple[bool, str]:
        prepare = getattr(self.controller, "prepare_arm", None)
        if prepare is not None:
            prepare()                       # slow work first, so the control loop keeps ticking
        with self._locked():
            now = self.clock()
            checks = self.preflight(now)
            failed = [c.name for c in checks if c.required and c.status != "ok"]
            ok, why = self.sup.confirm_arm(now, text, self.controller_name, not failed, failed)
            if not ok:
                return ok, why
            self.owner = client
            try:
                self.controller.on_arm(now, self.state)
            except Exception as e:  # noqa: BLE001
                self.sup.disarm(now, f"on_arm_failed: {type(e).__name__}: {e}")
                return False, f"controller refused to arm: {e}"
            return True, "armed"

    def _end_path(self) -> None:
        """Drop any loaded path or goal (lock-free: only flags and a generation counter)."""
        if self.nav is not None and hasattr(self.nav, "stop"):
            try:
                self.nav.stop()
            except Exception:  # noqa: BLE001
                pass

    def require_release(self) -> None:
        """A new path or goal was loaded (call under the lock): while armed, stand until every input has been released once."""
        if self.sup.armed:
            self.sup.target = (0.0, 0.0, 0.0)
            self.sup.held = False
            self.sup.ramp.reset()
            self.sup._need_neutral = True

    def disarm(self, reason: str = "operator") -> bool:
        self._end_path()
        if not self.lock.acquire(timeout=0.1):  # loop hung: act on the robot side at once, like STOP
            self.stop(f"disarm:{reason}")
            return True
        try:
            return self.sup.disarm(self.clock(), reason)
        finally:
            self.lock.release()

    def stop(self, source: str = "ui") -> bool:
        """Always acts. Returns True when the STOP went through the supervisor (latched, controller safe state). If the
        control thread is hung inside the lock, the controller's lock-free emergency_stop runs at once, the STOP is
        applied when the loop runs again, and this returns False (the UI then says: not confirmed, use the remote)."""
        self._end_path()
        if self.lock.acquire(timeout=0.1):
            try:
                self.sup.stop(self.clock(), source)
                return True
            finally:
                self.lock.release()
        now = self.clock()
        try:
            if self.controller is not None:
                self.controller.emergency_stop(now)
        finally:
            self.fault = self.fault or f"stop_while_loop_hung:{source}"
            self._pending_trip = f"stop_while_loop_hung:{source}"
            self._events.append({"t": now, "event": "stop_without_lock", "source": source})
        return False

    def reset_stop(self) -> None:
        """Clears the STOP latch and a latched fault (an operator action; only while disarmed)."""
        with self.lock:
            if self.sup.armed:
                return
            if self.fault is not None:
                self._safe_log("fault_reset", {"fault": self.fault, "detail": self.fault_detail})
            self.fault, self.fault_detail, self._pending_trip = None, None, None
            clear = getattr(self.controller, "clear_fault", None)
            old = clear() if callable(clear) else None
            if old:
                self._safe_log("fault_reset", {"fault": "controller", "detail": old})
            self.sup.reset_stop(self.clock())

    def damp(self) -> str:
        with self.lock:
            now = self.clock()
            self.sup.stop(now, "damp")
            r = self.controller.damp(now)
            self._log_event("damp", {"controller": self.controller_name, "result": r})
            return r

    def release_vendor(self, text: str) -> tuple[bool, str]:
        """HOLD STEP. Typed confirmation 'RELEASE VENDOR MODE'. Only disarmed, only with the lowcmd path."""
        with self.lock:
            if self.sup.armed:
                return False, "disarm first"
            if text.strip() != "RELEASE VENDOR MODE":
                self._log_event("release_refused", {"why": "typed confirmation does not match"})
                return False, "type exactly: RELEASE VENDOR MODE"
            if not getattr(self.io, "lowcmd_enabled", False):
                return False, "low-level path not enabled (start with --allow-lowcmd)"
            ok = self.io.release_vendor_mode()
            self._log_event("vendor_mode_released" if ok else "vendor_release_failed", {})
            return ok, "released: the vendor controller no longer balances the robot" if ok else "release failed"

    # ---------------------------------------------------------------- loop
    def _trip(self, reason: str, exc: BaseException | None = None, now: float | None = None) -> None:
        """Latch a fault and STOP (controller safe state first, then the log, best effort). Never raises."""
        now = self.clock() if now is None else now
        first = self.fault is None
        self.fault = self.fault or reason
        if exc is not None:
            self.fault_detail = f"{type(exc).__name__}: {exc}"
        try:
            if self.sup.armed or not self.sup.stop_latched:
                self.sup.stop(now, f"fault:{reason}")  # -> _on_transition -> controller.stop (zero / damping)
        except Exception as e:  # noqa: BLE001 - the supervisor itself failed: force the robot side
            try:
                self.sup.state = "disarmed"
                self.sup.stop_latched = True
                if self.controller is not None:
                    self.controller.emergency_stop(now)
            except Exception:  # noqa: BLE001
                pass
            self.fault_detail = f"{self.fault_detail}; stop failed: {type(e).__name__}: {e}"
        if first or exc is not None and self.tick_errors <= 3:
            self._safe_log("fault", {"reason": reason, "error": self.fault_detail or ""})

    def tick(self) -> None:
        """One control tick. UI-01: an exception never leaves this method; it latches a fault and STOP."""
        with self.lock:
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001
                self.tick_errors += 1
                self._trip(f"tick_exception:{type(e).__name__}", e)
                if self.tick_errors <= 3:
                    print(f"g1_runtime: tick exception (fault latched): {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            else:
                self._last_tick_ok = self.clock()

    def _runtime_fault(self, now) -> str | None:
        """Faults that end an armed run (latched). Fail closed on what the adapter reports."""
        if self._pending_trip:
            return self._pending_trip
        ex = self.meta.extra if self.meta is not None else {}
        temp = ex.get("motor_temp_max_c")
        if temp is not None and not (temp < self.cfg.motor_temp_max_c):
            return f"motor_temp:{temp:.0f}C"
        if ex.get("motor_error_any"):
            return "motor_error"  # T-MOTERR; meaning of the bits UNKNOWN: any bit set stops the run
        if self._tick_seen is not None and self._tick_seen[1] >= self.cfg.tick_frozen_samples:
            return "lowstate_tick_frozen"
        dc = self._disk_cache
        if dc is not None and dc[1] is not None and dc[1] / 1e9 < self.cfg.min_free_disk_gb:
            return "disk_low"
        return None

    def _tick(self) -> None:
        now = self.clock()
        self.ticks += 1
        if self._tick_times:
            self.max_period = max(self.max_period, now - self._tick_times[-1])
        self._tick_times.append(now)
        try:
            got = self.io.read_state()
        except Exception as e:  # noqa: BLE001 - a bad sample (mode_pr != 0, NaN, short array) is "no state", not a crash
            got = None
            self._safe_log("read_state_error", {"error": f"{type(e).__name__}: {e}"})
        if got is not None:
            st, meta = got
            new_sample = st.stamp != self._last_state_stamp
            self.state, self.meta = st, meta
            if new_sample:
                self._state_times.append(now)
                self._last_state_stamp = st.stamp
                tk = meta.extra.get("tick") if meta is not None else None
                if tk is not None:
                    prev = self._tick_seen
                    self._tick_seen = (tk, prev[1] + 1 if prev is not None and prev[0] == tk else 0)
            self.state_age = now - st.stamp
            self.runlog.state(st, meta)
            if self.sink is not None:
                self.sink.state(st, meta)
        else:
            self.state_age = None if self.state is None else now - self.state.stamp
        if self.state_age is not None and self.state_age < -self.cfg.future_stamp_tolerance_s:
            self.state_age = math.inf  # SR-08: a future stamp is a clock fault, never a fresh state
        elif self.state_age is not None and self.state_age < 0.0:
            self.state_age = 0.0  # a stamp taken microseconds after `now` (same clock): not a fault
        if self.cameras and now - self._last_cam >= 1.0 / self.cfg.camera_hz:
            self._last_cam = now
            for cam in self.cameras:
                try:
                    fr = cam.read()
                except Exception as e:  # noqa: BLE001
                    fr = None
                    self._safe_log("camera_error", {"name": cam.name, "error": str(e)})
                if fr is not None:
                    self.frames[cam.name] = fr
                    if self.sink is not None:
                        self.sink.frame(fr)
        tilt = self._tilt()
        lev = getattr(self, "leveler", None)
        if lev is not None:
            lev.update(now, self.state)
            self._log_level(lev)
        if tilt is not None and tilt > self.lim.max_tilt_deg:
            self._tilt_bad_t = now
        if self.sup.armed:
            rf = self._runtime_fault(now)
            if rf:
                self._pending_trip = None
                self._trip(rf, now=now)
        self._sync_walk_limits()
        permit = self._active_permit(now)
        if self.mode in ("ros", "waypoints") and self.sup.armed:
            env = None if permit is None else dataclasses.replace(self.lim, vx_min=permit.vx_min, vx_max=permit.vx_max,
                                                                   vy_max=permit.vy_max, wz_max=permit.wz_max)
            self.sup.set_target(self._source_target(now), self.mode, now=now, envelope=env)
        self._follow_tick(now)
        was_inhibited = self.sup.inhibited
        self.sup.check(now, self.state_age, tilt, self.controller.fault() if self.controller else "no controller")
        if self.sup.inhibited and not was_inhibited:          # heartbeat lost, deadman_action inhibit: IDLE now, stay armed
            if hasattr(self.controller, "brake_now"):
                self.controller.brake_now(now)
            hb = self.sup.heartbeat_age(now)
            self._safe_log("heartbeat_lost", {"heartbeat_age_ms": None if hb is None else round(1000 * hb, 1),
                                              "deadman_s": self.lim.deadman_timeout_s, "action": "inhibit"})
        cmd = self.sup.command(self.dt)
        permit = self._active_permit(now)                  # a trip in check() revokes it before anything is sent
        if self.sup.armed:
            if permit is None and getattr(self.controller, "walk_mode", 1) == 2:     # walk: only the forward clamp rises, to WALK_VX_MAX
                v = self.safety.limits.base_vel_max
                base, events = clamp_base(BaseVelocity(*cmd), dataclasses.replace(self.safety.limits, base_vel_max=(max(v[0], 1.0), v[1], v[2])))
            else:
                base, events = (self.safety.filter_base(BaseVelocity(*cmd)) if permit is None else clamp_base(BaseVelocity(*cmd), permit.limits))
            for e in events:
                self._log_event("s1_" + e.rule, {"subject": e.subject, "requested": e.requested, "applied": e.applied})
            cmd = (base.vx, base.vy, base.wz)
            if self.mode == "ros" and now <= getattr(self, "_grab_until", -math.inf):
                self.obstacle_info = {"reason": "off_grabbing"}                    # operator 2026-12-14: no guard while grabbing
            else:
                cmd = self._obstacle_stage(now, cmd, permit)  # tightening only; a stop is an explicit zero step (streaming continues)
            cmd = self._push_stop(now, cmd, permit)
            self.last_cmd = cmd
            if hasattr(self.controller, "nav_normal_walk"):
                self.controller.driving_nav = self.mode == "waypoints"
            info = self.controller.step(now, self.dt, self.state, cmd)
            navlog = getattr(self, "navlog", None)
            if navlog is not None:
                navlog.track(now, self.nav, self.state, self.controller, cmd)
            self.runlog.command({"t": now, "controller": self.controller_name, "target": list(self.sup.target),
                                 "cmd": list(cmd), "source": self.sup.source, "held": self.sup.held,
                                 "permit": None if permit is None else permit.task_id,
                                 "obstacle": self.obstacle_info, **(info or {}),
                                 **({} if not getattr(self.controller, "_ub", None) else     # what the arm was told (task only)
                                    {"ub": [round(float(v), 3) for v in self.controller._ub["body"]]})})
        else:
            if self.push_guard is not None:
                self.push_guard.reset()
            self.pushed = None
            self.last_cmd = cmd
            if self.controller is not None:                 # MEDIUM-5: no controller selected is not a tick fault
                self.controller.idle(now, self.state)
        if self.shadow is not None and self.state is not None and self.state_age is not None and 0 <= self.state_age <= self.lim.state_stale_s:
            try:
                self.last_shadow = self.shadow.step(self.state, cmd)
            except Exception as e:  # noqa: BLE001 - the shadow never commands; its failure is not a robot fault
                self.last_shadow = {"error": str(e)}
        if now - self._last_plot >= 0.1 - 1e-9:
            self._last_plot = now
            self._plot.append(self._plot_row(now, tilt))

    def set_follow(self, mode: str, confirm: str = "") -> tuple[bool, str]:
        """Page card: off | measure | hold | free. Off always works; the others need ARM, the Joystick tab and no key pressed."""
        from ..nav.hand_follow import MODES

        with self._locked():
            if mode not in MODES:
                return False, "unknown follow mode"
            if mode == "off":
                self._follow_off("operator")
                return True, ""
            if mode == "person":
                return self._start_person()
            if mode != "measure":       # 2026-12-16: the pull reading walked the robot backwards; no walking until a recording is analysed
                return False, "measure only: the pull reading is not reliable yet"
            if not hasattr(self.controller, "follow_arms"):
                return False, "this controller cannot hold the arms"
            if not self.sup.armed or self.mode != "teleop":
                return False, "arm first, on the Joystick tab"
            if self._follow_keys:
                return False, "release every key first"
            if mode == "free" and confirm != "FOLLOW":
                return False, "type exactly: FOLLOW"
            self.follow_why = ""
            if self.follow_mode == "person":
                self._follow_off("operator")
            if self.follow_mode == "off":
                self.follow.reset()
                self.person.reset()
                if getattr(self, "_follow_lower", None) is None:      # else it is still the value saved before
                    self._follow_steady = self.controller.steady_upper_body
                self._follow_lower = None
                self.controller.steady_upper_body = self.controller.follow_arms = True
            self.follow_mode = mode
            self._start_watch()
            self._safe_log("follow", {"mode": mode})
            return True, ""

    def _start_watch(self) -> None:
        t = getattr(self, "_person_thread", None)
        if t is None or not t.is_alive():
            self._person_thread = threading.Thread(target=self._watch_person, daemon=True, name="follow-person")
            self._person_thread.start()

    def _start_person(self) -> tuple[bool, str]:
        """"Follow person": walk after whoever stands in front, until switched off. No arm. The obstacle guard stays on. Lock held."""
        if not self.sup.armed or self.mode != "teleop":
            return False, "arm first, on the Joystick tab"
        if self._follow_keys:
            return False, "release every key first"
        if getattr(getattr(getattr(self, "obstacle", None), "distance", None), "lidar", None) is None:
            return False, "no lidar"
        self._follow_off("operator")
        self.person.reset()
        self._via, self._stopped_at = None, None
        self.follow_why, self.follow_mode, self._person_since = "", "person", self.clock()
        self._start_watch()
        self._safe_log("follow", {"mode": "person"})
        return True, ""

    def _guard_person(self, at) -> None:
        """Tell the obstacle guard where the person followed is (None = nobody: it sees them as anything else)."""
        guard = getattr(getattr(self, "obstacle", None), "distance", None)
        if hasattr(guard, "person"):
            guard.person = None if at is None else (float(at[0]), float(at[1]))

    def _person_tick(self, now: float) -> None:
        """Lock held. The obstacle stage still runs after this, on the command set here."""
        seen = self.person.age(now)
        if self._follow_keys:
            return self._follow_off("a drive key was pressed")
        if self.sup.inhibited or self.sup._need_neutral:             # a short gap of the page: stand, go on when it is back
            self._stopped_at = getattr(self, "_stopped_at", None) or now
            if now - self._stopped_at > 3.0:
                return self._follow_off("stopped (page connection lost or pushed)")
            self.sup.set_target((0.0, 0.0, 0.0), "follow")
            self._follow_moving = False
            return
        self._stopped_at = None
        if self.person.lost:
            return self._follow_off("lost you")
        if seen == float("inf") and now - self._person_since > 8.0:
            return self._follow_off("nobody in front")
        hb = self.sup.heartbeat_age(now)
        via = getattr(self, "_via", None)
        rear = None
        try:
            rear = self.obstacle.distance(-1) if getattr(self, "follow_back", True) else None
        except Exception:  # noqa: BLE001 - no reading: no step back
            pass
        # the sensors see little low behind: step back only with 0.8 m of nothing they know of
        vx, wz = self.person.drive(now, via, rear is not None and rear > 0.8) if hb is not None and 0.0 <= hb <= self.lim.deadman_timeout_s else (0.0, 0.0)
        self._guard_person(self.person.at if seen <= 0.5 else None)
        moving = vx != 0.0 or wz != 0.0
        self.sup.set_target((vx, 0.0, wz), "follow")
        if self._follow_moving and not moving:
            self.sup.ramp.reset()
            if hasattr(self.controller, "brake_now") and not getattr(self.controller, "finish_swing", False):
                self.controller.brake_now(now)                      # with "finish the step" the controller ends the walk itself
        self._follow_moving = moving
        if now - self._follow_log >= 0.2:
            self._follow_log = now
            self._safe_log("follow_person", {"person": self._person, "via": via, "guard": (getattr(self, "obstacle_info", None) or {}).get("reason"), "age": round(min(seen, 99.0), 2), "vx": round(vx, 2), "wz": round(wz, 2)})

    def _follow_off(self, why: str) -> None:
        if self.follow_mode == "off":
            return
        was, self.follow_mode, self._follow_moving = self.follow_mode, "off", False
        ref = self.follow.ref
        self.follow.reset()
        if was == "person":                                          # no arm was touched; stand now
            self._guard_person(None)
            self.sup.set_target((0.0, 0.0, 0.0), "follow")
            self.sup.ramp.reset()
            if hasattr(self.controller, "brake_now"):
                self.controller.brake_now(self.clock())
        elif self.sup.armed and ref is not None and getattr(self.controller, "follow_arms", False):
            self._follow_lower = (list(ref), self.clock())           # still holding the arms: _lower_arm lets them down slowly
        else:
            self._release_arms()
        self.follow_why, self._person = why, None
        self._guide_side()
        self._safe_log("follow", {"mode": "off", "why": why})

    def _release_arms(self) -> None:
        self._follow_lower = None
        if hasattr(self.controller, "follow_arms"):
            self.controller.follow_arms = False
            self.controller.follow_ref = None
            self.controller.steady_upper_body = bool(self._follow_steady)

    def _lower_arm(self, now: float) -> None:
        """Follow switched off with a hand out: it went back to the body at once and could hit something (robot, 2026-12-16).
        Ease it down to the hanging pose first, then give the arms back to the walking policy."""
        lower = getattr(self, "_follow_lower", None)
        if lower is None:
            return
        if not self.sup.armed:                                       # disarm has its own arm handling
            self._release_arms()
            return
        ref, last = lower
        step = LOWER_RAD_S * max(0.0, min(0.1, now - last))
        goal = [0.0, 0.0, 0.0, *HANG["left"], *HANG["right"]]
        ref = [r + max(-step, min(step, g - r)) for r, g in zip(ref, goal)]
        if max(abs(g - r) for r, g in zip(ref, goal)) < 1e-3:
            self._release_arms()
            return
        self.controller.follow_ref, self._follow_lower = ref, (ref, now)

    def _guide_side(self) -> None:
        """Tell the obstacle guard which side the person leading stands on (0 = nobody, or the page switch is off)."""
        guard = getattr(getattr(self, "obstacle", None), "distance", None)
        if not hasattr(guard, "guide_side"):
            return
        on = getattr(self, "follow_mode", "off") not in ("off", "person") and getattr(self, "follow_box", False)
        guard.guide_side = (1 if self.follow.arm == "left" else -1) if on else 0

    def _find_person(self, now: float):
        """[x ahead, y left] of the person at the offered hand, from the newest lidar scan; None = not seen. Never raises."""
        try:
            guard = getattr(getattr(self, "obstacle", None), "distance", None)
            frame = guard.lidar.latest()
            if frame is None or now - frame.stamp > 0.5:
                return None
            joints = dict(zip(self.state.joint_names, self.state.joint_pos))
            height = guard.cfg.pelvis_height_m
            p = waist_correct(frame.points, [joints[n] for n in WAIST_JOINTS], height)
            p = gravity_align(p, *roll_pitch(self.state.imu.quat))
            side = 0 if getattr(self, "follow_mode", "") == "person" else 1 if self.follow.arm == "left" else -1
            fix = getattr(getattr(self, "nav", None), "fix", None)             # (stamp, x, y, yaw) from the localiser
            pose = None if fix is None or self.clock() - fix[0] > 0.5 else (fix[1], fix[2], fix[3])
            at = self.person.update(now, p, side, yaw_from_quat(self.state.imu.quat), pose)
            return None if at is None else [round(at[0], 2), round(at[1], 2)]
        except Exception:  # noqa: BLE001 - a measurement only
            return None

    def _way_to_person(self):
        """The point to walk to on the way round what the guard sees, or None (nothing to go round is found: straight). Never raises."""
        try:
            cells = self.obstacle.distance.near_cells()
            if self.follow_mode != "person" or self._person is None or not cells:
                return None
            return local_route.steer(without_person(np.asarray(cells, float), self._person), self._person)
        except Exception:  # noqa: BLE001 - without it the robot heads straight at the person, guarded as before
            return None

    def _watch_person(self) -> None:
        """Its OWN thread: lidar work in the control loop made it miss its 0.15 s deadline and disarm the robot (2026-12-16)."""
        while self.follow_mode != "off":
            self._person = self._find_person(self.clock())
            self._via = self._way_to_person()                       # also here, not in the control loop: it takes milliseconds
            time.sleep(0.15)
        self._person = None

    def _follow_tick(self, now: float) -> None:
        """Lock held. The hand's wish becomes the target only while that mode allows motion; the obstacle stage still runs after."""
        if self.follow_mode == "off":
            self._lower_arm(now)
            return
        if not self.sup.armed or self.mode != "teleop" or not hasattr(self.controller, "follow_arms"):
            self._follow_off("disarmed or left the Joystick tab")
            return
        if self.follow_mode == "person":
            self._lower_arm(now)                                     # an arm still out from measure keeps going down
            self._person_tick(now)
            return
        q = {} if self.state is None else dict(zip(self.state.joint_names, self.state.joint_pos))
        taus = None if self.state is None or getattr(self, "meta", None) is None else self.meta.extra.get("motor_tau")
        tau = None if taus is None else dict(zip(self.state.joint_names, taus))
        vx, wz = self.follow.update(now, q, not self._follow_moving, tau)
        if self.follow.trip:
            self.sup.ramp.reset()
            self._follow_off("arm force too high (%s)" % self.follow.trip)
            return
        self.controller.follow_ref = self.follow.ref
        self._guide_side()
        hb = self.sup.heartbeat_age(now)
        alive = not self.sup.inhibited and not self.sup._need_neutral and hb is not None and 0.0 <= hb <= self.lim.deadman_timeout_s
        allowed = self.follow_mode == "free" and alive or self.follow_mode == "hold" and self.sup.motion_authorised(now)
        if self._follow_keys:
            self._follow_moving = False
        else:
            tgt = (vx, 0.0, wz) if allowed else (0.0, 0.0, 0.0)
            moving = any(abs(v) > 1e-9 for v in tgt)
            self.sup.set_target(tgt, "follow")
            if self._follow_moving and not moving:             # let go: stop now, no ramp down
                self.sup.ramp.reset()
                if hasattr(self.controller, "brake_now"):
                    self.controller.brake_now(now)
            self._follow_moving = moving
        if self.follow_mode == "measure" and getattr(self.follow, "prompt", ""):
            if now - getattr(self, "_rec_log", 0.0) >= 0.1:
                self._rec_log = now
                self._safe_log("follow_rec", {**self.follow.sample(q, tau), "person": self._person})
        if now - self._follow_log >= 0.5:
            self._follow_log = now
            self._safe_log("follow", {"mode": self.follow_mode, "allowed": allowed, **self.follow.info})

    def _push_stop(self, now: float, cmd: tuple, permit=None) -> tuple:
        """The robot's motion differs from the command (someone pushes, holds or turns it): command zero NOW and stay armed and standing, the
        same state as a lost heartbeat (inhibit): motion again only after the operator released every key / HOLD once. Never raises.
        Not judged while a non-navigation skill permit drives (a door task pushes and pulls on purpose; the skill has its own checks)."""
        g = self.push_guard
        if g is None:
            return cmd
        if not getattr(self, "push_on", True):
            g.reset()
            return cmd
        if getattr(self, "follow_mode", "off") not in ("off", "person"):       # being pulled is the point here
            g.reset()
            return cmd
        if permit is not None and getattr(permit, "skill", "") != "nav":     # a door / handle skill pushes and pulls on purpose; a nav walk is judged
            g.reset()
            return cmd
        try:
            got = self.push_pose() if self.push_pose is not None else None
            pose, pose_t = (None, None) if got is None else (tuple(got[:3]), got[3] if len(got) > 3 else None)
            why = g.update(now, pose, cmd, pose_t)
            blind = pose is None and max(abs(v) for v in cmd) >= g.cfg.still_cmd
        except Exception as e:  # noqa: BLE001 - a broken check must not look like "nobody is pushing": stop (only while moving), say why
            if max(abs(v) for v in cmd) < g.cfg.still_cmd:
                return cmd
            why, blind = f"push_check_error:{type(e).__name__}", False
        if blind:                                                           # walking with no odometry pose: not judged; say so (once per 5 s)
            if now - self._push_blind_log >= 5.0:
                self._push_blind_log = now
                self._safe_log("push_guard_blind", {"reason": "no odometry pose"})
        if why is None:
            return cmd
        g.reset()
        self.pushed = {"t": now, "why": why, "cmd": [round(float(v), 3) for v in cmd]}
        self.sup._inhibit(now)
        if hasattr(self.controller, "brake_now"):
            self.controller.brake_now(now)
        self._safe_log("pushed_stop", self.pushed)
        return (0.0, 0.0, 0.0)

    def _obstacle_stage(self, now: float, cmd: tuple, permit=None) -> tuple:
        if permit is not None and not self.obstacle.has_sensor and math.hypot(cmd[0], cmd[1]) > 0.0:
            return self._permit_no_sensor(now, cmd, permit)
        if permit is not None and cmd[0] < 0.0:             # a wired rear sensor decides first; the operator's rear budget still caps it
            cmd = self._rear_budget(cmd, permit)
        if hasattr(self.obstacle, "measured_yaw"):        # P6 HIGH-2: the memory's turn release uses the MEASURED heading (IMU)
            self.obstacle.measured_yaw = self._measured_yaw()
        try:
            res = self.obstacle.apply(cmd)
        except Exception as e:  # noqa: BLE001 - a broken stage fails closed
            from humanoid_arc_bme.onboard.nav.obstacle_stage import StageResult
            res = StageResult((0.0, 0.0, 0.0), 0.0, "bad_reading", None, 0.0, 0, f"stage error: {type(e).__name__}")
        self.obstacle_info = res.to_dict()
        if hasattr(self.controller, "guard_limited"):      # walk-hold (groot): a command the guard limited is never raised by the controller
            self.controller.guard_limited = bool(res.scale < 1.0 or res.reason in ("hold", "release_hold", "stopdist", "blocked", "turn_only"))
        key = (res.reason, res.warning, res.scale < 1.0)
        if key != self._obstacle_key:  # log state changes only, not every tick
            self._obstacle_key = key
            self._safe_log("obstacle_cap" if res.scale < 1.0 else "obstacle_state", {**self.obstacle_info, "requested": list(cmd)})
        out = res.cmd
        # "follow person": the guard may stop the walk but never the turn towards the person (operator, 2026-12-16). Not when it is blind.
        if (getattr(self, "follow_mode", "off") == "person" and cmd[2] != 0.0 and out[2] == 0.0
                and res.reason not in ("no_sensor", "no_reading", "bad_reading", "bad_command")):
            out = (out[0], out[1], cmd[2])
        # defence in depth: whatever the stage returned, never exceed the input magnitude or flip a sign
        if not all(math.isfinite(o) and abs(o) <= abs(c) + 1e-12 and o * c >= 0 for o, c in zip(out, cmd)):
            out = (0.0, 0.0, 0.0)
        return tuple(out)

    def _obstacle_source_status(self):
        src = getattr(self.obstacle, "distance", None)
        fn = getattr(src, "peek", None) or getattr(src, "status", None)     # peek: no socket reads from the status thread
        if not callable(fn):
            return None
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - status only
            return {"error": type(e).__name__}

    def _measured_yaw(self):
        """IMU yaw of the current state when it is fresh (<= state_stale_s), else None (the stage then never releases by turning)."""
        try:
            age = self.state_age
            if self.state is None or age is None or not (0.0 <= age <= self.lim.state_stale_s):
                return None
            from humanoid_arc_bme.onboard.geometry import yaw_from_quat
            y = float(yaw_from_quat(self.state.imu.quat))
            return y if math.isfinite(y) else None
        except Exception:  # noqa: BLE001 - no IMU: unknown heading (fail closed)
            return None

    def _rear_budget(self, cmd: tuple, permit) -> tuple:
        """Reverse under a permit: at most rear_speed_max, in total at most rear_budget_m (counted here), else zero."""
        vx, vy, wz = cmd
        left = permit.rear_budget_m - self._rear_used
        if left <= 0.0 or permit.rear_speed_max <= 0.0:
            return (0.0, 0.0, 0.0)
        k = min(1.0, permit.rear_speed_max / math.hypot(vx, vy))
        self._rear_used += abs(vx * k) * self.dt
        return (vx * k, vy * k, wz * k)

    def _permit_no_sensor(self, now: float, cmd: tuple, permit) -> tuple:
        """No obstacle distance source and a skill permit: forward/lateral translation capped at the permit's profile speed (instead of the
        global S1 speed); reverse only inside the operator's rear budget at the rear speed cap, counted every tick, then blocked."""
        vx, vy, wz = cmd
        if vx < 0.0:
            left = permit.rear_budget_m - self._rear_used
            sp = math.hypot(vx, vy)
            if left <= 0.0 or permit.rear_speed_max <= 0.0:
                out, reason = (0.0, 0.0, 0.0), "rear_budget_used" if permit.rear_budget_m > 0 else "no_sensor"
            else:
                k = min(1.0, permit.rear_speed_max / sp)
                out, reason = (vx * k, vy * k, wz * k), "rear_permit"
                self._rear_used += abs(out[0]) * self.dt
        else:
            sp = math.hypot(vx, vy)
            k = min(1.0, permit.limits.base_vel_max[0] / sp) if sp > 0 else 1.0
            out, reason = (vx * k, vy * k, wz * k), "permit_no_sensor"
        self.obstacle_info = {"distance": None, "cap": None, "scale": 1.0, "reason": reason, "direction": -1 if vx < 0 else 1,
                              "warning": f"NO OBSTACLE SENSOR: skill permit {permit.task_id}", "rear_used_m": round(self._rear_used, 3)}
        key = (reason, permit.task_id)
        if key != self._obstacle_key:
            self._obstacle_key = key
            self._safe_log("obstacle_permit", {**self.obstacle_info, "requested": list(cmd)})
        if not all(math.isfinite(o) and abs(o) <= abs(c) + 1e-12 and o * c >= 0 for o, c in zip(out, cmd)):
            out = (0.0, 0.0, 0.0)
        return tuple(out)

    # ---------------------------------------------------------------- the independent supervisor (UI-01)
    def supervise(self, now: float | None = None) -> str | None:
        """Runs in its own thread (start()), independent of the control thread; tests call it directly.
        Refreshes the free-disk cache, and while armed disarms when the control loop is dead or stalled."""
        now = self.clock() if now is None else now
        dc = self._disk_cache
        if dc is None or not (0.0 <= now - dc[0] < 2.0):
            try:
                self._disk_cache = (now, self._disk_free(str(self.runlog.dir)), None)
            except OSError as e:
                self._disk_cache = (now, None, str(e))
        if not self.sup.armed:
            return None
        dead = self._thread is not None and not self._thread.is_alive()
        age = self.loop_age(now)
        if not (dead or age is None or not (-_AGE_SKEW_S <= age <= self.cfg.tick_deadline_s)):
            return None
        reason = "control_thread_dead" if dead else f"control_loop_stalled:{'never' if age is None else f'{age:.3f}s'}"
        c = self.controller
        try:
            if c is not None:
                c.emergency_stop(now)  # robot side first, without the runtime lock (the control thread may hold it)
        except Exception as e:  # noqa: BLE001
            self.fault_detail = f"emergency_stop failed: {type(e).__name__}: {e}"
        if self.lock.acquire(timeout=0.05):
            try:
                self._trip(f"watchdog:{reason}", now=now)
            finally:
                self.lock.release()
        else:  # the control thread is stuck inside a tick: it applies the trip when (if) it runs again
            self.fault = self.fault or f"watchdog:{reason}"
            self._pending_trip = f"watchdog:{reason}"
            self._events.append({"t": now, "event": "watchdog_trip_pending", "reason": reason})
        return reason

    def _supervise_loop(self) -> None:
        while not self._stop_evt.wait(0.02):
            try:
                self.supervise()
            except Exception as e:  # noqa: BLE001 - the watchdog must survive
                self._events.append({"t": self.clock(), "event": "supervisor_error", "error": f"{type(e).__name__}: {e}"})

    def _log_level(self, lev) -> None:
        """Once a second: how level the scan is, and what the guard's nearest forward hits are (to see why it stops)."""
        info = lev.last
        if not info.get("fresh"):
            return
        info["fresh"] = False
        row = {k: v for k, v in info.items() if k != "fresh"}
        dist = getattr(self.obstacle, "distance", None)
        if hasattr(dist, "peek"):
            try:
                fwd = dist.peek().get("fwd") or {}
                row.update(fwd_m=fwd.get("distance"), fwd_points_cm=fwd.get("used"))
            except Exception:
                pass
        self._safe_log("lidar_level", row)

    def _tilt(self):
        return None if self.state is None else tilt_deg_from_quat(self.state.imu.quat)

    def _plot_row(self, now, tilt) -> dict:
        st = self.state
        return {"t": round(now - self._tick_times[0] if self._tick_times else 0.0, 3), "wall": self.wall(),
                "vx_target": self.sup.target[0], "vx": self.last_cmd[0], "vy": self.last_cmd[1], "wz": self.last_cmd[2],
                "state_age_ms": None if self.state_age is None else 1000 * self.state_age, "tilt_deg": tilt,
                "gyro_z": None if st is None else st.imu.gyro[2], "loop_hz": self._rate(self._tick_times),
                "armed": self.sup.armed, "obstacle_scale": (self.obstacle_info or {}).get("scale"), "temp_max_c": (self.meta.extra.get("motor_temp_max_c") if self.meta else None),
                "shadow_err": None if not self.last_shadow else self.last_shadow.get("max_target_minus_measured")}

    def _rate(self, times) -> float:
        times = tuple(times)  # a C-level copy: safe while the control thread appends (status() takes no lock)
        if len(times) < 2:
            return 0.0
        now = self.clock()
        return float(sum(1 for t in times if now - t <= 1.0))

    def run(self, seconds: float) -> None:
        """Blocking loop for `seconds` (tests / CLI). The server uses start()/close()."""
        end = self.clock() + seconds
        nxt = self.clock()
        while self.clock() < end and not self._stop_evt.is_set():
            self.tick()
            # absolute deadlines (2026-11-27: 'sleep(dt - tick time)' lost the OS wake-up latency every tick: 44-46 Hz instead of 50 on the
            # Orin under load); a loop more than one period behind resyncs instead of bursting
            nxt += self.dt
            delay = nxt - self.clock()
            if delay < -self.dt:
                nxt, delay = self.clock(), 0.0
            self.sleep(max(0.0, delay))

    def start(self) -> None:
        self._thread = threading.Thread(target=self.run, args=(float("inf"),), name="g1-control", daemon=True)
        self._thread.start()
        self._sup_thread = threading.Thread(target=self._supervise_loop, name="g1-supervisor", daemon=True)
        self._sup_thread.start()

    def close(self) -> None:
        got = self.lock.acquire(timeout=1.0)
        try:
            if self.sup.armed:
                self.sup.disarm(self.clock(), "shutdown")
        finally:
            if got:
                self.lock.release()
        if self.sup.armed and self.controller is not None:  # could not take the lock: the loop is hung
            self.controller.emergency_stop(self.clock())
        self._stop_evt.set()
        for t in (self._thread, self._sup_thread):
            if t:
                t.join(timeout=2.0)
        for c in self._built.values():
            c.close()
        for cam in self.cameras:
            cam.close()
        self.io.close()
        if self.sink is not None:
            self.sink.close()
        self.runlog.close()

    # ---------------------------------------------------------------- views
    def preflight(self, now: float | None = None) -> list[Check]:
        """Lock-free (UI-07): reads attributes the control thread updates; no syscall except a stale disk cache."""
        if True:
            now = self.clock() if now is None else now
            L = self.lim
            out = []
            out.append(Check("stop_not_latched", "fail" if self.sup.stop_latched else "ok",
                             "STOP is latched: press Reset STOP" if self.sup.stop_latched else "no latched STOP"))
            out.append(Check("no_fault", "fail" if self.fault else "ok",
                             f"latched fault {self.fault} ({self.fault_detail or ''}): fix the cause, then Reset STOP"
                             if self.fault else "no latched fault"))
            if self.state_age is None:
                out.append(Check("state_fresh", "fail", "no robot state received"))
            else:
                out.append(Check("state_fresh", "ok" if self.state_age <= L.state_stale_s else "fail",
                                 f"state age {1000 * self.state_age:.0f} ms (limit {1000 * L.state_stale_s:.0f} ms)"))
            sr = self._rate(self._state_times)
            out.append(Check("state_rate", "ok" if sr >= 0.8 * self.cfg.control_hz else "fail",
                             f"{sr:.0f} new states/s at the loop (need >= {0.8 * self.cfg.control_hz:.0f})"))
            lr = self._rate(self._tick_times)
            mlh = float(getattr(self.cfg, "min_loop_hz", 0.9 * self.cfg.control_hz))
            out.append(Check("loop_rate", "ok" if lr >= mlh else "fail",
                             f"{lr:.0f} Hz (need >= {mlh:.0f}); max period {1000 * self.max_period:.0f} ms"))
            tilt = self._tilt()
            bad_t = self._tilt_bad_t
            settle = float(getattr(self.cfg, "upright_settle_s", 0.5))
            if tilt is None:
                out.append(Check("upright", "unknown", "no IMU yet"))
            elif tilt > L.max_tilt_deg:
                out.append(Check("upright", "fail", f"pelvis tilt {tilt:.1f} deg (limit {L.max_tilt_deg:.0f})"))
            elif bad_t is not None and 0.0 <= now - bad_t < settle:       # upright now, not yet for settle_s: wait (debounce)
                out.append(Check("upright", "fail", f"settling: tilt {tilt:.1f} deg now, above {L.max_tilt_deg:.0f} deg "
                                                    f"{now - bad_t:.2f} s ago (needs {settle:.1f} s upright)"))
            else:
                out.append(Check("upright", "ok", f"pelvis tilt {tilt:.1f} deg (limit {L.max_tilt_deg:.0f})"))
            meta = self.meta
            ex = meta.extra if meta is not None else {}
            temp = ex.get("motor_temp_max_c")
            if temp is None:
                out.append(Check("motor_temp", "unknown", "not in this state source", required=False))
            else:
                out.append(Check("motor_temp", "ok" if temp < self.cfg.motor_temp_max_c else "fail",
                                 f"max {temp:.0f} C (limit {self.cfg.motor_temp_max_c:.0f}; checked every tick while armed)"))
            if "motor_error" in ex:
                bad = [i for i, b in enumerate(ex["motor_error"]) if b]
                out.append(Check("motor_error", "fail" if bad else "ok",
                                 f"motorstate != 0 on motors {bad} (bit meaning UNKNOWN: fail closed)" if bad else "all motorstate 0"))
            else:
                out.append(Check("motor_error", "unknown", "not in this state source", required=False))
            out.append(Check("battery", "unknown", "not read by this runtime (not in rt/lowstate); check the vendor app/remote",
                             required=False))
            dc = self._disk_cache
            if dc is None or not (0.0 <= now - dc[0] <= 5.0):
                try:
                    dc = (now, self._disk_free(str(self.runlog.dir)), None)
                except OSError as e:
                    dc = (now, None, str(e))
                self._disk_cache = dc
            if dc[1] is None:
                out.append(Check("disk", "fail", dc[2] or "unknown"))
            else:
                free = dc[1] / 1e9
                out.append(Check("disk", "ok" if free >= self.cfg.min_free_disk_gb else "fail",
                                 f"{free:.1f} GB free in {self.runlog.dir} (need {self.cfg.min_free_disk_gb})"))
            la = self.loop_age(now)
            out.append(Check("control_loop", "ok" if la is not None and -_AGE_SKEW_S <= la <= self.cfg.tick_deadline_s else "fail",
                             "no tick yet" if la is None else f"last good tick {1000 * la:.0f} ms ago "
                             f"(limit {1000 * self.cfg.tick_deadline_s:.0f} ms; {self.tick_errors} tick errors)"))
            out.append(Check("run_log", "ok" if not self.runlog.closed else "fail", str(self.runlog.dir)))
            yr = time.gmtime(self.wall()).tm_year
            out.append(Check("wall_clock", "ok" if yr >= 2026 else "fail", f"year {yr} (log timestamps)", required=False))
            if self.controller is None:
                out.append(Check("controller", "fail", self._select_error or "none selected"))
            else:
                ok, why = self.controller.ready()
                out.append(Check("controller", "ok" if ok else "fail", f"{self.controller_name}: {why}"))
            out.append(Check("limits_validated", "ok" if self.safety.limits.validated_on_robot else "unknown",
                             "S1 limits validated on the robot" if self.safety.limits.validated_on_robot
                             else "placeholders (B3.3); required only for the policy controller on the robot", required=False))
            hb = self.sup.heartbeat_rate(now)
            out.append(Check("ui_heartbeat", "ok" if hb >= L.heartbeat_min_hz else "fail",
                             f"{hb:.0f} Hz (need >= {L.heartbeat_min_hz:.0f}); checked again at arming", required=False))
            return out

    def status(self) -> dict:
        """Lock-free snapshot (UI-07): never waits for the control loop."""
        if True:
            now = self.clock()
            checks = self.preflight(now)
            green = all(c.status == "ok" for c in checks if c.required)
            st = self.state
            return {
                "supervisor": self.sup.status(now), "owner": self.owner if self.sup.armed else None, "controller": self.controller_name, "controllers": self.controller_names(),
                "controller_status": self.controller.status() if self.controller else None, "mode": self.mode,
                "cmd": list(self.last_cmd), "preflight_green": green, "preflight": [c.to_dict() for c in checks],
                "state_age_ms": None if self.state_age is None else 1000 * self.state_age,
                "state_hz": self._rate(self._state_times), "loop_hz": self._rate(self._tick_times),
                "tilt_deg": self._tilt(), "imu": None if st is None else st.imu.to_dict(),
                "meta": None if self.meta is None else {"mode_machine": self.meta.mode_machine, **self.meta.extra},
                "limits": self.lim.to_dict(), "s1_base_vel_max": list(self.safety.limits.base_vel_max),
                "cameras": sorted(self.frames), "shadow": None if self.last_shadow is None else
                {k: v for k, v in self.last_shadow.items() if k != "targets"},
                "nav": self._nav_status(), "obstacle": self.obstacle_info,
                "fault": self.fault, "fault_detail": self.fault_detail, "tick_errors": self.tick_errors,
                "loop_age_ms": None if self.loop_age(now) is None else 1000 * self.loop_age(now),
                "loop_hz_min": float(getattr(self.cfg, "min_loop_hz", 0.9 * self.cfg.control_hz)),
                "heartbeat_age_ms": None if self.sup.heartbeat_age(now) is None else round(1000 * self.sup.heartbeat_age(now), 1),
                "heartbeat_max_gap_ms": round(1000 * self.sup.heartbeat_max_gap(now), 1),
                "heartbeat_seq": (self.__dict__.get("_hb_seq") or {}).get(self.owner if self.owner is not None else "local"),
                "heartbeat_seq_dropped": sorted(self.__dict__.get("_hb_seq_dropped") or ()),   # P6 LOW-5: clients that stopped sending seq
                "obstacle_source": self._obstacle_source_status(),        # nearest reading / point / side: Monday step 1 self-hit check
                "deadman_timeout_s": self.lim.deadman_timeout_s,
                "lowcmd": {"enabled": bool(getattr(self.io, "lowcmd_enabled", False)), "vendor_released": bool(getattr(self.io, "vendor_released", False))},
                "events": list(tuple(self._events))[-30:], "run_dir": str(self.runlog.dir), "uptime_s": self.wall() - self.started_wall,
                "pid": os.getpid(),
                **self._stand_status(),
            }

    def _stand_status(self) -> dict:
        """STAND HOLD (the controller keeps the robot standing with IDLE while disarmed): what the UI shows instead of a bare DISARMED."""
        try:
            cs = self.controller.status() if self.controller else {}
        except Exception:  # noqa: BLE001
            cs = {}
        hold = bool(cs.get("stand_hold")) and not self.sup.armed
        return {"stand_hold": hold, "stand_message": ("STAND HOLD: the controller streams IDLE (zero speed, arms released); every motion "
                                                      "command is inhibited until you arm again") if hold else None}

    def _nav_status(self):
        if self.nav is None:
            return None
        try:
            return self.nav.status()
        except Exception as e:  # noqa: BLE001 - read without the lock; a concurrent update is not worth a 500
            return {"error": f"{type(e).__name__}: {e}"}

    def plots(self, since_wall: float = 0.0) -> list[dict]:
        return [r for r in tuple(self._plot) if r["wall"] > since_wall]
