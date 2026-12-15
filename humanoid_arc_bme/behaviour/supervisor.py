"""Behaviour supervisor of the G1: the bracket LYING -> GETUP -> HANDOVER -> SONIC (walk / grab) -> FALL_REFLEX -> SETTLE -> next get-up
(docs/behaviour_chain.md sections 1, 2 and 4). One process, one loop thread at the get-up layouts' rate, the motor authority of the robot.

Pure logic: every dependency is injected (DDS link, SONIC process, ZMQ gateway, plans, fall-guard / runner / starter factories, clocks),
so the transitions are tested with fakes (tests/behaviour). `tick()` is one control period; the control socket calls `handle(request)`
between ticks from the same thread. Timing and posture numbers come from the get-up layout (dt, safety.stale_s, safety.lying_tilt_deg)
and from getup_runner (GIVE_UP_TICKS, GIVE_UP_TICKS_FROZEN, QUIT_DAMP_S, decide_estop): nothing is copied.

Writers of rt/lowcmd (`self.writer`), one at a time:
  None      LYING / SETTLE / STOPPED / FAULT: nothing of ours writes (the last writer's final command was damping).
  'runner'  GETUP / HANDOVER / runner holds: the get-up runner (getup_scripted.ScriptedRunner, robot code) publishes through the link;
            it stops at the start gate and never publishes after SONIC's first command (its RELEASED invariant).
  'sonic'   SONIC / POLICY_HOLD after the hand-over, and DAMP through SONIC's own stop (no stop-gate patch): the deploy.
  'guard'   FALL_REFLEX (and its frozen hold): the fall guard's command, first published in the SAME tick in which SONIC's stop gate
            is touched, or in which the runner was released (a fall while the runner held a standing robot).
  'damp'    DAMP: kp 0 / kd 8 on every motor (getup_runner.Cmd.damping), then silence once the robot is still.
_publish() refuses (and counts) any command while SONIC may still write; the runner has its own invariant.
sonic_may_write(): the deploy is alive and EITHER its rt/lowcmd is arriving OR its start gate was touched and it was not given up
(no first command after the gate: gate_failed). After its stop gate: only when it ignores it, ROGUE_MSGS messages within ROGUE_WINDOW_S
later than the touch + STOP_GRACE_S (one late DDS delivery is not enough); then the supervisor goes silent, SIGKILLs the deploy, waits
for its rt/lowcmd to stop and continues as the single writer (still arriving after ROGUE_WAIT_S: FAULT, silent). Never two writers.

Decisions (non-negotiable rules of the task, docs section 1):
  * a get-up starts only on the operator's `getup` with confirm_clear (auto_getup, default False, toggled by the token-protected op);
  * the chain is refused when the deploy binary lacks a patch marker; before a plan starts the deploy must also have PRINTED
    '[stop-gate] armed' and '[handover] v4 on' (unless the config explicitly runs without them: `fall_guard: false` /
    `handover_hold: false`), read with the runner's own deploy-log reader;
  * the gated deploy is spawned when the get-up is accepted and the plan starts only after its '[start-gate] loaded' line (its model
    load starves the CPU; the robot lies meanwhile and nobody writes); a vendor-mode release runs in a thread meanwhile;
  * the fall guard is armed in every SONIC sub-mode, in POLICY_HOLD under SONIC, and while the runner holds a STANDING robot
    (HOLD_FOR_SONIC, GATE_OPEN, POLICY_HOLD, ESTOP_HOLD): there a fire releases the runner and the reflex is the same process' command;
  * operator stop / damp follow getup_runner.decide_estop: a running get-up gets them as its own keys ('x', 'd'); under SONIC a stop is
    POLICY_HOLD (runtime messages no longer forwarded, the supervisor streams planner IDLE: SONIC keeps balancing; `resume` forwards
    again) and only an explicit damp drops a standing robot; during the reflex a stop is only noted; a reflex that ends (or times out)
    with the robot upright freezes its last command (decide_estop) until the operator damps;
  * an exception while we write: the runner's exception path, damping in the reflex / damp phases, nothing while SONIC writes;
    GIVE_UP_TICKS failing ticks in a row (GIVE_UP_TICKS_FROZEN while an upright robot is frozen) -> FAULT, `fatal` (the CLI ends
    with the runner's last words). While SONIC writes this is never a dead end: FAULT with SONIC still the writer (`degraded`), the
    fall guard stepped every tick, the runtime not forwarded, IDLE to SONIC; stop / damp / release accepted, resume and get-up refused.
    Each tick part (observation, gateway, state step, process poll) and each fall-guard step has its own try: a raising guard step is
    counted and the next tick tries again; GIVE_UP_TICKS of them in a row = status fall_guard "DOWN" plus a fault. Only the state
    step (the command) enters the exception path above; the other parts never send anything: counted, GIVE_UP_TICKS in a row =
    "<part> DOWN" (a fault; under SONIC the degraded FAULT).
  * exit: a signal is an operator stop; the process exits only once nothing of ours writes and SONIC does not write (`safe_to_exit`),
    or after the operator's explicit `release` (SONIC left running UNSUPERVISED).
"""
from __future__ import annotations

import collections
import dataclasses
import threading
import time

import numpy as np

from .plans import classify_pose, plan_for
from .standup_core import G, SS

STATES = ("LYING", "GETUP", "HANDOVER", "SONIC", "FALL_REFLEX", "SETTLE", "DAMP", "POLICY_HOLD", "STOPPED", "FAULT")
IDLE_STATES = ("LYING", "SETTLE", "STOPPED", "FAULT")
SUB_MODES = ("walk", "grab")
GUARD_WORD = {"armed": "armed", "disarmed": "disarmed", "falling": "falling", "settling": "falling", "rolling": "landed",
              "landed": "landed", "done": "done"}
RUNNER_GETUP = ("PRECHECK", "RAMP", "REPOSITION", "POLICY")
RUNNER_HANDOVER = ("HOLD_FOR_SONIC", "GATE_OPEN")
RUNNER_HOLD = ("POLICY_HOLD", "ESTOP_HOLD")
RUNNER_STANDING_HOLDS = RUNNER_HANDOVER + RUNNER_HOLD    # the runner holds a standing robot: the fall guard is armed
ROGUE_MSGS, ROGUE_WINDOW_S = 3, 0.1   # that many SONIC rt/lowcmd within this window after the grace = SONIC ignores its stop gate
ROGUE_QUIET_S, ROGUE_WAIT_S = 0.06, 1.0   # after the SIGKILL: its rt/lowcmd silent this long = gone; not silent within ROGUE_WAIT_S -> FAULT
PUBLISH_SLOW_S = 0.05    # s: a link.publish slower than this is counted (Supervisor.publish_slow) and reported once
STOP_GRACE_S = 0.1       # s: SONIC rt/lowcmd ARRIVING (receive time) later than the stop-gate touch + this = the gate is ignored (the patch
                         # stops within 2 ms; the margin is for a delayed DDS callback on a loaded host)


@dataclasses.dataclass
class SupervisorConfig:
    auto_getup: bool = False
    fall_guard: bool = True               # False: explicit override, a deploy without the stop-gate patch (no reflex, no pre-emption)
    handover_hold: bool = True            # False: explicit override, a deploy without the v4 hand-over patch (v3 hand-over)
    vendor_mode_check: bool = True        # robot: release the vendor motion mode at a confirmed get-up (the sim has no such service)
    deploy_load_timeout_s: float = 300.0
    still_gyro: float = 0.3               # rad/s, |gyro| below this ...
    still_dq: float = 0.5                 # ... and every |dq| below this (rad/s) ...
    still_s: float = 2.0                  # ... for this long = still (end of DAMP, SETTLE)
    sonic_kill_after_fire_s: float = 0.6  # stop-gated deploy terminated this long after the guard fired
    reflex_max_s: float = 20.0
    starter_tail_s: float = 0.6           # SONIC: the start sender's stream continues this long after its 1 s start window
    idle_fill_s: float = 0.5              # SONIC: no runtime message forwarded for this long -> the supervisor streams planner IDLE
    idle_hz: float = 20.0
    sonic_stall_s: float = 0.2            # no rt/lowcmd from SONIC for this long: noted (the guard stays armed)
    auto_getup_still_s: float = 3.0
    foreign_quiet_s: float = 1.0          # no other rt/lowcmd writer for this long before a get-up / an idle damp


class Supervisor:
    def __init__(self, cfg: SupervisorConfig, link, sonic, gateway, plans: dict, make_guard, make_runner, make_starter,
                 chain_refusal: str | None = None, clock=time.monotonic, wall=time.time, log=print, recorder=None):
        self.cfg, self.link, self.sonic, self.gateway, self.plans = cfg, link, sonic, gateway, plans
        self.make_guard, self.make_runner, self.make_starter = make_guard, make_runner, make_starter
        self.chain_refusal = chain_refusal
        self.recorder = recorder              # FireRecorder or None: the guard's inputs and features around a fire, written to the run dir
        self.clock, self.wall, self.log = clock, wall, log
        lay = next(iter(plans.values())).layout()           # every registered layout has the same rate and safety posture numbers
        self.dt, self.stale_s, self.lying_tilt_deg = lay.dt, lay.safety.stale_s, lay.safety.lying_tilt_deg
        self.state, self.writer = "STOPPED", None
        self.idle_state = "LYING"             # where an aborted get-up returns to (LYING before the first get-up, SETTLE after)
        self.sub_mode_req = "walk"
        self.auto_getup = bool(cfg.auto_getup)
        self.pose, self.s, self.fresh = "unknown", None, False
        self.still_since: float | None = None
        self.lying = False
        self.events: collections.deque = collections.deque(maxlen=20)
        self.faults: collections.deque = collections.deque(maxlen=20)
        self.last_event = ""
        self.plan_name: str | None = None
        self.runner = self.starter = self.guard = None
        self.getup_phase: str | None = None   # 'loading' | 'plan'
        self.vendor: dict | None = None       # vendor-mode release thread result {done, ok, why}
        self.t_state = self.clock()
        self.n_getup = 0
        self.stop_pending = self.damp_pending = False
        self.t_fire = self.kill_at = self.damp_until = None
        self.after_damp = "SETTLE"
        self.last_cmd = None
        self.next_idle_t = 0.0
        self.exc_streak, self.fatal = 0, False
        self.publish_max_s, self.publish_slow = 0.0, 0
        self.unsafe_writes = 0                # bugs caught by _publish (must stay 0)
        self.noted: set = set()
        self._runner_ev = 0
        self._foreign = (self.link.foreign_lowcmd(), self.clock())
        self._rate_hist: collections.deque = collections.deque(maxlen=200)
        self.auto_retry_t = -1e9
        self.counters = {"getups": 0, "sonic": 0, "fires": 0, "published": 0}
        self.sonic_given_up = False           # the gated deploy never took over (gate_failed): terminated, never a writer
        self.exit_requested = self.released = False
        self.degraded: str | None = None      # a failure while SONIC held the robot: FAULT state, still protecting (see _on_exception)
        self.guard_errors = self.guard_streak = 0
        self.guard_down = False
        self.part_streak: dict = {}           # non-command parts (observation, gateway, process): failing ticks in a row / in total
        self.part_errors: dict = {}
        self.rogue: float | None = None       # time SONIC was found ignoring its stop gate (killed, waiting for its silence)
        self._post_stop: collections.deque = collections.deque()
        self._post_stop_key = None
        if chain_refusal:
            self.fault(f"chain refused: {chain_refusal}")

    # ================================================================== bookkeeping
    def event(self, msg: str) -> None:
        self.events.append([round(self.wall(), 3), msg])
        self.last_event = msg
        try:
            self.log(f"[behaviour {self.state}] {msg}")
        except (OSError, ValueError):
            pass

    def fault(self, msg: str) -> None:
        self.faults.append(msg)
        self.event("FAULT: " + msg)

    def set_state(self, st: str, why: str = "") -> None:
        if st != self.state:
            old, self.state = self.state, st
            self.t_state = self.clock()
            self.event(f"{old} -> {st}" + (f" ({why})" if why else ""))

    def note_once(self, key: str, msg: str) -> None:
        if key not in self.noted:
            self.noted.add(key)
            self.event(msg)

    def posture(self) -> str:
        return "lying" if self.lying else "upright"

    def sonic_may_write(self) -> bool:
        """See the module docstring: rt/lowcmd actually arriving from the deploy, or its start gate touched and not given up."""
        if not self.sonic.alive():
            return False
        _q, ts = self.link.sonic_cmd()
        if self.sonic.stop_touched_t is not None:
            return self.rogue is not None or self.sonic_ignores_stop()
        if ts is not None and self.clock() - ts < self.cfg.sonic_stall_s:
            return True
        return self.sonic.gate_touched() and not self.sonic_given_up

    def sonic_ignores_stop(self) -> bool:
        """At least ROGUE_MSGS SONIC rt/lowcmd arrived within ROGUE_WINDOW_S, all later than the stop-gate touch + STOP_GRACE_S (one late
        message from a delayed DDS callback is not enough)."""
        h = self._post_stop
        return len(h) >= 2 and h[-1][1] - h[0][1] >= ROGUE_MSGS

    def runner_writing(self) -> bool:
        return self.runner is not None and self.runner.publishing()

    def _publish(self, cmd) -> bool:
        if self.writer not in ("guard", "damp") or self.sonic_may_write() or self.runner_writing():
            self.unsafe_writes += 1
            self.note_once(f"unsafe{self.unsafe_writes}", f"BUG: a supervisor command while another writer may write (writer {self.writer}); not sent")
            return False
        t0 = self.clock()
        self.link.publish(cmd)
        d = self.clock() - t0
        self.publish_max_s = max(self.publish_max_s, d)
        if d > PUBLISH_SLOW_S:                       # a Write is a blocking C call: slow ones are counted and reported, never silent
            self.publish_slow += 1
            self.note_once("publish_slow", f"a DDS publish took {d * 1000:.0f} ms (limit {PUBLISH_SLOW_S * 1000:.0f} ms; "
                                           f"stall.log in the run folder has the stacks of a stalled tick)")
        self.last_cmd = cmd
        self.counters["published"] += 1
        return True

    def _damping(self):
        return G.Cmd.damping(self.s.q if self.s is not None else None)

    @staticmethod
    def _cmd(out: dict):
        return G.Cmd(np.asarray(out["q"], float), np.asarray(out["kp"], float), np.asarray(out["kd"], float))

    # ================================================================== observation
    def _observe(self, t: float) -> None:
        s = self.link.latest()
        self.s = s
        self.fresh = s is not None and t - s.t <= self.stale_s and G.imu_valid(s.quat)
        if self.fresh:
            self.pose = classify_pose(s.quat)
            self.lying = G.tilt_deg(s.quat) > self.lying_tilt_deg
            still = (float(np.linalg.norm(s.gyro)) < self.cfg.still_gyro and np.all(np.isfinite(s.dq))
                     and float(np.max(np.abs(s.dq))) < self.cfg.still_dq)
            self.still_since = (self.still_since if self.still_since is not None else t) if still else None
        elif s is None or t - s.t > 1.0:
            self.pose, self.still_since = "unknown", None
        n = self.link.foreign_lowcmd()
        if n != self._foreign[0]:
            self._foreign = (n, t)
        stop_t = self.sonic.stop_touched_t
        if stop_t is None or stop_t != self._post_stop_key:
            self._post_stop.clear()
            self._post_stop_key = stop_t
        elif t > stop_t + STOP_GRACE_S:                    # (tick time, SONIC message count) in the last ROGUE_WINDOW_S after the grace
            self._post_stop.append((t, n))
            while self._post_stop and t - self._post_stop[0][0] > ROGUE_WINDOW_S:
                self._post_stop.popleft()
        self._rate_hist.append((t, getattr(self.link, "count", 0)))

    def still_for(self, t: float) -> float:
        return 0.0 if self.still_since is None else t - self.still_since

    def lowstate_rate(self) -> float | None:
        h = [x for x in self._rate_hist if x[0] >= self._rate_hist[-1][0] - 1.0] if self._rate_hist else []
        if len(h) < 2 or h[-1][0] - h[0][0] < 0.5:
            return None
        return (h[-1][1] - h[0][1]) / (h[-1][0] - h[0][0])

    def foreign_quiet(self, t: float) -> bool:
        return t - self._foreign[1] >= self.cfg.foreign_quiet_s

    # ================================================================== the tick
    def tick(self) -> None:
        """Observation, gateway, state step and process poll, each in its own try: a failing part does not skip the others (the state
        step, with the fall guard, runs on the last observation marked stale). Only a failure of the state step (the part that makes
        the motor command) enters the writer's exception path (_on_exception, decide_estop); the other parts publish nothing when
        they fail: they are counted and reported (_part_failed)."""
        t = self.clock()
        bad = {}
        for name, part in (("observation", self._observe), ("gateway", self._pump_gateway),
                           ("step", lambda tt: getattr(self, "_step_" + self.state)(tt)), ("process", lambda _tt: self.sonic.poll())):
            try:
                part(t)
            except Exception as e:  # noqa: BLE001
                if name == "observation":
                    self.fresh = False
                bad[name] = e
        if "step" in bad:
            self._on_exception(t, bad["step"])
        else:
            self.exc_streak = 0
        for name in ("observation", "gateway", "process"):
            self._part_failed(name, bad.get(name))

    def _part_failed(self, name: str, e: Exception | None) -> None:
        """A non-command part's health: never a command. GIVE_UP_TICKS failures in a row = that part DOWN (a fault); while SONIC
        holds the robot that is the degraded FAULT (runtime not forwarded, IDLE, guard stepped); while we write, our command path goes
        on with what it has (a stale observation: the runner's own stale check, the reflex freezes)."""
        n = self.part_streak.get(name, 0)
        if e is None:
            if n >= G.GIVE_UP_TICKS:
                self.event(f"{name} back after {n} failing ticks")
            self.part_streak[name] = 0
            return
        self.part_streak[name] = n = n + 1
        self.part_errors[name] = self.part_errors.get(name, 0) + 1
        if n == 1:
            self.event(f"{name} failed (writer {self.writer}, nothing sent for it): {e!r}")
        if n == G.GIVE_UP_TICKS:
            self.fault(f"{name} DOWN: {n} failing ticks in a row ({e!r})")
            self._degrade_under_sonic(f"{name} DOWN under SONIC ({e!r})")

    def _degrade_under_sonic(self, why: str) -> bool:
        if self.writer != "sonic" or self.degraded is not None or not self.sonic_may_write():
            return False
        self.degraded = why
        self.fault(why + ": runtime no longer forwarded, SONIC on IDLE, fall guard still stepped; stop / damp / release accepted, "
                         "resume refused")
        self.state = "FAULT"
        return True

    def _pump_gateway(self, t: float) -> None:
        for n in self.gateway.poll(self._forwarding(t), t):
            self.note_once("rtstop", n)

    def _forwarding(self, t: float) -> bool:
        return self.state == "SONIC" and not self._starter_window(t)

    def _starter_window(self, t: float) -> bool:
        st = self.starter
        return st is not None and st.gate_t is not None and t - st.gate_t <= st.START_S + self.cfg.starter_tail_s

    def give_up_ticks(self) -> int:
        frozen = (self.state == "POLICY_HOLD" and self.writer == "guard") or (self.runner is not None and self.runner.phase == "ESTOP_HOLD")
        return G.GIVE_UP_TICKS_FROZEN if frozen else G.GIVE_UP_TICKS

    def _on_exception(self, t: float, e: Exception) -> None:
        self.exc_streak += 1
        if self.exc_streak == 1 or self.exc_streak % 50 == 0:
            self.event(f"EXCEPTION ({self.exc_streak} in a row, writer {self.writer}): {e!r}")
        try:
            if self.writer == "runner" and self.runner is not None:
                try:
                    self.runner.on_loop_exception(t, e)      # damping a lying robot, freeze an upright one, silent if SONIC writes
                except Exception:  # noqa: BLE001 - its own path failed (e.g. rt/lowstate unreadable): its DAMP decision still holds
                    if self.runner.phase == "DAMP" and not self.sonic_may_write():
                        self.link.publish(self._damping())    # same process, same DDS writer: the runner's damping on its behalf
            elif self.writer in ("guard", "damp") and not self.sonic_may_write():
                hold = self.state == "POLICY_HOLD" and self.last_cmd is not None      # a frozen upright robot stays frozen
                self.link.publish(self.last_cmd if hold else self._damping())
        except Exception:  # noqa: BLE001 - the next tick tries again
            pass
        if self.exc_streak >= self.give_up_ticks() and not self.fatal and self.degraded is None:
            # never a dead end while SONIC holds the robot: keep protecting (guard stepped, IDLE stream, no forwarding)
            if self._degrade_under_sonic(f"{self.exc_streak} failing state steps in a row under SONIC ({e!r})"):
                return
            self.fatal = True
            self.fault(f"{self.exc_streak} failing ticks in a row: supervisor gives up")
            self.state = "FAULT"

    # ================================================================== idle states
    def _idle(self, t: float) -> None:
        if self.sonic.alive() and not self.sonic_may_write():
            self.sonic.terminate()                    # a gated deploy left over (never wrote, given up, or stop-gated)
        if self.state == "FAULT":
            return
        if self.fresh and not self.lying and self.state != "STOPPED":
            self.set_state("STOPPED", f"robot not lying (pose {self.pose}): nothing of ours writes")
        elif self.fresh and self.lying and self.state == "STOPPED" and self.still_for(t) >= self.cfg.still_s:
            self.set_state(self.idle_state, f"lying still, pose {self.pose}")
        if (self.auto_getup and self.state in ("LYING", "SETTLE") and plan_for(self.pose) and self.still_for(t) >= self.cfg.auto_getup_still_s
                and t - self.auto_retry_t > 10.0):
            self.auto_retry_t = t
            ok, why = self.start_getup(t, auto=True)
            if not ok:
                self.event(f"auto get-up refused: {why}")

    _step_LYING = _step_SETTLE = _step_STOPPED = _idle

    def _step_FAULT(self, t: float) -> None:
        if self.writer == "sonic":                  # degraded under SONIC: protect, never a dead end
            return self._step_SONIC(t)
        self._idle(t)

    # ================================================================== get-up
    def getup_refusal(self, t: float) -> str | None:
        if self.state not in ("LYING", "SETTLE"):
            return f"state {self.state}: a get-up starts only from LYING or SETTLE"
        if self.chain_refusal:
            return f"chain refused: {self.chain_refusal}"
        if not self.fresh:
            return "no fresh rt/lowstate"
        plan = plan_for(self.pose)
        if plan is None:
            return f"pose {self.pose}: no get-up plan (supine -> back, prone -> front); roll the robot onto its back, then confirm again"
        if plan not in self.plans:
            return f"plan {plan} is not loaded"
        if not self.foreign_quiet(t):
            return "another program wrote rt/lowcmd within the last second"
        if self.sonic.alive():
            return f"a deploy of this supervisor still runs (pid {self.sonic.pid}); wait for it to end"
        if self.exit_requested:
            return "the supervisor is shutting down"
        if self.degraded is not None:
            return f"supervisor degraded ({self.degraded}): restart it"
        return None

    def _vendor_job(self, box: dict) -> None:
        """Vendor motion mode check + release (blocks for seconds on the robot): in a thread, never in the control loop."""
        try:
            vm = self.link.vendor_mode()
            box["ok"] = (not vm) or bool(self.link.release_vendor_mode())
            box["why"] = "" if box["ok"] else f"the vendor motion mode '{vm}' did not release"
        except Exception as e:  # noqa: BLE001
            box["ok"], box["why"] = False, f"vendor mode: {type(e).__name__}: {e}"
        box["done"] = True

    def start_getup(self, t: float, auto: bool = False) -> tuple[bool, str]:
        why = self.getup_refusal(t)
        if why:
            return False, why
        plan = self.plans[plan_for(self.pose)]
        try:
            gate, slog = self.sonic.prepare()
            self.n_getup += 1
            starter = self.make_starter(self.gateway.starter_transport())
            runner = self.make_runner(plan, self.link, gate, slog, starter, self.n_getup)
            bad = runner.precheck(self.s, self.lowstate_rate(), foreign_since=self.link.foreign_lowcmd())
            if bad:
                return False, "precheck: " + "; ".join(bad)
            self.sonic.spawn()
        except Exception as e:  # noqa: BLE001 - a refusal, nothing was sent
            return False, f"{type(e).__name__}: {e}"
        runner.deploy_pids = [self.sonic.pid]
        self.vendor = {"done": False, "ok": False, "why": ""}
        if self.cfg.vendor_mode_check:
            threading.Thread(target=self._vendor_job, args=(self.vendor,), name="vendor-mode", daemon=True).start()
        else:
            self.vendor.update(done=True, ok=True)
        self.runner, self.starter, self.plan_name, self.getup_phase = runner, starter, plan.name, "loading"
        self._runner_ev = 0
        self.guard = None
        self.sonic_given_up = False
        self.sub_mode_req = "walk"                     # the runtime re-reports grab (SubModeReporter re-sends its value)
        self.stop_pending = self.damp_pending = False
        self.link.clear_keys()
        self.counters["getups"] += 1
        self.set_state("GETUP", f"{'auto' if auto else 'operator confirmed'}: plan {plan.name} from pose {self.pose}; deploy {self.sonic.pid} "
                                "loading behind its start gate (nothing is sent until it has loaded)")
        return True, plan.name

    def _abort_getup(self, why: str) -> None:
        """Before the plan started (nothing was sent): back to idle, the deploy terminated."""
        self.fault(f"get-up aborted before the plan started: {why}")
        self.sonic.terminate()
        self.runner = self.starter = None
        self.getup_phase = None
        self.set_state(self.idle_state)

    def deploy_not_ready(self) -> str | None:
        """None when the deploy may take the robot later: loaded, and the patches it must run announced themselves in its log."""
        r = self.runner
        if not r.sonic_loaded:
            return "loading"
        if self.cfg.fall_guard and not r.sonic_stop_armed:
            return "the deploy did not print '[stop-gate] armed' (SONIC_STOP_GATE_FILE not honoured: no pre-emption, no reflex)"
        if self.cfg.handover_hold and not r.sonic_handover_on:
            return "the deploy did not print '[handover] v4 on' (SONIC_HANDOVER_HOLD not honoured)"
        return None

    def _step_GETUP(self, t: float) -> None:
        if self.starter is not None:
            self.starter.pump()
        if self.getup_phase == "loading":
            r = self.runner
            r.poll_deploy_log(t)
            failed = r.deploy_failed()
            if failed or not self.sonic.alive():
                return self._abort_getup(f"the deploy ended while loading: {failed or 'process exited'}")
            if t - self.t_state > self.cfg.deploy_load_timeout_s:
                return self._abort_getup(f"the deploy did not load within {self.cfg.deploy_load_timeout_s:.0f} s")
            if self.vendor["done"] and not self.vendor["ok"]:
                return self._abort_getup(self.vendor["why"])
            notready = self.deploy_not_ready()
            if notready == "loading" or not (self.gateway.connected() and self.vendor["done"]):
                return
            if notready:
                return self._abort_getup(notready)
            ok, msg = self.sonic.env_check()
            if not ok:
                return self._abort_getup("deploy environment: " + msg)
            if not self.fresh:
                return self._abort_getup("no fresh rt/lowstate")
            bad = r.precheck(self.s, self.lowstate_rate(), foreign_since=self._foreign[0] if self.foreign_quiet(t) else -1)
            if bad:
                return self._abort_getup("precheck: " + "; ".join(bad))
            self.getup_phase = "plan"
            self.writer = "runner"
            r.start(t)
            self.event(f"deploy loaded ({msg}); plan {self.plan_name} starts")
            return
        self._tick_runner(t)

    _step_HANDOVER = _step_GETUP

    def _tick_runner(self, t: float) -> None:
        r = self.runner
        if r.tick_guarded(t):
            self.fatal = True
            self.fault(f"the get-up runner failed {r.exc_count} ticks in a row")
        for _tt, m in r.events[self._runner_ev:]:
            self.event("runner: " + m)
        self._runner_ev = len(r.events)
        ph = r.phase
        if ph in RUNNER_GETUP:
            self.set_state("GETUP")
        elif ph in RUNNER_HANDOVER:
            if r.gate_failed:
                self._give_up_sonic(t)
            self.set_state("HANDOVER", "plan done; the balancer holds the robot until SONIC's first command" if ph == "HOLD_FOR_SONIC" else "")
        elif ph in RUNNER_HOLD:
            if r.gate_failed:
                self._give_up_sonic(t)
            self.set_state("POLICY_HOLD", f"runner {ph}: the get-up balancer holds the robot")
        elif ph == "RELEASED":
            if r.exit_code == 0 and self.sonic.gate_touched() and not self.sonic_given_up:
                return self._enter_sonic(t)
            self.writer = None
            self.fault("another program wrote rt/lowcmd during the get-up (not the gated deploy): the runner stopped publishing")
            self._drop_runner()
            return self.set_state("FAULT")
        elif ph == "DAMP":
            self.set_state("DAMP", f"runner fault {r.fault}: damping")
            if self.fresh and self.still_for(t) >= self.cfg.still_s:      # lying, or sitting / propped: damped and still either way
                self._drop_runner()
                return self._damp_out(t, f"get-up ended ({r.fault}); robot still, pose {self.pose}")
        elif ph == "FINISHED":
            self._drop_runner()
            self.writer = None
            return self.set_state(self.idle_state, "runner finished")
        if ph in RUNNER_STANDING_HOLDS:
            self._guard_runner_hold(t)

    def _give_up_sonic(self, t: float) -> None:
        """The deploy did not take over after the start gate (the runner holds the robot again): stop-gate and terminate it, so it can
        never start writing under the runner later."""
        if self.sonic_given_up:
            return
        self.sonic_given_up = True
        self.sonic.touch_stop_gate()
        self.sonic.terminate()
        self.note_once(f"gate_failed{self.n_getup}", "SONIC did not take over after the start gate: deploy stop-gated and terminated; the "
                                                     "get-up balancer holds the robot (operator: stop = hold, damp = drop)")

    def _guard_runner_hold(self, t: float) -> None:
        """Fall guard over a standing robot held by the runner; on a fire the runner is released and the reflex takes its place."""
        r = self.runner
        if not (self.cfg.fall_guard and r.upright and self.fresh):
            return
        if self.guard is None:
            self.guard = self.make_guard()
            self.guard.reset()
            self.guard.arm()
        s = self.s
        q_cmd = r.last_cmd.q if r.last_cmd is not None else s.q
        out = self._guard_step(t, s.q, s.dq, s.quat, s.gyro, None, q_cmd)
        if out is not None and self.guard.state not in ("armed", "disarmed"):
            r.set_phase(t, "RELEASED", "(the fall guard took the motors: reflex)")
            self._fire(t, out)

    def _drop_runner(self) -> None:
        r, self.runner = self.runner, None
        if r is not None and getattr(r, "log_path", None):
            threading.Thread(target=r.save_log, daemon=True).start()     # a compressed save takes tens of ms: off the loop

    # ================================================================== SONIC
    def _enter_sonic(self, t: float) -> None:
        self.writer = "sonic"
        self.counters["sonic"] += 1
        self.idle_state = "SETTLE"
        self.guard = self.make_guard() if self.cfg.fall_guard else None
        if self.guard is not None:
            self.guard.reset()
            self.guard.arm()
        self.set_state("SONIC", f"SONIC wrote its first rt/lowcmd: hand-over done; sub-mode {self.sub_mode_req}; fall guard "
                                f"{'armed' if self.guard is not None else 'OFF (config override)'}")
        if self.damp_pending:
            self._sonic_damp(t, "operator damp during the hand-over")
        elif self.stop_pending:
            self.set_state("POLICY_HOLD", "operator stop during the hand-over: SONIC holds, runtime messages are not forwarded")

    def _step_SONIC(self, t: float) -> None:
        if self.runner is not None:                   # read-only post-release watch (alarms), until it finishes
            self._tick_runner_watch(t)
        if self._starter_window(t):
            self.starter.pump()
        elif self.state != "SONIC" or self.gateway.last_forward_t is None or t - self.gateway.last_forward_t > self.cfg.idle_fill_s:
            if t >= self.next_idle_t:
                self.next_idle_t = t + 1.0 / self.cfg.idle_hz
                self.gateway.send_idle()
        if not self.sonic.alive():
            self.note_once(f"sonic_exit{self.counters['sonic']}", "the SONIC deploy exited while it owned the motors (fall guard stays armed)")
        _q, ts = self.link.sonic_cmd()
        if ts is not None and t - ts > self.cfg.sonic_stall_s:
            self.note_once(f"sonic_stall{self.counters['sonic']}", f"no rt/lowcmd from SONIC for {t - ts:.2f} s")
        if self.guard is None:
            return
        if not self.fresh:
            self.note_once(f"blind{self.counters['sonic']}", "no fresh rt/lowstate: the fall guard is blind")
            return
        s = self.s
        qc, _ = self.link.sonic_cmd()
        out = self._guard_step(t, s.q, s.dq, s.quat, s.gyro, None, qc if qc is not None else s.q)
        if out is not None and self.guard.state not in ("armed", "disarmed"):
            self._fire(t, out)

    def _guard_step(self, t: float, *a):
        """FallGuard.step in its own try: a raising step is counted and reported, the next tick tries again; GIVE_UP_TICKS failing
        steps in a row = 'fall guard DOWN' (status fall_guard 'DOWN', a fault) until a step succeeds again."""
        try:
            out = self.guard.step(t, *a)
        except Exception as e:  # noqa: BLE001
            self.guard_errors += 1
            self.guard_streak += 1
            if self.guard_streak == 1:
                self.event(f"fall guard step failed: {e!r}")
            if self.guard_streak >= G.GIVE_UP_TICKS and not self.guard_down:
                self.guard_down = True
                self.fault(f"fall guard DOWN: {self.guard_streak} failing steps in a row ({e!r}); NO fall reflex. Damp a supported robot")
            return None
        if self.guard_down:
            self.event(f"fall guard back after {self.guard_streak} failing steps")
        self.guard_streak, self.guard_down = 0, False
        if self.recorder is not None:
            self._record_guard_step(t, a, out)
        return out

    def _record_guard_step(self, t: float, args: tuple, out) -> None:
        """Hand one guard step to the flight recorder; a failing recorder is reported once and never touches the control tick."""
        q, _dq, quat, gyro, _tau, q_cmd = args
        try:
            self.recorder.push(t, q, quat, gyro, q_cmd, self.guard, out)
        except Exception as e:  # noqa: BLE001
            self.note_once("fire_record", f"fire recorder failed: {e!r}")

    def _tick_runner_watch(self, t: float) -> None:
        r = self.runner
        try:
            r.tick(t)
        except Exception as e:  # noqa: BLE001 - read only: never a command (RELEASED blocks send)
            self.note_once("watch_exc", f"runner post-release watch failed: {e!r}")
        for _t, m in r.events[self._runner_ev:]:
            self.event("runner: " + m)
        self._runner_ev = len(r.events)
        if r.phase == "FINISHED":
            self._drop_runner()

    def _fire(self, t: float, out: dict) -> None:
        """The fall guard fired: SONIC's stop gate (if a deploy is alive), then the reflex command, in this tick (SONIC's writer stops
        within one 2 ms tick; our first command follows immediately). From a runner hold the runner was released just before."""
        if self.sonic.alive():
            self.sonic.touch_stop_gate()
        if self.runner is not None:
            self._drop_runner()
        self.writer = "guard"
        self.t_fire, self.kill_at = t, t + self.cfg.sonic_kill_after_fire_s
        self.counters["fires"] += 1
        if self.recorder is not None:
            self.recorder.fired(t, self.guard.reason)
        self.exc_streak = 0                          # the reflex gets its own give-up window
        self._publish(self._cmd(out))
        if out.get("hand_q") is not None:
            self.note_once("hand_q", "the reflex has a Dex3 hand command: not sent (hand_curl is off in the robot spec)")
        d = self.guard.direction
        self.set_state("FALL_REFLEX", f"fall guard fired ({self.guard.reason}, direction {d if d is None else round(d)} deg, sub-mode "
                                      f"{self.sub_mode_req}): stop gate touched, reflex command sent")

    def _step_POLICY_HOLD(self, t: float) -> None:
        """Held by the get-up balancer (runner), by SONIC after an operator stop (guard armed, IDLE), or by the frozen reflex command."""
        if self.writer == "runner":
            return self._tick_runner(t)
        if self.writer == "guard":
            return self._step_reflex_hold(t)
        return self._step_SONIC(t)

    # ================================================================== fall reflex, damping
    def _yield_to_rogue(self, t: float) -> bool:
        """True = publish nothing this tick. A deploy that keeps writing after its stop gate (sonic_ignores_stop) is never fought: the
        supervisor stops publishing, SIGKILLs it and waits until its rt/lowcmd has been silent for ROGUE_QUIET_S, then continues the
        reflex / damping as the single writer; still arriving after ROGUE_WAIT_S -> FAULT, nothing of ours writes."""
        if self.rogue is None:
            if self.sonic.stop_touched_t is None or not self.sonic_ignores_stop():
                return False
            self.rogue = t
            self.sonic.kill()
            self.fault(f"SONIC kept publishing rt/lowcmd after its stop gate ({ROGUE_MSGS}+ messages within {ROGUE_WINDOW_S} s after the "
                       f"{STOP_GRACE_S} s grace): supervisor silent, deploy SIGKILLed, waiting for its rt/lowcmd to stop")
            return True
        _q, ts = self.link.sonic_cmd()
        if not self.sonic.alive() and (ts is None or t - ts >= ROGUE_QUIET_S):
            self.event(f"SONIC's rt/lowcmd silent {t - self.rogue:.2f} s after the kill: the supervisor continues ({self.state}) as the "
                       "single writer")
            self.rogue = None
            self._post_stop.clear()
            return False
        if t - self.rogue > ROGUE_WAIT_S:
            self.rogue = None
            self.writer = None
            self.fault(f"SONIC's rt/lowcmd still arriving {ROGUE_WAIT_S} s after the kill: nothing of ours writes (operator)")
            self.set_state("FAULT")
        return True

    def _kill_stop_gated(self, t: float) -> None:
        if self.kill_at is not None and t >= self.kill_at:
            self.kill_at = None
            self.sonic.terminate()

    def _blind_too_long(self, t: float) -> bool:
        """No fresh lowstate for the runner's SafetyCfg.stale_hold_max_s (2 s): the robot's state is unknown, so the runner's ESTOP_HOLD
        rule applies to a frozen reflex too: damping (getup_runner.py, 'no lowstate for ... s')."""
        return not self.fresh and (self.s is None or t - self.s.t > G.SafetyCfg().stale_hold_max_s)

    def _step_FALL_REFLEX(self, t: float) -> None:
        if self._yield_to_rogue(t):
            return
        self._kill_stop_gated(t)
        if self._blind_too_long(t):
            return self._damp_out(t, f"no lowstate for {G.SafetyCfg().stale_hold_max_s} s during the reflex (runner rule): damping")
        out = None
        if self.fresh:
            s = self.s
            out = self._guard_step(t, s.q, s.dq, s.quat, s.gyro, None, None)
        if out is not None:
            self._publish(self._cmd(out))
        elif self.last_cmd is not None:
            if self.fresh:
                self.note_once(f"recovered{self.counters['fires']}", "the guard handed back (not a fall) but SONIC is stop-gated: "
                                                                     "freezing the last reflex command")
            self._publish(self.last_cmd)
        done = self.guard.state == "done" or (out is None and self.lying and self.still_for(t) >= self.cfg.still_s)
        if done or t - self.t_fire > self.cfg.reflex_max_s:
            how = f"reflex {'done' if done else 'timed out'} {round(t - self.t_fire, 2)} s after the fire, guard pose {self.guard.pose}"
            if G.decide_estop("reflex_end", self.posture()) == "damp":
                self._damp_out(t, how)
            else:                                 # never damp an upright robot by itself: freeze, the operator damps
                self.set_state("POLICY_HOLD", how + ": robot UPRIGHT, last command frozen (decide_estop); 'damp' drops it")

    def _step_reflex_hold(self, t: float) -> None:
        if self._yield_to_rogue(t):
            return
        self._kill_stop_gated(t)
        if self._blind_too_long(t):
            return self._damp_out(t, f"no lowstate for {G.SafetyCfg().stale_hold_max_s} s while frozen (runner rule): damping")
        self._publish(self.last_cmd)
        if self.fresh and self.lying and self.still_for(t) >= self.cfg.still_s:
            self._damp_out(t, "frozen robot is down and still")

    def _damp_out(self, t: float, why: str, then: str = "SETTLE") -> None:
        self.writer = "damp"
        self.damp_until, self.after_damp = t + G.QUIT_DAMP_S, then
        if self.state == "DAMP":
            self.event(why)
        self.set_state("DAMP", why)
        self._publish(self._damping())

    def _step_DAMP(self, t: float) -> None:
        if self.writer == "runner":
            return self._tick_runner(t)
        if self.writer == "sonic":                    # SONIC's own stop (no stop-gate patch): it damps; we never write
            if t >= self.damp_until and self.fresh and self.still_for(t) >= self.cfg.still_s:
                self.sonic.terminate()
                self.writer = None
                self.set_state("SETTLE", f"SONIC damped the robot and it is still; deploy terminated; pose {self.pose}")
            return
        if self._yield_to_rogue(t):
            return
        self._kill_stop_gated(t)
        self._publish(self._damping())
        if t >= self.damp_until and ((self.fresh and self.still_for(t) >= self.cfg.still_s) or self.after_damp == "FAULT"):
            self.writer = None
            self.idle_state = "SETTLE" if self.after_damp == "SETTLE" else self.idle_state
            self.set_state(self.after_damp, f"damped and still; pose {self.pose}"
                           + (f"; next plan {plan_for(self.pose)}" if plan_for(self.pose) else "; no plan for this pose: operator"))

    def _sonic_damp(self, t: float, why: str) -> None:
        """Operator damp while SONIC owns the motors: stop gate + damping in this tick (without the stop-gate patch: SONIC's own stop)."""
        if self.sonic.touch_stop_gate():
            if self.runner is not None:
                self._drop_runner()
            self.kill_at = t + self.cfg.sonic_kill_after_fire_s
            self._damp_out(t, why + ": SONIC stop-gated, damping (an upright robot drops)")
        else:
            self.gateway.send(SS.command_message(False, True, False))
            self.writer = "sonic"
            self.damp_until, self.after_damp = t + G.QUIT_DAMP_S, "SETTLE"
            self.set_state("DAMP", why + ": no stop gate; SONIC's own stop (its damping) requested, SONIC stays the writer")

    # ================================================================== operator
    def handle(self, req: dict) -> dict:
        t = self.clock()
        op = req.get("op") if isinstance(req, dict) else None
        try:
            if op == "status":
                return self.status()
            if op == "getup":
                if req.get("confirm_clear") is not True:
                    return {"ok": False, "error": "confirm_clear must be true: the operator confirms the area (2 m) is clear"}
                ok, msg = self.start_getup(t)
                if not ok:
                    self.event(f"get-up refused: {msg}")
                return {"ok": True, "plan": msg} if ok else {"ok": False, "error": msg}
            if op == "stop":
                return self.operator_stop(t)
            if op == "damp":
                return self.operator_damp(t)
            if op == "resume":
                return self.operator_resume(t)
            if op == "release":
                return self.operator_release(t, req)
            if op == "sub_mode":
                v = req.get("value")
                if v not in SUB_MODES:
                    return {"ok": False, "error": f"sub_mode value must be one of {SUB_MODES}"}
                if v != self.sub_mode_req:
                    self.sub_mode_req = v
                    self.event(f"sub-mode {v} (fall guard armed in every sub-mode)")
                return {"ok": True, "sub_mode": v}
            if op == "auto_getup":
                v = req.get("value")
                if not isinstance(v, bool):
                    return {"ok": False, "error": "auto_getup value must be true or false"}
                if v != self.auto_getup:
                    self.auto_getup = v
                    self.event(f"auto get-up {'ON' if v else 'OFF'}")
                return {"ok": True, "auto_getup": v}
        except Exception as e:  # noqa: BLE001 - a bad request never takes the loop down
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return {"ok": False, "error": f"unknown op {op!r}"}

    def operator_stop(self, t: float) -> dict:
        st = self.state
        if st == "FAULT" and self.writer == "sonic":
            self.event("operator stop in FAULT under SONIC: runtime already not forwarded, SONIC on IDLE; 'damp' drops the robot")
            return {"ok": True, "state": st}
        if st in IDLE_STATES:
            self.event("operator stop: nothing of ours commands the robot")
            return {"ok": True, "state": st}
        if st == "GETUP" and self.getup_phase == "loading":
            self._abort_getup("operator stop")
            return {"ok": True, "state": self.state}
        if self.writer == "runner":
            self.stop_pending = True
            self.link.push_key("x")               # the runner's e-stop table: lying -> damping, upright -> policy hold
            self.event("operator stop -> get-up runner (decide_estop)")
            return {"ok": True, "state": st}
        if self.writer == "sonic" and st == "SONIC":
            if G.decide_estop("key", self.posture()) == "damp":
                self._sonic_damp(t, "operator stop, robot not upright")
            else:
                self.set_state("POLICY_HOLD", "operator stop: runtime commands no longer forwarded, SONIC holds on the supervisor's "
                                              "IDLE planner stream; 'resume' forwards again, 'damp' drops the robot")
            return {"ok": True, "state": self.state}
        self.event(f"operator stop noted in {st} (writer {self.writer}): the {'reflex protects the landing' if st == 'FALL_REFLEX' else 'hold / damping continues'}; "
                   "'damp' damps")
        return {"ok": True, "state": st}

    def operator_resume(self, t: float) -> dict:
        if self.degraded is not None:
            return {"ok": False, "error": f"resume refused: {self.degraded}"}
        if self.state == "POLICY_HOLD" and self.writer == "sonic" and self.sonic_may_write():
            self.stop_pending = False
            self.set_state("SONIC", "operator resume: runtime commands forwarded to SONIC again")
            return {"ok": True, "state": self.state}
        return {"ok": False, "error": f"resume only from POLICY_HOLD under SONIC (now {self.state}, writer {self.writer})"}

    def operator_release(self, t: float, req: dict) -> dict:
        if req.get("confirm_unsupervised") is not True:
            return {"ok": False, "error": "release needs confirm_unsupervised: true (SONIC keeps running WITHOUT fall guard or supervisor)"}
        if not (self.writer == "sonic" and self.state in ("SONIC", "POLICY_HOLD", "FAULT") and self.sonic_may_write()):
            return {"ok": False, "error": f"release only while SONIC owns the motors (now {self.state}, writer {self.writer})"}
        self.released = True
        self.fault(f"RELEASED by the operator: SONIC (pid {self.sonic.pid}) runs UNSUPERVISED, no fall guard; the supervisor exits")
        return {"ok": True, "state": self.state, "released": True}

    def operator_damp(self, t: float) -> dict:
        st = self.state
        if st == "GETUP" and self.getup_phase == "loading":
            self._abort_getup("operator damp")
        if self.writer is None and self.state in IDLE_STATES:
            if not self.foreign_quiet(t):
                return {"ok": False, "error": "another program writes rt/lowcmd: not damping into its stream"}
            self._damp_out(t, "operator damp", then=self.state if self.state != "STOPPED" else self.idle_state)
            return {"ok": True, "state": self.state}
        if self.writer == "runner":
            self.damp_pending = True
            self.link.push_key("d")
            self.event("operator damp -> get-up runner")
            return {"ok": True, "state": st}
        if self.writer == "sonic" and st != "DAMP":
            self._sonic_damp(t, "operator damp")
            return {"ok": True, "state": self.state}
        if self.writer == "guard":
            self._damp_out(t, "operator damp during the fall reflex / its hold")
            return {"ok": True, "state": self.state}
        self.event("operator damp: already damping")
        return {"ok": True, "state": st}

    def request_exit(self) -> None:
        """A signal: an operator stop; the process exits once safe_to_exit()."""
        if not self.exit_requested:
            self.exit_requested = True
            self.event("exit requested (signal): operator stop; exit once nothing of ours writes and SONIC does not write "
                       "(damp a standing robot, or 'release' it to SONIC)")
        self.operator_stop(self.clock())

    # ================================================================== status (docs section 4)
    def status(self) -> dict:
        st = self.state
        under_sonic = st == "SONIC" or (st == "POLICY_HOLD" and self.writer == "sonic")
        if st in ("GETUP", "HANDOVER") or (st in ("POLICY_HOLD", "DAMP") and self.writer == "runner"):
            plan = self.plan_name
        elif st in ("LYING", "SETTLE"):
            plan = plan_for(self.pose)
        else:
            plan = None
        prog = None
        if st == "GETUP":
            lp = getattr(self.runner, "last_play", None) if self.runner is not None else None
            T = self.plans[self.plan_name].traj["T"] if self.plan_name in self.plans else None
            prog = round(min(1.0, (lp["row"] + 1) / T), 3) if (lp and T) else 0.0
        elif st == "HANDOVER":
            prog = 1.0
        g = self.guard
        return {"state": st, "sub_mode": self.sub_mode_req if under_sonic else None, "pose": self.pose, "plan": plan, "plan_progress": prog,
                "fall_guard": "DOWN" if self.guard_down else GUARD_WORD.get(g.state, "disarmed") if g is not None else "disarmed",
                "sonic": {"running": self.sonic.alive(), "pid": self.sonic.pid, "gate": self.sonic.gate_state()},
                "auto_getup": self.auto_getup, "last_event": self.last_event, "events": [list(e) for e in self.events],
                "faults": list(self.faults), "t": round(self.wall(), 3)}

    # ================================================================== exit
    def safe_to_exit(self) -> bool:
        """Nothing of ours writes and SONIC does not write; or the operator released the robot to SONIC."""
        return self.released or (self.writer is None and not self.sonic_may_write())


def guard_factory(spec: dict, back_traj: dict):
    """FallGuard with the spec's cfg and poses and the COM model of the back plan's standing end pose (as the Isaac pipeline)."""
    from .standup_core import FG

    def make():
        return FG.FallGuard(cfg=spec.get("cfg"), poses=spec.get("poses"), com_b=np.asarray(back_traj["com_b"][-1], float),
                            e_nom=np.asarray(back_traj["e_ref"][-1], float))
    return make


def runner_factory(run_dir, verbose: bool = True, layout_overrides: dict | None = None):
    """ScriptedRunner of a plan on the supervisor's link, with the gate, the deploy log and the start sender of this get-up (the log
    does not exist yet when the runner is built: the runner reads it from its first line).
    layout_overrides {section: {field: value}} (config `getup_layout_overrides`, honoured only with sim_loopback): ISAAC ON A LOADED
    SHARED PC ONLY (e.g. safety.overrun_factor); the robot runs the layouts exactly as pinned."""
    import os

    def make(plan, link, gate, slog, starter, n):
        lay = plan.layout()
        for sec, kv in (layout_overrides or {}).items():
            obj = getattr(lay, sec)
            for k, v in kv.items():
                if not hasattr(obj, k):
                    raise ValueError(f"getup_layout_overrides: {sec}.{k} is not a layout field")
                setattr(obj, k, type(getattr(obj, k))(v))
        return plan.runner_class()(lay, None, link, live=True, handover=True, log_path=os.path.join(str(run_dir), f"getup_{n}_{plan.name}.npz"),
                                   verbose=verbose, gate_file=gate, sonic_log=slog, starter=starter, reposition="off")
    return make


def starter_factory(clock=time.monotonic):
    def make(transport):
        return SS.SonicStarter(transport, clock=clock)
    return make
