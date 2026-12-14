"""Fakes for the behaviour supervisor tests: link, SONIC process, runner, fall guard, ZMQ pub/sub, clock. No robot, no DDS, no Isaac."""
from __future__ import annotations

import math

import numpy as np

from humanoid_arc_bme.behaviour.dds_io import KeysMixin
from humanoid_arc_bme.behaviour.gateway import SonicGateway
from humanoid_arc_bme.behaviour.standup_core import G, SS
from humanoid_arc_bme.behaviour.supervisor import Supervisor, SupervisorConfig


def quat_pitch(deg):
    a = math.radians(deg) / 2
    return np.array([math.cos(a), 0.0, math.sin(a), 0.0])


def quat_roll(deg):
    a = math.radians(deg) / 2
    return np.array([math.cos(a), math.sin(a), 0.0, 0.0])


SUPINE, PRONE, UPRIGHT = quat_pitch(-90), quat_pitch(90), np.array([1.0, 0, 0, 0])
SIDE_L = quat_roll(90)


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeLink(KeysMixin):
    can_command = True

    def __init__(self, clock):
        self._init_keys()
        self.clock = clock
        self.quat, self.gyro, self.dq = SUPINE.copy(), np.zeros(3), np.zeros(29)
        self.q = np.zeros(29)
        self.stale = False
        self.raise_latest = False
        self.published: list = []
        self.foreign = 0
        self.sonic = (None, None)
        self.count = 0
        self.vmode = ""

    def latest(self):
        if self.raise_latest:
            raise RuntimeError("lowstate decode failed")
        self.count += 10
        t = self.clock() - (1.0 if self.stale else 0.0)
        return G.Sample(t=t, q=self.q.copy(), dq=self.dq.copy(), tau=np.zeros(29), quat=self.quat.copy(), gyro=self.gyro.copy(),
                        acc=np.array([0, 0, 9.81]), tick=int(self.count), temp=np.full(29, 40.0), err=np.zeros(29, int))

    def now(self):
        return self.clock()

    def publish(self, cmd):
        self.published.append((self.clock(), cmd))

    def foreign_lowcmd(self):
        return self.foreign

    def sonic_cmd(self):
        return self.sonic

    def max_gap_since(self, since):
        return 0.0

    def vendor_mode(self):
        return self.vmode

    def release_vendor_mode(self):
        self.vmode = ""
        return True


class FakeSonic:
    def __init__(self, clock):
        self.clock = clock
        self.alive_ = False
        self.gate_touched_ = False
        self.stop_touched_t = None
        self.flags: dict = {}
        self.k = 0
        self.terminated = 0
        self.stop_gate = True
        self.spawn_error = None

    def prepare(self):
        self.k += 1
        self.flags, self.gate_touched_, self.stop_touched_t = {}, False, None
        return f"/tmp/gate{self.k}", f"/tmp/log{self.k}"

    def spawn(self):
        if self.spawn_error:
            raise RuntimeError(self.spawn_error)
        self.alive_ = True

    @property
    def pid(self):
        return 4242 if self.alive_ else None

    def alive(self):
        return self.alive_

    def gate_touched(self):
        return self.gate_touched_

    def scan_log(self):
        return self.flags

    def env_check(self):
        return True, "env ok"

    def touch_stop_gate(self):
        if not self.stop_gate:
            return False
        self.stop_touched_t = self.clock()
        return True

    def gate_state(self):
        if not self.alive_:
            return None
        return "stopped" if self.stop_touched_t is not None else ("open" if self.gate_touched_ else "waiting")

    def terminate(self):
        self.terminated += 1
        self.alive_ = False

    def poll(self):
        pass


class FakeRunner:
    """Phases are set by the test; while in a publishing phase it publishes one command per tick through the link (like the runner)."""

    def __init__(self, link):
        self.link = link
        self.phase = "PRECHECK"
        self.events: list = []
        self.exit_code = 0
        self.gate_failed = False
        self.fault = None
        self.bad: list = []
        self.started = None
        self.exceptions = []
        self.ticks = 0
        self.raise_tick = False
        self.keys: list = []
        self.last_play = {"row": 9}
        self.log_path = None

    def precheck(self, s, rate, foreign_since=0):
        return list(self.bad)

    def start(self, t):
        self.started = t
        self.phase = "RAMP"

    def publishing(self):
        return self.phase in ("RAMP", "REPOSITION", "POLICY", "HOLD_FOR_SONIC", "POLICY_HOLD", "DAMP", "ESTOP_HOLD")

    def tick(self, t):
        self.ticks += 1
        self.keys += self.link.poll_keys()
        if self.raise_tick:
            raise RuntimeError("runner tick failed")
        if self.publishing():
            self.link.publish(G.Cmd.damping() if self.phase == "DAMP" else G.Cmd(np.zeros(29), np.ones(29), np.ones(29)))

    def on_loop_exception(self, t, e):
        self.exceptions.append(repr(e))
        self.link.publish(G.Cmd.damping())

    def save_log(self):
        pass


class FakeGuard:
    def __init__(self):
        self.state = "armed"
        self.reason = self.direction = self.pose = None
        self.fire_at = None
        self.done_at = None
        self.steps = []

    def reset(self):
        self.state = "armed"

    def arm(self):
        pass

    def step(self, t, q, dq, quat, gyro, tau=None, q_cmd=None):
        self.steps.append((t, None if q_cmd is None else np.asarray(q_cmd).copy()))
        if self.state == "armed":
            if self.fire_at is None or t < self.fire_at:
                return None
            self.state, self.reason, self.direction = "falling", "tilt", 180.0
        if self.done_at is not None and t >= self.done_at:
            self.state, self.pose = "done", "supine"
        return {"q": np.full(29, 0.1), "kp": np.full(29, 50.0), "kd": np.full(29, 2.0), "state": self.state}


class FakePub:
    def __init__(self):
        self.sent: list = []
        self.peers = 1

    def send(self, msg):
        self.sent.append(msg)

    def poll_peers(self):
        return self.peers

    def close(self):
        pass


class FakeSub:
    def __init__(self):
        self.inbox: list = []

    def recv_all(self):
        out, self.inbox = self.inbox, []
        return out

    def close(self):
        pass


class Plan:
    def __init__(self, name):
        self.name, self.traj = name, {"T": 100}


def make(cfg=None, chain_refusal=None, **over):
    """A supervisor wired to fakes. Returns (sup, ns) with ns.clock, .link, .sonic, .pub, .sub, .runners, .guards."""
    import types
    clock = Clock()
    ns = types.SimpleNamespace(clock=clock, link=FakeLink(clock), sonic=FakeSonic(clock), pub=FakePub(), sub=FakeSub(), runners=[], guards=[])
    ns.gateway = SonicGateway(pub=ns.pub, sub=ns.sub)

    def mk_runner(plan, link, gate, slog, starter, n):
        r = FakeRunner(link)
        r.plan, r.starter = plan.name, starter
        ns.runners.append(r)
        return r

    def mk_guard():
        g = FakeGuard()
        ns.guards.append(g)
        return g
    c = SupervisorConfig(vendor_mode_check=False, **(cfg or {}))
    plans = {"getup_back_i2w": Plan("getup_back_i2w"), "getup_front_f3w": Plan("getup_front_f3w")}
    sup = Supervisor(c, ns.link, ns.sonic, ns.gateway, plans, mk_guard, mk_runner, lambda tr: SS.SonicStarter(tr, clock=clock),
                     chain_refusal=chain_refusal, clock=clock, wall=lambda: 1.7e9 + clock.t, log=lambda m: None, **over)
    return sup, ns


def run(sup, ns, seconds, dt=0.02, each=None):
    n = int(round(seconds / dt))
    for _ in range(n):
        ns.clock.t += dt
        if each is not None:
            each()
        sup.tick()


def to_lying(sup, ns):
    run(sup, ns, 2.2)
    assert sup.state == "LYING", sup.status()


def to_sonic(sup, ns):
    """LYING -> getup -> loaded -> plan -> handover -> SONIC (fakes)."""
    to_lying(sup, ns)
    rep = sup.handle({"op": "getup", "confirm_clear": True})
    assert rep["ok"], rep
    ns.sonic.flags["loaded"] = 1.0
    run(sup, ns, 0.1)
    r = ns.runners[-1]
    assert r.started is not None
    r.phase = "HOLD_FOR_SONIC"
    run(sup, ns, 0.1)
    r.phase = "GATE_OPEN"
    ns.sonic.gate_touched_ = True
    r.starter.gate_opened()
    run(sup, ns, 0.1)
    r.phase = "RELEASED"
    ns.link.quat = UPRIGHT.copy()
    ns.link.foreign += 5
    ns.link.sonic = (np.full(29, 0.3), ns.clock.t)
    run(sup, ns, 0.04)
    assert sup.state == "SONIC", sup.status()
    return r
