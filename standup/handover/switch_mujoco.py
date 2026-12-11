#!/usr/bin/env python3
"""MuJoCo model of the get-up -> SONIC hand-over (the switch ONLY): the gate exactly as the runner applies it, then a model of the
patched deploy's standing-start ramp (patch v3, g1_deploy_onnx_ref.cpp InitControl) on scripted/gsim.py.

WHAT IS MODELLED (and what is not)
  * Before the gate: the get-up's own commands (the scripted player's stand row + balancer, gains = the trajectory's row gains).
  * The gate: mode A runs the REAL runner/getup_scripted.py ScriptedRunner (handover=True) in closed loop: its FinishedCheck,
    maybe_open_gate (log lines, pose-ok status, ZMQ peer, pid check), the touch of a real gate file, the silence limit and the take-back.
    Mode B places the robot standing with random perturbations, lets the scripted balancer settle it, and applies the runner's
    FinishedCheck (same class, same layout thresholds) to open the gate; the runner state machine is not run.
  * The deploy (a model, not the binary): sees the gate file after `--latency-ms` (default: random 2-10 ms), captures the measured joint
    angles, and from then on commands, every 20 ms, q = q0 (1-r) + default r with r = time_/ramp (time_ += 0.02 per tick, the
    first tick at the capture), SONIC kp/kd (= robot_params.KP/KD), then holds the default angles with the same gains ("Init Done").
    Between the runner's last command and the deploy's first, the motors hold the last command for 0.1 s, then are passive
    (the simulator's behaviour in agent 2's Isaac harness; UNVERIFIED on the G1).
  * After Init Done (+1 tick) the real SONIC policy would take over. IT IS NOT MODELLED. --post hold keeps the PD hold at the default
    angles (known to topple a free G1 in about 1.4 s: PROTOCOL section 0); --post balancer runs the scripted joint-space balancer
    on top of the default pose with SONIC gains, a crude stand-in for "a policy that balances", NOT SONIC.
  So this test measures the ramp + PD part only: how far the switch pushes the robot (tilt, rate, height, sag) by the time SONIC's policy
  would start (CONTROL = first deploy tick after Init Done), and whether a robot that balances from then on can keep it.

Usage (from anywhere):  GR00T_WBC_DIR=... GSIM_SELFCOL=1 python switch_mujoco.py --mode B --n 200 --workers 6 --out res.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent / "runner"
SCRIPTED = HERE.parent / "scripted"
for p in (RUNNER, SCRIPTED):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import getup_runner as G  # noqa: E402
import getup_scripted as GS  # noqa: E402
from gsim import DEFAULT, KD0, KP0, Sim, place_on_feet, stance_calib  # noqa: E402
from opt_stage import sample_cond  # noqa: E402
from sim_closed_loop import SimLink  # noqa: E402

DT = 0.02
SUB = 0.005
HOLD_LAST_S = 0.1          # simulator behaviour: the last command is held 0.1 s, then the motors are passive
FALL_Z, FALL_TILT = 0.60, 20.0   # handover_sim.py's PASS rule: no fall = pelvis z >= 0.6 m and tilt <= 20 deg


class Deploy:
    """The patched deploy's INIT ramp, as a function of time since its first command."""

    def __init__(self, t_first, q0, ramp_s, stock=False):
        self.t0, self.q0, self.ramp, self.stock = t_first, np.asarray(q0, float).copy(), ramp_s, stock
        # Control() ticks every 20 ms; the pre-call InitControl() at capture is tick 0 with time_ = 0.02
        self.n_ramp = sum(1 for j in range(10000) if DT * (j + 1) < ramp_s)       # ticks with time_ < duration_
        self.t_init_done = self.t0 + DT * self.n_ramp                              # the tick with time_ >= duration_
        self.t_control = self.t_init_done + DT                                     # next tick: start latched -> CONTROL

    def target(self, t, q_now=None):
        j = max(0, int(math.floor((t - self.t0) / DT + 1e-9)))
        time_ = DT * (j + 1)
        if time_ < self.ramp:
            r = time_ / self.ramp
            if self.stock:      # stock InitControl: the target is recomputed from the CURRENT measured angle at every tick
                if j != getattr(self, "_j", None):
                    self._j, self._qj = j, np.asarray(q_now, float).copy()
                return self._qj * (1 - r) + DEFAULT * r
            return self.q0 * (1 - r) + DEFAULT * r
        return DEFAULT.copy()


class World(SimLink):
    """Sim link for the runner (mode A) and for the mode B loop: 5 ms physics sub-steps, the deploy model, metrics."""

    def __init__(self, sim, t_max, gate_file=None, latency_s=0.005, ramp_s=0.5, post="hold", traj=None, post_s=10.0, stock=False):
        super().__init__(sim, t_max)
        self.stock = stock
        self.gate_file, self.latency, self.ramp_s, self.post, self.post_s = gate_file, latency_s, ramp_s, post, post_s
        self.last_pub_clock = None
        self.foreign = 0
        self.gate_t = None
        self.dep: Deploy | None = None
        self.starter = None
        self.rec = []                      # (t - gate_t, z, tilt, gyro_norm, pelvis xy, q knees)
        self.first_nonfoot = None
        self.traj = traj
        self.bal = None
        self.sonic_cmds = 0
        self.released_clock = None

    # ---- link API
    def foreign_lowcmd(self):
        return self.foreign

    def publish(self, cmd):
        self.cmd = cmd
        self.published += 1
        self.last_pub_clock = self.clock

    def end(self):
        if self.gate_t is not None and self.clock > self.gate_t + self.post_s:
            return True
        return self.clock > self.t_max

    # ---- the deploy
    def open_gate(self, t):
        """The gate was touched at sim time t (substep boundary): the deploy sees it after the latency and captures the pose."""
        if self.gate_t is None:
            self.gate_t = t
            self.t_first = t + self.latency

    def _command(self):
        s, t = self.sim, self.clock
        if self.gate_t is not None and t >= self.t_first - 1e-9:
            if self.dep is None:
                self.dep = Deploy(self.t_first, s.q(), self.ramp_s, stock=self.stock)
                self.foreign += 1            # the runner's CRC check sees a foreign rt/lowcmd from here
                if self.post == "balancer":
                    from balance import Balancer
                    tr = self.traj
                    cb, er = stance_calib(s, DEFAULT)
                    self.bal = Balancer(kx=float(tr["kx"]), kv=float(tr["kv"]), ky=float(tr["ky"]), kvy=float(tr["kvy"]),
                                        max_shift=min(float(tr["max_shift"]), 0.5), dt=DT, com_pelvis=cb, e_ref=er,
                                        hip_k=float(tr["hip_k"]) if "hip_k" in tr else 0.0)
            tgt = self.dep.target(t, s.q())
            if self.post == "balancer" and t >= self.dep.t_control - 1e-9:
                if not hasattr(self, "_bal_t") or t - self._bal_t >= DT - 1e-9:
                    off, _e = self.bal(s.q(), s.d.qpos[3:7].copy(), *self._bal_ref)
                    self._bal_off, self._bal_t = off, t
                tgt = np.clip(tgt + self._bal_off, s.lo, s.hi)
            return tgt, np.ones(29), np.ones(29)
        # before SONIC: the get-up's last command, held 0.1 s, then passive
        if self.cmd is None or self.last_pub_clock is None or t - self.last_pub_clock > HOLD_LAST_S + 1e-9:
            return s.q(), np.zeros(29), np.zeros(29)
        return self.cmd.q, self.cmd.kp / KP0, self.cmd.kd / KD0

    def _substep(self):
        s = self.sim
        tgt, gain, dgain = self._command()
        tgt = np.clip(tgt, s.lo, s.hi)
        s.gain, s.dgain = np.asarray(gain), np.asarray(dgain)
        s.cmd_queue.append(tgt)
        use = s.cmd_queue[0] if len(s.cmd_queue) > s.delay else s.cmd_queue[-1]
        if len(s.cmd_queue) > s.delay:
            s.cmd_queue.pop(0)
        s._pd(use)
        mujoco.mj_step(s.m, s.d)
        self.clock += SUB
        self.tick += 5

    def advance(self, t):
        if self.gate_file is not None and self.gate_t is None and os.path.exists(self.gate_file):
            self.open_gate(self.clock)           # the runner touched it in the tick that just ended
        while self.clock + 1e-9 < t:
            self._substep()
            if self.gate_t is not None and abs(((self.clock - self.gate_t) / DT) - round((self.clock - self.gate_t) / DT)) < 1e-6:
                self._record()
        if self.starter is not None:
            self.starter.pump()

    sleep_until = advance

    def _record(self):
        s = self.sim
        f, fb = s.contact_forces()
        self.rec.append((self.clock - self.gate_t, s.pelvis_z(), s.tilt_deg(), float(np.linalg.norm(s.gyro())),
                         float(s.d.qpos[0]), float(s.d.qpos[1]), float(fb)))


class FakeTransport:
    def __init__(self):
        self.sent = []

    def poll_peers(self):
        return 1

    def send(self, msg):
        self.sent.append(msg)

    def close(self):
        pass


def summarise(w: World, dep_ramp_s):
    """Metrics from the recorded samples after the gate."""
    if w.dep is None or not w.rec:
        return {"switched": False}
    R = np.array(w.rec)
    t, z, tilt, gy = R[:, 0], R[:, 1], R[:, 2], R[:, 3]
    tf = w.t_first - w.gate_t
    tc = w.dep.t_control - w.gate_t
    fall = np.where((z < FALL_Z) | (tilt > FALL_TILT))[0]
    k_c = int(np.argmin(np.abs(t - tc)))
    k_0 = int(np.argmin(np.abs(t - 0.0)))
    win = (t >= 0) & (t <= tc + 1e-9)
    return {"switched": True, "latency_ms": round(1e3 * (w.t_first - w.gate_t), 1), "t_control_s": round(tc, 3),
            "fell": bool(len(fall)), "t_fall_s": None if not len(fall) else round(float(t[fall[0]]), 2),
            "tilt_max_window": round(float(tilt[win].max()), 2), "tilt_max_10s": round(float(tilt.max()), 2),
            "tilt_at_control": round(float(tilt[k_c]), 2), "gyro_at_control": round(float(gy[k_c]), 3),
            "z_at_gate": round(float(z[k_0]), 4), "z_at_control": round(float(z[k_c]), 4),
            "z_drop_at_control_cm": round(100 * float(z[k_0] - z[k_c]), 2), "z_min_10s": round(float(z.min()), 3),
            "drift_m": round(float(np.hypot(R[-1, 4] - R[k_0, 4], R[-1, 5] - R[k_0, 5])), 3),
            "nonfoot_force_max_N": round(float(R[:, 6].max()), 1)}


def load_layout_traj(traj_path):
    tr, probs, sha = GS.load_checked(traj_path)
    assert not probs, probs
    return tr, sha


def stand_state_B(sim, tr, rng, scale):
    """Place the robot standing at the trajectory's last row with random perturbations (before the get-up's balancer settles it)."""
    q = tr["q_ref"][-1].copy()
    legs = np.arange(12)
    q[legs] += rng.uniform(-0.12, 0.12, 12) * scale
    q[12:15] += rng.uniform(-0.05, 0.05, 3) * scale
    q[15:] += rng.uniform(-0.15, 0.15, 14) * scale
    q = np.clip(q, sim.lo, sim.hi)
    place_on_feet(sim.m, sim.d, sim.qadr, q, yaw=0.0)
    # random heading
    yaw = rng.uniform(-math.pi, math.pi)
    qy = np.zeros(4)
    mujoco.mju_axisAngle2Quat(qy, [0, 0, 1], yaw)
    qn = np.zeros(4)
    mujoco.mju_mulQuat(qn, qy, sim.d.qpos[3:7].copy())
    sim.d.qpos[3:7] = qn
    sim.d.qpos[2] += 0.004
    sim.d.qvel[:] = 0
    sim.d.qvel[6:] = 0
    mujoco.mj_forward(sim.m, sim.d)
    sim.tgt = q
    sim.cmd_queue = []
    return q


def trial_B(args):
    k, seed, kw = args
    rng = np.random.default_rng(seed)
    cond = sample_cond(rng)
    tr, sha = load_layout_traj(kw["traj"])
    lay = G.load_layout(kw["layout"])
    sim = Sim(cond["rand"])
    stand_state_B(sim, tr, rng, scale=float(rng.uniform(0.0, 1.0)))
    gate_lat = kw["latency_ms"] / 1e3 if kw["latency_ms"] >= 0 else float(rng.uniform(0.002, 0.010))
    w = World(sim, 60.0, gate_file=None, latency_s=gate_lat, ramp_s=kw["ramp"], post=kw["post"], traj=tr, post_s=kw["post_s"], stock=kw["stock"])
    pc = GS._player_modules()
    player = pc.Player(tr)
    player.start(sim.q(), -tr["t_end"] - 1.0)      # plan clock far past the end: the hold row with the balancer active
    det = G.FinishedCheck(lay.done)
    t_gate = None
    w.cmd = None
    for i in range(int(40 / DT)):
        t = w.clock
        s = w.latest()
        cmd = player.step(t, s.q, s.dq, s.quat, s.gyro)
        if (sim.tilt_deg() > 45) or sim.pelvis_z() < 0.45:
            return {"k": k, "seed": seed, "outcome": "fell_before_gate", "friction": cond["rand"]["friction"]}
        height, _f = G.estimate_height(s.q, s.quat)
        ok = det.update(t, s, height, G.tilt_deg(s.quat))
        if ok:
            t_gate = t                     # the runner stops publishing in this tick: nothing is sent
            w.open_gate(t)
            break
        q = G.limit_command(lay, cmd["q"], cmd["kp"], cmd["kd"], s, w.cmd.q if w.cmd is not None else None, {kk: 0 for kk in G.CLAMP_KINDS})
        w.publish(G.Cmd(q, cmd["kp"].copy(), cmd["kd"].copy()))
        w.advance(t + DT)
    if t_gate is None:
        return {"k": k, "seed": seed, "outcome": "gate_never_opened", "friction": cond["rand"]["friction"]}
    w._bal_ref = stance_calib(sim, DEFAULT)
    # run until the end
    while not w.end():
        w.advance(w.clock + DT)
    out = summarise(w, kw["ramp"])
    out.update({"k": k, "seed": seed, "outcome": "switched", "t_gate_s": round(t_gate, 2), "friction": round(cond["rand"]["friction"], 2),
                "dmass": round(cond["rand"]["dmass"], 2), "gate_values": {a: round(float(b), 3) for a, b in det.last.items() if a != "good"}})
    return out


def trial_A(args):
    k, seed, kw = args
    rng = np.random.default_rng(seed)
    cond = sample_cond(rng)
    tr, sha = load_layout_traj(kw["traj"])
    lay = G.load_layout(kw["layout"])
    yaw = float(rng.uniform(-math.pi, math.pi))
    sim = Sim(cond["rand"])
    sim.reset_lying(np.random.default_rng(cond["seed"]), joint_noise=cond["noise"], yaw=yaw)
    gate_lat = kw["latency_ms"] / 1e3 if kw["latency_ms"] >= 0 else float(rng.uniform(0.002, 0.010))
    with tempfile.TemporaryDirectory() as td:
        gate, log = os.path.join(td, "gate"), os.path.join(td, "sonic.log")
        w = World(sim, 90.0, gate_file=gate, latency_s=gate_lat, ramp_s=kw["ramp"], post=kw["post"], traj=tr, post_s=kw["post_s"], stock=kw["stock"])
        from sonic_start import SonicStarter
        tp = FakeTransport()
        starter = SonicStarter(tp, clock=lambda: w.clock)
        w.starter = starter
        GS.ScriptedRunner.traj = tr
        r = GS.ScriptedRunner(lay, None, w, live=True, handover=True, verbose=False, gate_file=gate, sonic_log=log, starter=starter)
        with open(log, "w") as f:                     # the deploy's lines (patch v3), written after the runner started
            f.write("[standing-start] config: SONIC_START_GATE_FILE=%s SONIC_STANDING_START_RAMP_S=%g SONIC_START_GATE_TIMEOUT_S=(unset)\n" % (gate, kw["ramp"]))
            f.write("[standing-start] mode: standing start, INIT ramp %f s, gated\n" % kw["ramp"])
            f.write("[start-gate] loaded; NO rt/lowcmd until %s is touched AFTER this line\n" % gate)
        with open(gate + ".status", "w") as f:
            f.write("loaded\npose-ok\n")
        bad = r.precheck(w.latest(), 500.0, foreign_since=0)
        if bad:
            return {"k": k, "seed": seed, "outcome": "precheck", "why": bad}
        w._bal_ref = None
        orig_open = w.open_gate

        def open_gate(t):
            orig_open(t)
            w._bal_ref = stance_calib(sim, DEFAULT)
        w.open_gate = open_gate
        code = r.run()
        res = {"k": k, "seed": seed, "friction": round(cond["rand"]["friction"], 2), "runner_phase": r.phase, "runner_fault": r.fault,
               "runner_exit": code, "done_t": r.done_t, "gate_t": None if r.gate_t is None else round(r.gate_t, 2),
               "start_msgs": starter.summary()["sent"].get("command", 0),
               "start_first_after_gate_ms": None if starter.first_start_t is None or starter.gate_t is None else round(1e3 * (starter.first_start_t - starter.gate_t), 1)}
        if r.gate_t is None:
            res["outcome"] = "no_gate"
            res["notes"] = sorted({n for _t, n in r.notes})
            lp = r.last_play or {}
            lat = w.latest()
            res["deviation"] = {"events": [m[:110] for _t, m in r.events if "DEVIATION" in m], "row": lp.get("row"), "retries": lp.get("retries"),
                                "retry_max": int(tr["retry_max"]), "retry_row": int(tr["retry_row"]), "tilt": round(float(lp.get("tilt", -1)), 1),
                                "x_axis_z": round(float(G.quat_to_rot(lat.quat)[2, 0]), 2), "t_s": round(w.clock, 2)}
            return res
        res["outcome"] = "switched" if w.dep is not None else "gate_no_deploy"
        res.update(summarise(w, kw["ramp"]))
        if w.dep is not None:
            res["runner_released_ok"] = bool(r.phase in ("RELEASED", "FINISHED") and r.fault is None)
        return res


def wilson_upper(k, n, z=1.96):
    """Upper end of the 95 % Wilson interval for k failures of n; also the exact (Clopper-Pearson) bound via beta quantile if scipy."""
    try:
        from scipy.stats import beta
        return float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    except Exception:  # noqa: BLE001
        p = k / n
        d = 1 + z * z / n
        c = p + z * z / (2 * n)
        a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return (c + a) / d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["A", "B"], default="B")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--traj", default=str(SCRIPTED / "traj" / "getup_v9.npz"))
    ap.add_argument("--layout", default=str(RUNNER / "layout_scripted_g1.yaml"))
    ap.add_argument("--ramp", type=float, default=0.5)
    ap.add_argument("--latency-ms", type=float, default=-1.0, help="deploy latency from the gate touch to its first command; <0 = random 2-10 ms")
    ap.add_argument("--post", choices=["hold", "balancer"], default="hold")
    ap.add_argument("--stock", action="store_true", help="model the STOCK ramp (target from the current angle at every tick; use --ramp 3): calibration against the 0/18 in Isaac")
    ap.add_argument("--post-s", type=float, default=10.0)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    kw = {"traj": a.traj, "layout": a.layout, "ramp": a.ramp, "latency_ms": a.latency_ms, "post": a.post, "post_s": a.post_s, "stock": a.stock}
    fn = trial_B if a.mode == "B" else trial_A
    jobs = [(k, a.seed + k, kw) for k in range(a.n)]
    t0 = time.time()
    if a.workers > 1:
        with Pool(min(a.workers, 6)) as p:
            res = list(p.imap(fn, jobs, chunksize=1))
    else:
        res = [fn(j) for j in jobs]
    sw = [r for r in res if r.get("outcome") == "switched"]
    from collections import Counter
    summ = {"mode": a.mode, "post": a.post, "ramp_s": a.ramp, "latency_ms": a.latency_ms, "n": len(res), "outcomes": dict(Counter(r.get("outcome") for r in res)),
            "switched": len(sw), "fell_within_post_s": sum(r["fell"] for r in sw),
            "fell_upper95": None if not sw else round(wilson_upper(sum(r["fell"] for r in sw), len(sw)), 4),
            "elapsed_s": round(time.time() - t0)}
    # "reaches CONTROL in a state the policy can start from": the Isaac go criteria of ROBOT_TEST_PLAN S4 (tilt < 10 deg, height
    # drop < 5 cm) applied at the first deploy tick after Init Done (a proxy: the policy's own recovery is NOT modelled)
    if sw:
        bad = [r for r in sw if r["tilt_at_control"] >= 10.0 or r["z_drop_at_control_cm"] >= 5.0 or r["nonfoot_force_max_N"] > 0 and False]
        summ["control_state_outside_10deg_5cm"] = len(bad)
        summ["control_state_outside_upper95"] = round(wilson_upper(len(bad), len(sw)), 4)
    for key in ("tilt_at_control", "z_drop_at_control_cm", "tilt_max_window", "gyro_at_control", "t_fall_s", "tilt_max_10s"):
        v = np.array([r[key] for r in sw if r.get(key) is not None], float)
        if len(v):
            summ[key] = {"min": round(float(v.min()), 2), "median": round(float(np.median(v)), 2), "p95": round(float(np.percentile(v, 95)), 2), "max": round(float(v.max()), 2)}
    print(json.dumps(summ, indent=1))
    if a.out:
        json.dump({"summary": summ, "trials": res}, open(a.out, "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
