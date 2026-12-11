"""Closed-loop test of the ROBOT runner code (getup_runner_scripted.py -> getup_runner_base.Runner) on the MuJoCo robot:
a SimLink stands in for the DDS link (lowstate from the simulation, lowcmd q/kp/kd applied by the simulated motors).
Nothing is mocked inside the runner: prechecks, RAMP, clamps, watchdog, e-stop table, done detector all run as on the robot.

python sim_runner_test.py --traj traj/getup_v1.npz --trials 10 [--keys 12.0:x] [--seconds 40]
Without SONIC in the simulation the run uses --no-handover behaviour: at done the runner goes to POLICY_HOLD (the balancer
keeps the robot up) and the run ends at --seconds.
"""
import argparse
import json
import math
import sys

import numpy as np

import getup_runner_base as B
import getup_runner_scripted as RS
from gsim import Sim, KP0, KD0
from opt_stage import sample_cond
from player_core import load_traj


class SimLink:
    can_command = True

    def __init__(self, sim, t_max, keys=None):
        self.sim, self.t_max = sim, t_max
        self.clock = 0.0
        self.tick = 0
        self.cmd = None
        self.keys = sorted(keys or [])
        self.published = 0

    def now(self):
        return self.clock

    def sleep_until(self, t):
        while self.clock + 1e-9 < t:
            if self.cmd is None:  # nothing sent yet: motors passive
                gain, dgain, q = np.zeros(29), np.zeros(29), self.sim.q()
            else:
                gain, dgain, q = self.cmd.kp / KP0, self.cmd.kd / KD0, self.cmd.q
            self.sim.step(q, gain=gain, dgain=dgain)
            self.clock += 0.02
            self.tick += 20

    def end(self):
        return self.clock > self.t_max

    def latest(self):
        s, d = self.sim, self.sim.d
        return B.Sample(t=self.clock, q=s.q(), dq=s.dq(), tau=s.tau.copy(), quat=d.qpos[3:7].copy(), gyro=s.gyro(),
                        acc=np.array([0, 0, 9.81]), tick=self.tick, temp=np.full(29, 35.0), err=np.zeros(29, int))

    def foreign_lowcmd(self):
        return 0

    def poll_keys(self):
        out = []
        while self.keys and self.keys[0][0] <= self.clock:
            out.append(self.keys.pop(0)[1])
        return out

    def publish(self, cmd):
        self.cmd = cmd
        self.published += 1

    def close(self):
        pass


def trial(traj, lay, cond, seconds, keys, yaw, log_path=None):
    sim = Sim(cond["rand"])
    rng = np.random.default_rng(cond["seed"])
    sim.reset_lying(rng, joint_noise=cond["noise"], yaw=yaw)
    link = SimLink(sim, seconds, keys)
    RS.TRAJ = traj
    r = RS.ScriptedRunner(lay, None, link, live=True, handover=False, log_path=log_path, verbose=False, max_seconds=None)
    bad = r.precheck(link.latest(), 500.0, foreign_since=0)
    if bad:
        return {"ok": False, "precheck": bad}
    zs, tilts = [], []
    # run() loops until link.end(); record the last 3 s from the simulation itself
    orig_sleep = link.sleep_until

    def sleep_rec(t):
        orig_sleep(t)
        zs.append(sim.pelvis_z())
        tilts.append(sim.tilt_deg())
    link.sleep_until = sleep_rec
    code = r.run()
    z, tl = np.array(zs[-150:]), np.array(tilts[-150:])
    ok = bool(r.phase == "POLICY_HOLD" and (z >= 0.73).all() and (tl < 10).all() and float(np.abs(sim.dq()).max()) < 0.5)
    return {"ok": ok, "phase": r.phase, "fault": r.fault, "exit": code, "done_t": None if r.done_t is None else round(r.done_t, 2),
            "z_min_last3s": round(float(z.min()), 3), "tilt_max_last3s": round(float(tl.max()), 1), "clamps": r.counts,
            "events": [(round(t, 2), m) for t, m in r.events][-4:]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--layout", default="layout_scripted_g1.yaml")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--keys", default="")
    ap.add_argument("--log", help="runner npz log of trial 0 (a valid 'replay' input for getup_runner_scripted.py)")
    a = ap.parse_args()
    traj = load_traj(a.traj)
    from player_core import validate
    print(json.dumps({"validate (robot main() refuses if not empty)": validate(traj, RS.KP_MAX, RS.KD_MAX, need_envelope=True)}))
    lay = B.load_layout(a.layout)
    keys = [(float(x.split(":")[0]), x.split(":")[1]) for x in a.keys.split(",") if x]
    rng = np.random.default_rng(a.seed)
    res = []
    for k in range(a.trials):
        c = sample_cond(rng)
        r = trial(traj, lay, c, a.seconds, keys, float(rng.uniform(-math.pi, math.pi)), a.log if k == 0 else None)
        res.append(r)
        print(json.dumps(r, default=str), flush=True)
    print(json.dumps({"summary": True, "ok": sum(r["ok"] for r in res), "n": len(res)}))
