"""MuJoCo closed loop of runner/getup_scripted.py (ScriptedRunner on the CURRENT getup_runner.py) on the scripted agent's
simulated G1 (scripted/gsim.py). Adapted from scripted/sim_runner_test.py (which drives the stale base copy). A SimLink
stands in for DDS; nothing inside the runner is mocked. Without SONIC the run uses --no-handover (POLICY_HOLD at done).

Run guarded (MuJoCo only, no Kit), from scripted/:  CORES=2 MEM=4 ./run_guard.sh rc_v8 ../runner/sim_closed_loop.py \
    --traj traj/getup_v8.npz --trials 3
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

RUNNER = Path(__file__).resolve().parent
SCRIPTED = RUNNER.parent / "scripted"
sys.path.insert(0, str(RUNNER))
sys.path.insert(0, str(SCRIPTED))
sys.path.insert(1, str(SCRIPTED / "pydeps"))
import getup_runner as G  # noqa: E402
import getup_scripted as GS  # noqa: E402
from gsim import KD0, KP0, Sim  # noqa: E402
from opt_stage import sample_cond  # noqa: E402


class SimLink:
    can_command = True

    def __init__(self, sim, t_max, keys=None):
        self.sim, self.t_max = sim, t_max
        self.clock, self.tick, self.cmd, self.published = 0.0, 0, None, 0
        self.keys = sorted(keys or [])

    def now(self):
        return self.clock

    def sleep_until(self, t):
        while self.clock + 1e-9 < t:
            if self.cmd is None:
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
        return G.Sample(t=self.clock, q=s.q(), dq=s.dq(), tau=s.tau.copy(), quat=d.qpos[3:7].copy(), gyro=s.gyro(),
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


def trial(traj, lay, cond, seconds, yaw, log_path=None):
    sim = Sim(cond["rand"])
    rng = np.random.default_rng(cond["seed"])
    sim.reset_lying(rng, joint_noise=cond["noise"], yaw=yaw)
    link = SimLink(sim, seconds)
    GS.ScriptedRunner.traj = traj
    r = GS.ScriptedRunner(lay, None, link, live=True, handover=False, log_path=log_path, verbose=False)
    bad = r.precheck(link.latest(), 500.0, foreign_since=0)
    if bad:
        return {"ok": False, "precheck": bad}
    zs, tilts = [], []
    orig = link.sleep_until

    def rec(t):
        orig(t)
        zs.append(sim.pelvis_z())
        tilts.append(sim.tilt_deg())
    link.sleep_until = rec
    code = r.run()
    z, tl = np.array(zs[-150:]), np.array(tilts[-150:])
    ok = bool(r.phase == "POLICY_HOLD" and r.done_t is not None and (z >= 0.70).all() and (tl < 10).all())
    return {"ok": ok, "phase": r.phase, "fault": r.fault, "exit": code, "done_t": None if r.done_t is None else round(r.done_t, 2),
            "notes": sorted({n for _t, n in r.notes}), "z_min_last3s": round(float(z.min()), 3),
            "tilt_max_last3s": round(float(tl.max()), 1), "clamps": r.counts,
            "finished_check_last": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.done_det.last.items()},
            "events": [(round(t, 2), m[:120]) for t, m in r.events][-5:]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--layout", default=str(RUNNER / "layout_scripted_g1.yaml"))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--log", help="runner npz log of trial 0")
    a = ap.parse_args()
    tr, probs, sha = GS.load_checked(a.traj)
    lay = G.load_layout(a.layout)
    print(json.dumps({"traj_sha256": sha, "pinned": (lay.scripted or {}).get("traj_sha256") == sha, "problems": probs}), flush=True)
    rng = np.random.default_rng(a.seed)
    res = []
    for k in range(a.trials):
        c = sample_cond(rng)
        r = trial(tr, G.load_layout(a.layout), c, a.seconds, float(rng.uniform(-math.pi, math.pi)), a.log if k == 0 else None)
        res.append(r)
        print(json.dumps(r, default=str), flush=True)
    print(json.dumps({"SUMMARY_ok": sum(r["ok"] for r in res), "trials": len(res)}), flush=True)
