#!/usr/bin/env python3
"""MuJoCo evidence for the reposition phase (runner/reposition.py): the REAL ScriptedRunner (runner/getup_scripted.py, v9, the demo
layout) in closed loop on scripted/gsim.py (self-collision on), from RANDOM supine limb configurations.

Modes
  repo     random limb configuration -> runner with REPOSITION -> v9 get-up -> POLICY_HOLD (handover=False)
  norepo   the same random configuration, the same conditions, but `--no-reposition` (the plan's own 1 s blend from where the limbs are)
  nominal  evaluate.py's start (reset_lying: legs/arms at the lying pose +-0.15 rad), no reposition: the 183/200 baseline of the plan
           (here through the runner, so a damping by a runner fault also counts)

A random configuration = LYING_ANGLES + a per-joint offset (ranges in `sample_config`), rejected if the limbs interpenetrate, then
let to settle for 1.5 s in damping (kp 0, kd 8: how a released robot lies) so that every start is a resting pose; also rejected if
the body does not rest within the back-lying cone. The conditions (friction, torso mass, gains, delay, yaw) are those of
`evaluate.py --seed S` (the same stream as the plan's 183/200 on seeds 7 + 11).

    GR00T_WBC_DIR=... GSIM_SELFCOL=1 python reposition_eval.py --mode repo --seeds 7,11 --n 100 --workers 5 --out repo.json
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
STANDUP = HERE.parent
for p in (STANDUP / "runner", STANDUP / "scripted", STANDUP / "policy"):
    sys.path.insert(0, str(p))
import getup_runner as G  # noqa: E402
import getup_scripted as GS  # noqa: E402
import reposition as RP  # noqa: E402
from gsim import KD0, Sim  # noqa: E402
from opt_stage import sample_cond  # noqa: E402
from sim_closed_loop import SimLink  # noqa: E402
from standup import robot_params as P  # noqa: E402

TRAJ = STANDUP / "scripted" / "traj" / "getup_v9.npz"
LAYOUT = STANDUP / "runner" / "layout_scripted_g1.yaml"
LYING = np.array(P.LYING_ANGLES, float)


def sample_config(rng):
    """Offsets from the lying pose: a person put the robot on its back and arranged (or did not arrange) the limbs."""
    d = np.zeros(29)
    for off in (0, 6):                                   # legs, left then right
        d[off + 0] = rng.uniform(-0.5, 0.5)              # hip pitch
        d[off + 1] = rng.uniform(-0.35, 0.35)            # hip roll
        d[off + 2] = rng.uniform(-0.4, 0.4)              # hip yaw
        d[off + 3] = rng.uniform(0.0, 0.9)               # knee
        d[off + 4] = rng.uniform(-0.4, 0.4)              # ankle pitch
        d[off + 5] = rng.uniform(-0.2, 0.2)              # ankle roll
    d[12] = rng.uniform(-0.5, 0.5)
    d[13:15] = rng.uniform(-0.15, 0.15, 2)
    for off, sgn in ((15, 1.0), (22, -1.0)):             # arms, left then right (roll sign mirrored)
        d[off + 0] = rng.uniform(-1.0, 1.0)              # shoulder pitch
        d[off + 1] = sgn * rng.uniform(0.0, 0.9)         # shoulder roll (away from the body)
        d[off + 2] = rng.uniform(-0.6, 0.6)
        d[off + 3] = rng.uniform(0.0, 1.5)               # elbow
        d[off + 4] = rng.uniform(-1.0, 1.0)              # wrist roll
        d[off + 5:off + 7] = rng.uniform(-0.6, 0.6, 2)
    return LYING + d


def self_penetration(sim, tol=0.004):
    m, d = sim.m, sim.d
    floor = sim.floor_geom
    return any(c.dist < -tol and floor not in (c.geom1, c.geom2) for c in d.contact[:d.ncon])


def place_random(sim, rng, yaw, max_tries=30):
    """Random limb configuration, resting in damping, inside the back-lying cone. Returns the number of rejected samples."""
    rej = 0
    for _ in range(max_tries):
        q = sample_config(rng)
        sim.reset_lying(rng, joint_noise=0.0, yaw=yaw, q_lying=q)
        if self_penetration(sim):
            rej += 1
            continue
        for _k in range(75):                              # 1.5 s released: kp 0, kd 8
            sim.step(sim.q(), gain=np.zeros(29), dgain=G.DAMPING_KD / KD0)
        if self_penetration(sim) or RP.supine_angle_deg(sim.d.qpos[3:7]) > RP.SUPINE_CONE_DEG or np.abs(sim.dq()).max() > 0.5:
            rej += 1
            continue
        sim.tgt = sim.q()
        sim.cmd_queue = []
        return rej
    raise RuntimeError("no resting back-lying configuration found")


def trial(args):
    mode, seed, k, cond, yaw, cfg_over = args
    tr, probs, sha = GS.load_checked(TRAJ)
    lay = G.load_layout(LAYOUT)
    if cfg_over:
        lay.scripted = dict(lay.scripted or {}, reposition=cfg_over)
    sim = Sim(cond["rand"])
    rng = np.random.default_rng(cond["seed"])
    rej = 0
    if mode == "nominal":
        sim.reset_lying(rng, joint_noise=cond["noise"], yaw=yaw)
    else:
        rej = place_random(sim, rng, yaw)
    q_start = sim.q()
    link = SimLink(sim, 150.0)
    GS.ScriptedRunner.traj = tr
    r = GS.ScriptedRunner(lay, None, link, live=True, handover=False, verbose=False,
                          reposition="on" if mode == "repo" else "off")
    out = {"mode": mode, "seed": seed, "k": k, "friction": round(cond["rand"].get("friction", 1.0), 2),
           "start_err_row0": round(float(np.abs(q_start - tr["q_ref"][0]).max()), 3), "rejected_configs": rej,
           "start_supine_deg": round(RP.supine_angle_deg(sim.d.qpos[3:7]), 1)}
    bad = r.precheck(link.latest(), 500.0, foreign_since=0)
    if bad:
        out.update(ok=False, outcome="precheck", why=bad)
        return out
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
    out.update(ok=ok, outcome="stood" if ok else (r.fault or r.phase), phase=r.phase, fault=r.fault, exit=code,
               done_t=None if r.done_t is None else round(r.done_t, 1), notes=sorted({n for _t, n in r.notes}))
    if mode == "repo":
        ph = np.asarray(r.log["phase"])
        i_rep = int(np.argmax(ph == G.PHASES.index("REPOSITION"))) if (ph == G.PHASES.index("REPOSITION")).any() else None
        i_pol = None
        if i_rep is not None:
            after = np.nonzero((ph == G.PHASES.index("POLICY")) & (np.arange(len(ph)) > i_rep))[0]
            i_pol = int(after[0]) if len(after) else None
        out["reposition_started"] = i_rep is not None
        if i_rep is not None and i_pol is not None:
            qs = np.asarray(r.log["q"])
            out["reposition_s"] = round(float(r.log["t"][i_pol] - r.log["t"][i_rep]), 1)
            out["end_err_row0"] = round(float(np.abs(qs[i_pol] - tr["q_ref"][0]).max()), 3)
            out["max_body_roll_deg"] = round(r.repo.max_roll_deg, 2)
            out["max_gyro"] = round(r.repo.max_gyro, 3)
            out["end_within_tol"] = bool(out["end_err_row0"] <= RP.RepositionCfg().tol_rad + 1e-9)
        else:
            out["end_within_tol"] = False
            out["abort"] = [m for _t, m in r.events if "REPOSITION" in m][-1:]
            out["max_body_roll_deg"] = None if r.repo is None else round(r.repo.max_roll_deg, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["repo", "norepo", "nominal"], required=True)
    ap.add_argument("--seeds", default="7,11")
    ap.add_argument("--n", type=int, default=100, help="trials per seed")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--cfg", default="", help="JSON overrides of the layout's scripted.reposition (RepositionCfg fields)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.loads(a.cfg) if a.cfg else {}
    jobs = []
    for s in (int(x) for x in a.seeds.split(",")):
        rng = np.random.default_rng(s)
        for k in range(a.n):
            c = sample_cond(rng)
            yaw = float(rng.uniform(-math.pi, math.pi))
            jobs.append((a.mode, s, k, c, yaw, cfg))
    t0 = time.time()
    res = []
    with Pool(a.workers) as p:
        for r in p.imap(trial, jobs, chunksize=1):
            res.append(r)
            print(f"{len(res)}/{len(jobs)} {time.time() - t0:.0f}s ok={r['ok']} {r.get('outcome')} err_end={r.get('end_err_row0')}", flush=True)
    json.dump({"mode": a.mode, "cfg": cfg, "trials": res}, open(a.out, "w"), indent=1, default=str)
    n = len(res)
    ok = sum(r["ok"] for r in res)
    print(f"SUMMARY mode {a.mode}: stood {ok}/{n}")
    if a.mode == "repo":
        w = sum(bool(r.get("end_within_tol")) for r in res)
        print(f"reposition ended within {RP.RepositionCfg().tol_rad} rad of row 0: {w}/{n}; aborted in REPOSITION: "
              f"{sum(1 for r in res if r.get('reposition_started') and 'end_err_row0' not in r)}")


if __name__ == "__main__":
    main()
