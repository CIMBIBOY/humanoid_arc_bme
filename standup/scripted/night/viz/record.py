"""Record MuJoCo get-up / fall / trip-loop runs as qpos clips (50 Hz) for the Isaac replay (isaac_replay.py).

usage: python record.py [clip ...] [--out DIR] [--procs N]      (no clip = all)
clips: back_getup_seed101  front_getup_P2  fall_forward  fall_backward  trip_loop

The runs go through the existing eval code paths unchanged (hf_lib.run, hf_front.run_plan, fg_sim.run_episode with the
FallGuard, trip/loop.py Episode); only the per-tick step function is wrapped to copy d.qpos after every 20 ms control tick.
Each clip = <out>/<name>.npz with
  qpos        (T, nq)  MuJoCo qpos: [0:3] base position, [3:7] base quaternion (w,x,y,z), then the hinge joints in model order
  joint_names (njnt,)  MuJoCo joint names in qpos order (the free joint 'floating_base_joint' first, 7 qpos; the others 1 qpos each)
  dt, label, hand_floor (T,) bool, hand_self (T,) bool   (hand / wrist link contact with the floor / with another robot geom in that tick)
  events      (T,) str  optional phase markers ('' = none)
Env as the harness: GR00T_WBC_DIR GSIM_SELFCOL=1 OMP/OPENBLAS/MKL_NUM_THREADS=1.
"""
import os
import sys
import json
import argparse
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("GSIM_SELFCOL", "1")
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
os.environ.setdefault("MUJOCO_GL", "egl")
HERE = Path(__file__).resolve().parent
SCR = HERE.parents[1]                      # standup/scripted
for p in (SCR, HERE.parent / "trip", HERE.parent / "fall", HERE.parent / "front"):
    sys.path.insert(0, str(p))
import numpy as np  # noqa: E402
import mujoco  # noqa: E402

DT = 0.02
CLIPS = ["back_getup_seed101", "front_getup_P2", "fall_forward", "fall_backward", "trip_loop"]


class Rec:
    def __init__(self):
        self.q, self.hf, self.hs, self.ev = [], [], [], []
        self.pending_ev = ""

    def add(self, sim, hf=False, hs=False):
        self.q.append(sim.d.qpos.copy())
        self.hf.append(bool(hf)); self.hs.append(bool(hs))
        self.ev.append(self.pending_ev); self.pending_ev = ""
        self.m = sim.m

    def save(self, path, label, t0=0, t1=None):
        m = self.m
        names = np.array([m.joint(i).name for i in range(m.njnt)])
        sl = slice(t0, t1)
        q = np.array(self.q)[sl]
        np.savez(path, qpos=q, joint_names=names, dt=DT, label=label, hand_floor=np.array(self.hf)[sl],
                 hand_self=np.array(self.hs)[sl], events=np.array(self.ev)[sl])
        print("saved %s  %d frames = %.1f s  hand_floor %d  hand_self %d  (%s)" % (path, len(q), len(q) * DT, np.sum(np.array(self.hf)[sl]),
                                                                                  np.sum(np.array(self.hs)[sl]), label), flush=True)


def wrap_step_mon(rec):
    """hf_lib.step_mon(sim, tgt, gain, dgain, mon) = one 20 ms tick; hf_lib.run and hf_front.run_plan both call it as H.step_mon / global."""
    import hf_lib as H
    orig = H.step_mon

    def step_mon(sim, tgt, gain, dgain, mon):
        if not rec.q:
            rec.add(sim)
        f0, s0 = mon.t_floor, mon.t_self
        orig(sim, tgt, gain, dgain, mon)
        rec.add(sim, mon.t_floor > f0, mon.t_self > s0)
    H.step_mon = step_mon


def clip_back(out, seed=101, idx=0, plan="getup_back_v3"):
    import hf_lib as H
    from player_core import load_traj
    rec = Rec()
    wrap_step_mon(rec)
    tr = load_traj(str(SCR / "traj" / (plan + ".npz")))
    cs = H.conditions(seed, idx + 1, cal=True)
    c, yaw = cs[idx]
    r = H.run(tr, c, yaw, hold=3.0)
    print("back_getup: ok %s gate %s t_floor %.2f t_self %.2f z_end %.2f" % (r["ok"], r["gate_ok"], r["t_floor"], r["t_self"], r["z_end"]), flush=True)
    rec.save(out / "back_getup_seed101.npz", "back get-up (%s) supine start, seed %d cond %d, stood=%s" % (plan, seed, idx, r["ok"]))
    return r["ok"]


def clip_front(out, seed=101, i=0, plan="getup_front_v3b"):
    import hf_front as F
    from player_core import load_traj
    rec = Rec()
    wrap_step_mon(rec)
    tr = load_traj(str(SCR / "traj" / (plan + ".npz")))
    N1 = int(tr["retry_restart_row"]) if "retry_restart_row" in tr else 353
    c, yaw = F.conds(seed, i + 1)[i]
    r = F.run_plan(tr, c, yaw, hold=2.0, split_tick=N1, dy=0.015 * (1 if i % 2 == 0 else -1), kpL=0.9)       # set P2 of night/front/eval_v1b.py
    print("front_getup: stood %s fall %s tf_roll %.2f ts_roll %.2f tf_back %.2f ts_back %.2f" % (r["stood"], r["fall"], r["tf_roll"], r["ts_roll"], r["tf_back"], r["ts_back"]), flush=True)
    if len(rec.ev) > N1 + 11:
        rec.ev[N1 + 11] = "back get-up part"
    rec.save(out / "front_getup_P2.npz", "front get-up (%s) prone start, P2 cond %d: roll then back get-up, stood=%s" % (plan, i, r["stood"]))
    return r["stood"]


def clip_fall(out, kind, item_i=None, spec_name="final_spec_v3.json", t_push=2.0, T_after=9.0):
    """kind fwd|back: push item from sets.json (D0/D1/D2) whose direction class matches, guard = FallGuard(final spec), as fg_eval.one()."""
    cwd = os.getcwd()
    os.chdir(HERE.parent / "fall")
    try:
        import fg_eval as FE
        import fg_sim as FS
    finally:
        os.chdir(cwd)
    rec = Rec()
    orig = FS.Rig.step

    def step(self, tgt, kp, kd):
        if not rec.q:
            rec.add(self.sim)
        f0, s0 = self.mon.t_floor, self.mon.t_self
        orig(self, tgt, kp, kd)
        rec.add(self.sim, self.mon.t_floor > f0, self.mon.t_self > s0)
    FS.Rig.step = step
    spec = json.load(open(HERE.parent / "fall" / spec_name))
    cands = [(s, it) for s in ("D0", "D1", "D2") for it in FE.SETS[s]]
    sel = [(s, it) for s, it in cands if FE.cls_of(it["ang"]) == ("fwd" if kind == "fwd" else "back")]
    best = None
    for s, it in sel[:200] if item_i is None else [sel[item_i]]:
        rec.q, rec.hf, rec.hs, rec.ev = [], [], [], []
        g = FE.make_guard(spec)
        r = FS.run_episode(FE.cond_of(it), push=(it["J"] / it["dur"], it["dur"], FS.math.radians(it["ang"])), guard=g, T_after=T_after,
                           t_push=t_push, body=it.get("body", 0))
        good = r["fell"] and r["hand_ok"] and g.state not in ("armed",) and r["end_pose"] == ("prone" if kind == "fwd" else "supine")
        print("  %s item %d ang %.0f J %.1f: fell %s end %s hand_ok %s fire %s -> %s" % (s, it["i"], it["ang"], it["J"], r["fell"], r["end_pose"], r["hand_ok"], r["t_fire"], "GOOD" if good else "-"), flush=True)
        if good or item_i is not None:
            best = (s, it, r, [x.copy() for x in rec.q], list(rec.hf), list(rec.hs))
            break
    if best is None:
        raise RuntimeError("no suitable fall found for " + kind)
    s, it, r, _, _, _ = best
    name = "fall_forward" if kind == "fwd" else "fall_backward"
    k = int(round((t_push - 0.5) / DT))
    rec.ev[k + 25] = "push"
    rec.save(out / (name + ".npz"), "%s: push %s item %d (ang %.0f, J %.1f N*s) with the fall guard (%s), ends %s, hands clean=%s" % (name, s, it["i"], it["ang"], it["J"], spec_name, r["end_pose"], r["hand_ok"]))


def clip_trip(out, ep_seed=None, chunk_s=60.0, cycles=3, spec_name="final_spec_v3.json", search=12, seed=11):
    """One episode of night/trip/loop.py (stand -> disturbance -> fall (fall guard) -> get-up, repeated); World.tick wrapped to record."""
    import hf_lib as H
    import loop as L
    import ctl  # noqa: F401
    os.environ["FG_SPEC"] = str(HERE.parent / "fall" / spec_name)
    args = L.get_args(["--back", str(SCR / "traj/getup_back_v3.npz"), "--front", str(SCR / "traj/getup_front_v3b.npz"),
                       "--reflex", str(HERE.parent / "fall" / "fg_reflex.py"), "--cycles", str(cycles), "--floor", "fric", "--selfcol",
                       "--no-counterfactual", "--max-assists", "0", "--push-j", "10", "30", "--mix", "push:0.6,trip_box:0.2,trip_snag:0.2"])
    plans = {"back": L.load_plan(args.back), "front": L.load_plan(args.front)}
    rec = Rec()
    orig = L.World.tick

    def tick(self, q_tgt, kp, kd, mons=(), imp_thresh=20.0):
        if not rec.q:
            rec.add(self.sim)
        f0 = [(m.t_floor, m.t_self) for m in mons]
        orig(self, q_tgt, kp, kd, mons, imp_thresh)
        rec.add(self.sim, any(m.t_floor > a for m, (a, b) in zip(mons, f0)), any(m.t_self > b for m, (a, b) in zip(mons, f0)))
    L.World.tick = tick
    orig_dist, orig_rec = L.Episode._disturb, L.Episode.recover

    def dist(self, kind):
        rec.pending_ev = "disturbance: " + kind
        n0 = len(rec.q)
        ev = orig_dist(self, kind)
        rec.ev[n0] = "disturbance: %s%s" % (kind, " -> FALL (%s)" % ev.get("pose") if ev.get("fell") else " (no fall)")
        return ev
    L.Episode._disturb = dist

    def recover(self, ev):
        n0 = len(rec.q)
        ok = orig_rec(self, ev)
        if n0 < len(rec.ev):
            rec.ev[n0] = "get-up %s" % ("ok" if ok else "FAILED")
        return ok
    L.Episode.recover = recover
    conds = H.conditions(seed, max(search, 1), cal=True)
    tries = range(search) if ep_seed is None else [ep_seed]
    for i in tries:
        rec.q, rec.hf, rec.hs, rec.ev = [], [], [], []
        c, yaw = conds[i]
        ep = L.Episode(c, yaw, seed * 1000 + i, plans, args)
        res = ep.run()
        evs = [e for e in res["events"] if e.get("kind") != "assisted_reset"]
        nfall = sum(1 for e in evs if e.get("fell"))
        nrec = sum(1 for e in evs if e.get("fell") and e.get("recovered"))
        print("  trip ep %d: %d frames (%.0f s) falls %d recovered %d initial_ok %s" % (i, len(rec.q), len(rec.q) * DT, nfall, nrec, res["initial_ok"]), flush=True)
        if ep_seed is None and not (res["initial_ok"] and nrec >= 2):
            continue
        # window: 1 s before the first disturbance, chunk_s long
        d0 = next(k for k, e in enumerate(rec.ev) if e.startswith("disturbance"))
        t0 = max(0, d0 - 50)
        t1 = min(len(rec.q), t0 + int(chunk_s / DT))
        rec.save(out / "trip_loop.npz", "trip loop: stand -> push/trip -> fall guard -> get-up, repeated (episode %d, seed %d, %d falls, %d recovered)" % (i, seed, nfall, nrec), t0, t1)
        return True
    return False


def run_clip(a):
    name, out = a
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        if name == "back_getup_seed101":
            clip_back(out)
        elif name == "front_getup_P2":
            clip_front(out)
        elif name == "fall_forward":
            clip_fall(out, "fwd")
        elif name == "fall_backward":
            clip_fall(out, "back")
        elif name == "trip_loop":
            clip_trip(out)
        else:
            raise ValueError(name)
        return name, "ok"
    except Exception:
        import traceback
        traceback.print_exc()
        return name, "FAILED"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*", default=CLIPS)
    ap.add_argument("--out", default=str(HERE / "clips"))
    ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args()
    if len(a.clips) == 1 or a.procs <= 1:
        res = [run_clip((c, a.out)) for c in a.clips]
    else:
        from multiprocessing import Pool
        with Pool(min(a.procs, len(a.clips))) as p:
            res = p.map(run_clip, [(c, a.out) for c in a.clips], chunksize=1)
    print(res)
