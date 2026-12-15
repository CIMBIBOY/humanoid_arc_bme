"""Stage H (getup_back_h1): Dex3-safe arm/waist edit knots on i2, scored with the safe-limit set (force, onset speed, speed vs torso, wrist torque, no hand-body force) in Isaac.  Derived from ig_cma_a.
Original doc: hands-free arm edit knots on top of the stage-S plan.  python ig_cma_a.py OUTDIR GENS "srv0,srv1" S_BEST.json [seeds comma list] [INITA.json]
Params: 4 arm channels (shoulder pitch, shoulder roll [mirrored], elbow, wrist pitch) x 9 knots, additive to the S plan. J = S trial score + W_H * (hand-floor + hand-self seconds from plan start+0.3 s, capped)."""
import sys, json, time, os, importlib
sys.argv_saved = list(sys.argv)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / "standup/scripted/night/isaac_getup"))
import numpy as np, cma
import plan_lib as P
from ig_client import EnvPool
OUT, GENS, SRV, SBEST = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4]
SEEDS = [int(s) for s in (sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] != "-" else range(1, 9))]
INITA = sys.argv[6] if len(sys.argv) > 6 else None
RUN = (__import__("os").environ["ARC_DATA_DIR"] + "/ig_runs/"); os.makedirs(OUT, exist_ok=True)
STOP_T = float(os.environ.get("STOP_T", "19.5")); W_H = float(os.environ.get("W_H", "1.0")); HCAP = 6.0
KN = (0.3, 0.8, 1.4, 2.0, 2.6, 3.2, 4.0, 5.2, 6.6, 8.0, 9.4)
JR = {0: (15, 22, 1.0), 1: (16, 23, -1.0), 2: (18, 25, 1.0), 3: (20, 27, 1.0), 4: (14, 14, 1.0)}   # 5th channel: waist pitch
NK = len(KN) - 2
LO1 = np.array([-0.7, -0.5, -0.8, -0.8, -0.12]); HI1 = np.array([0.7, 0.9, 0.8, 0.8, 0.12])
LO = np.tile(LO1, NK); HI = np.tile(HI1, NK)
os.environ.setdefault("X", "1")

# S plan builder (same as ig_cma_s2 without its argv parsing)
S_LO0 = np.array([1.30, 0.15, -1.7, 0.0, 1.3, 0.2, 0.0, -0.15, -0.5, -0.5, 1.0, 1.6, 2.1, -0.1, 0.2, 0.0])
S_KN = (2.0, 2.6, 3.2, 4.0, 5.2, 6.6, 8.0, 9.2)
S_JR = {0: ((0, 6), 1.0), 1: ((3, 9), 1.0), 2: ((14,), 1.0), 3: ((15, 22), 1.0), 4: ((18, 25), 1.0)}
S_NK = len(S_KN) - 2

def build_s(x):
    tr = P.v1_like(x[:15], waist_lean=x[15])
    X = np.asarray(x[16:]).reshape(S_NK, 5)
    t = P.PE.tvec(tr); q = np.asarray(tr["q_ref"], float).copy()
    for k, (js, sg) in S_JR.items():
        d = np.interp(t, np.array(S_KN), np.r_[0, X[:, k], 0])
        for j in js:
            q[:, j] += d
    tr["q_ref"] = np.clip(q, P.PC.JOINT_RANGE[:, 0] + 0.02, P.PC.JOINT_RANGE[:, 1] - 0.02)
    return tr

XS = np.array(json.load(open(SBEST))["x"])
S_BASE = P.load_plan(os.environ["SBASE_NPZ"]) if os.environ.get("SBASE_NPZ") else build_s(XS)
if os.environ.get("SBASE_NPZ"):
    S_BASE = {k: v for k, v in S_BASE.items()}

def build_tr(xa):
    return P.knot_edit(S_BASE, xa, KN=KN, JR=JR, nj=5)

def hand_t(t):
    return min(HCAP, float(t.get("hand_floor", {}).get("t", 0.0)) + float(t.get("hand_self", {}).get("t", 0.0)))

import math
FMAX = float(os.environ.get("FMAX", "140")); W_L = float(os.environ.get("W_L", "1.0"))

def lim_pen(t):
    """safe limits in sit-up + tuck: Dex3 floor force <= FMAX per hand (log above), hand-body force 0, wrist torque <= 0.8, floor onset <= 1 m/s, hand speed vs torso <= 2 m/s"""
    pen = 0.0
    for ph in ("situp", "tuck"):
        l = (t.get("lim") or {}).get(ph)
        if l is None:
            continue
        fd = max(l.get("F_floor_dex", [0, 0])); fb = max(max(l["F_hand_trunk"]), max(l["F_self"]))
        pen += 0.3 * math.log1p(fd / 20.0) + 2.0 * max(0.0, math.log(max(fd, 1.0) / FMAX)) + 2.0 * math.log1p(fb / 20.0)
        pen += 2.0 * max(0.0, l["tau_ratio_peak"][0] - 0.8) + 3.0 * max(0.0, l["dq_ratio_peak"][0] - 0.7)
        pen += 0.3 * max(0.0, max(l["hand_speed_rel_torso"]) - 2.0)
        ons = [o[3] for o in (t.get("onsets") or []) if o[0] == ph and o[1] == "floor"]
        pen += 1.0 * max(0.0, (max(ons) if ons else 0.0) - 1.0)
    return min(pen, 14.0)

def trial_score(t):
    tmx = t.get("tilt_max_2.5_9.5", 90.0); tmn = t.get("tilt_mean_2.5_9.5", 90.0)
    if t.get("verdict") not in ("stopped", None):
        return 10.0 + 0.05 * tmx + 0.03 * tmn + W_L * 14.0
    bad = (t.get("end_z", 0.0) < 0.55) or (t.get("end_tilt", 90.0) > 15.0) or t.get("retries", 0) > 0
    return (10.0 if bad else 0.0) + 0.02 * tmx + 0.01 * tmn + W_L * lim_pen(t) + 0.2 * W_H * hand_t(t)

def is_ok(t):
    return t.get("verdict") in ("stopped", None) and t.get("end_z", 0) >= 0.55 and t.get("end_tilt", 90) <= 15 and t.get("retries", 0) == 0

EP = EnvPool(); SRVD = [RUN + s for s in SRV]

def evaluate(xs, tag):
    by = {d: [] for d in SRVD}
    for i, x in enumerate(xs):
        p = f"{OUT}/{tag}_{i}.npz"; P.save(build_tr(x), p)
        for d in SRVD:
            by[d].append(dict(plan=p, layout="layout_scripted_g1_back_v1.yaml", seeds=SEEDS, pose="back", stop_t=STOP_T, hold=0.0))
    R = EP.run(by); out = []
    for i in range(len(xs)):
        sc, trs, bad = [], [], False
        for d in SRVD:
            r = R[d][i]
            if "error" in r:
                bad = True; break
            sc += [trial_score(t) for t in r["trials"]]; trs += r["trials"]
        if bad:
            print("ERR", flush=True); out.append((99.0, 0, 0.0, [])); continue
        sit = sum(is_ok(t) for t in trs)
        out.append((float(np.mean(sc)), sit, float(np.mean([hand_t(t) for t in trs])), trs))
    return out

if __name__ == "__main__":
    x0 = np.zeros(NK * 5)
    if INITA:
        x0 = np.array(json.load(open(INITA))["x"])
    (J0, s0, h0, _), = evaluate([x0], "base")
    print(f"base J {J0:.3f} stood {s0}/{2 * len(SEEDS)} hand s {h0:.2f}", flush=True)
    es = cma.CMAEvolutionStrategy((x0 - LO) / (HI - LO), 0.12, dict(popsize=int(os.environ.get("POP", "12")), bounds=[0, 1], seed=int(time.time()) % 1000, verbose=-9))
    best = (J0, x0, s0, h0)
    for g in range(GENS):
        X = es.ask(); xs = [LO + np.array(x) * (HI - LO) for x in X]
        R = evaluate(xs, f"g{g}"); F = [r[0] for r in R]; es.tell(X, F); i = int(np.argmin(F))
        if F[i] < best[0]: best = (F[i], xs[i], R[i][1], R[i][2])
        print(f"gen {g} min {F[i]:.3f} (stood {R[i][1]}, hand {R[i][2]:.2f}s) best {best[0]:.3f} (ok {best[2]} hand {best[3]:.2f}) {time.strftime('%H:%M:%S')}", flush=True)
        json.dump(dict(J=best[0], ok=best[2], hand=best[3], x=best[1].tolist(), seeds=SEEDS, sbest=SBEST), open(f"{OUT}/best.json", "w"))
