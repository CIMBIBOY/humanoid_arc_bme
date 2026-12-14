"""Same-side arm-link vs leg-link hull distances (mm, negative = overlap) over time, for real logs and a plan (joint space).
Usage: py.sh al_geom.py out.json [--plan NAME ...]  (logs fixed below). One Isaac instance."""
import sys, json, os
sys.path.insert(0, "/home/satiadmin/isaacsim/wt_night_front/standup/scripted/night/reftest")
out_f = sys.argv[1]; extra = sys.argv[2:]
sys.argv = ["reftest.py", "--synth", "none"]
import reftest as R
np = R.np
SP = "/media/satiadmin/data0/claude-tmp/claude-1000/s/389762750235/scratchpad/"
LOGS = {} if os.environ.get("AL_NOLOGS") else {"good225516": SP + "getup_run_20261214_225516.npz", "fell230217": SP + "getup_run_20261214_230217.npz", "fell230719": SP + "getup_run_20261214_230719.npz",
        "goodi2_195728": str(R.STANDUP / "robot_logs/2026-12-14/getup_run_20261214_195728.npz")}
ARM = ["shoulder_yaw_link", "elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link", "hand"]
LEG = ["hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link", "ankle_pitch_link", "ankle_roll_link"]


def parts_of(c, side, kind):
    out = []
    for bn, ids in c.by_body.items():
        if not bn.startswith(side + "_"):
            continue
        if kind == "hand" and ("hand" in bn or "thumb" in bn or "index" in bn or "middle" in bn or "palm" in bn):
            out += ids
        elif bn == side + "_" + kind:
            out += ids
    return out


def tick(c, q):
    tf, _ = R.set_pose(c, q, c.hand_default["left"], c.hand_default["right"], [0, 0, 0.8], [1.0, 0, 0, 0])
    T = R.Tick(c, tf); o = {}
    for s in ("left", "right"):
        for a in ARM:
            A = c.pa[(s, a)]
            for l in LEG:
                B = c.pl[(s, l)]
                if A and B:
                    o[f"{s}:{a}|{l}"] = R.min_dist(c, T, A, B)[0] * 1000
    return o


def main():
    c = R.build_ctx(); R.prepare(c)
    c.pa = {(s, a): parts_of(c, s, a) for s in ("left", "right") for a in ARM}
    c.pl = {(s, l): parts_of(c, s, l) for s in ("left", "right") for l in LEG}
    print("missing", [k for k, v in {**c.pa, **c.pl}.items() if not v], flush=True)
    res = {}
    for name, p in LOGS.items():
        L = np.load(p, allow_pickle=True); meta = json.loads(str(L["meta"]))
        pol = np.where(np.array(meta["phases"])[L["phase"].astype(int)] == "POLICY")[0]
        t = L["t"][pol] - L["t"][pol[0]]
        sel = np.where((t >= 8.5) & (t <= 11.0))[0][::2]
        rows = []
        for k in sel:
            rows.append(dict(t=float(t[k]), **tick(c, L["q"][pol[k]].astype(float))))
        res[name] = rows; print(name, len(rows), flush=True)
    for nm in extra:
        q = np.load(R.STANDUP / f"scripted/traj/{nm}.npz", allow_pickle=True)["q_ref"].astype(float)
        rows = []
        for r in range(420, min(620, len(q)), 2):
            rows.append(dict(t=r * 0.02, row=r, **tick(c, q[r])))
        res["plan_" + nm] = rows; print(nm, len(rows), flush=True)
    json.dump(res, open(out_f, "w"))
    return 0


if __name__ == "__main__":
    rc = 2
    try:
        rc = main()
    finally:
        sys.stdout.flush()
    os._exit(rc)
