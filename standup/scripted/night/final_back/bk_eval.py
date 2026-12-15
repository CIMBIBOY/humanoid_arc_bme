"""Joint-space + log-counterfactual hand-hip / hand-hand clearance of candidate plans (one Isaac instance).
The log counterfactual = the real 2026-12-14 run's measured joints with the candidate's arm edit (cand - i2) added on top.
Usage: py.sh bk_eval.py out.json cand1.npz [cand2.npz ...]     (i2 itself is always evaluated first)"""
import sys, json, os
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / "standup/scripted/night/reftest"))
out_f, cands = sys.argv[1], sys.argv[2:]
sys.argv = ["reftest.py", "--synth", "none"]
import reftest as R
np = R.np
STRIDE = 2


def clear(c, q):
    tf, _ = R.set_pose(c, q, c.hand_default["left"], c.hand_default["right"], [0, 0, 0.8], [1.0, 0, 0, 0])
    o = R.eval_tick(c, tf)
    return min(o["hip_left"][0], o["hip_right"][0]) * 1000, min(o["hand_left"][0], o["hand_right"][0]) * 1000


def main():
    c = R.build_ctx(); R.prepare(c)
    i2 = np.load(R.STANDUP / "scripted/traj/getup_back_i2.npz", allow_pickle=True)["q_ref"].astype(float)
    L = np.load(R.STANDUP / "robot_logs/2026-12-14/getup_run_20261214_195728.npz", allow_pickle=True)
    qlog = L["q"][np.where(L["phase"] == 2)[0]].astype(float)
    rows = np.arange(0, len(i2), STRIDE)
    res = {}
    for path in ["i2"] + cands:
        q = i2 if path == "i2" else np.load(path, allow_pickle=True)["q_ref"].astype(float)
        dq = q - i2
        e = {"rows": rows.tolist()}
        for src, base in (("plan", i2 if path == "i2" else q), ("log", qlog)):
            h, hh = [], []
            for r in rows:
                rr = min(r, len(base) - 1)
                a, b = clear(c, base[rr] + (dq[r] if src == "log" else 0 * dq[r]))
                h.append(a); hh.append(b)
            e[src] = {"hip": h, "hand": hh}
            print(path, src, "hip min %.1f at t=%.2f  hand min %.1f at t=%.2f" % (min(h), rows[int(np.argmin(h))] * 0.02, min(hh), rows[int(np.argmin(hh))] * 0.02), flush=True)
        res[path] = e
    json.dump(res, open(out_f, "w"))
    return 0


if __name__ == "__main__":
    rc = 2
    try:
        rc = main()
    finally:
        sys.stdout.flush()
    os._exit(rc)
