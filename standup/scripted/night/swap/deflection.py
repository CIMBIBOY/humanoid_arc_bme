"""Measured joint deflection d0 = q_meas - q_ref_last of getup_back_i2 in the last 0.5 s before the gate (what gravity / contacts do to the
holding pose at the i2 stand gains), from runner logs (Isaac swap runs of i2 and the robot run 2026-12-14).  Writes deflection_i2.json."""
import glob, json, os, sys
import numpy as np
T = str(__import__("pathlib").Path(__file__).resolve().parents[4] / "standup")
tr = np.load(f"{T}/scripted/traj/getup_back_i2.npz")
qlast = tr["q_ref"][-1]


def defl(f):
    d = np.load(f, allow_pickle=True)
    ph = json.loads(str(d["meta"]))["phases"]
    g = int(np.where(d["phase"] == ph.index("GATE_OPEN"))[0][0])
    sl = slice(g - 25, g)
    return np.stack([(d["q"][sl] - qlast).mean(0), (d["q"][sl] - d["q_cmd"][sl]).mean(0), (d["q_cmd"][sl] - qlast).mean(0)])   # q-q_ref, q-q_cmd, q_cmd-q_ref (balancer offset)


iso = [defl(f) for n in ("s_i2_r05", "s_i2_r10", "s_i2_r15", "s_i2_r20") for f in sorted(glob.glob(f"{os.environ['ARC_DATA_DIR']}/swap_runs/{n}/result_runner_k?.npz"))]
real = defl(f"{T}/robot_logs/2026-12-14/getup_run_20261214_195728.npz")
iso_m = np.mean(iso, 0)
used = 0.5 * iso_m + 0.5 * real
out = {"rows": ["q_meas - q_ref_last", "q_meas - q_cmd (torque = -kp*this)", "q_cmd - q_ref_last (balancer offset)"], "isaac_mean": iso_m.tolist(), "isaac_std": np.std(iso, 0).tolist(), "real": real.tolist(),
       "n_isaac": len(iso), "used": used.tolist()}
json.dump(out, open(f"{T}/scripted/night/swap/deflection_i2.json", "w"), indent=1)
np.set_printoptions(precision=3, suppress=True, linewidth=200)
print("isaac", iso_m); print("real ", real); print("used ", used)
