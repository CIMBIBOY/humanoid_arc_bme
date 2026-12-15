"""getup_back_i2h = i2 + appended rows that end the stand on SONIC's own settled idle stance (swap/stance_sonic_idle.json, measured in Isaac 3-5 s after the gate),
so SONIC has nothing to move to after the hand-over.  i2 itself is not touched.
Rows (dt 0.02): BLEND_S (>= 1 s) smoothstep from i2's last q_ref to the target, then HOLD_S at the target, balancer on, gains kept at i2's stand gains.
Target q_ref = stance - d0 + adj : d0 = measured deflection q_meas - q_ref of i2 at the stand (deflection_i2.json 'used'), adj = optional per-joint correction
(--adj FILE.json {"adj": [29]}, from the measured pose at the gate of the previous build: adj += stance - q_gate).
Balancer reference (com_b / e_ref) of the appended rows: last row + (calibration(q_row) - calibration(q_last)) with swap/stance_fk.py (pure numpy MJCF kinematics, no MuJoCo).
usage: build_i2h.py [--blend 1.5] [--hold 1.0] [--adj F] [--name i2h]   -> traj/getup_back_NAME.npz, runner/layout_scripted_g1_back_NAME.yaml (sha pinned)"""
import argparse, hashlib, json, os, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
SC = HERE.parents[1]
sys.path.insert(0, str(SC)); sys.path.insert(0, str(HERE))
from player_core import load_traj, validate
import stance_fk
from build_i3 import s3, save

ap = argparse.ArgumentParser()
ap.add_argument("--blend", type=float, default=1.5)
ap.add_argument("--hold", type=float, default=1.0)
ap.add_argument("--adj", default="")
ap.add_argument("--name", default="i2h")
ap.add_argument("--de-x", type=float, default=0.0, help="extra balancer e_ref x shift (m) on the appended rows (empirical lean trim: i4a measured about 75 deg/m on the pelvis pitch)")
ap.add_argument("--no-fk", action="store_true", help="keep com_b / e_ref of the last row for all appended rows")
a = ap.parse_args()
assert a.blend >= 1.0
tr = load_traj(str(SC / "traj" / "getup_back_i2.npz"))
stance = np.array(json.load(open(HERE / "stance_sonic_idle.json"))["q"])
d0 = np.array(json.load(open(HERE / "deflection_i2.json"))["used"])[0]
adj = np.array(json.load(open(a.adj))["adj"]) if a.adj else np.zeros(29)
q_last = tr["q_ref"][-1]
q_tgt = stance - d0 + adj
nb, nh = int(round(a.blend / tr["dt"])), int(round(a.hold / tr["dt"]))
s = np.concatenate([s3(np.arange(1, nb + 1) / nb), np.ones(nh)])[:, None]
n = nb + nh
q_new = q_last + s * (q_tgt - q_last)
if a.no_fk:
    com_b, e_ref = np.tile(tr["com_b"][-1], (n, 1)), np.tile(tr["e_ref"][-1], (n, 1))
else:
    c0, e0 = stance_fk.stance_calib(q_last)
    cs = [stance_fk.stance_calib(q) for q in q_new]
    com_b = tr["com_b"][-1] + np.array([c - c0 for c, _ in cs])
    e_ref = tr["e_ref"][-1] + np.array([e - e0 for _, e in cs])
e_ref = e_ref + np.array([a.de_x, 0.0]) * s
app = {"q_ref": q_new, "kp": np.tile(tr["kp"][-1], (n, 1)), "kd": np.tile(tr["kd"][-1], (n, 1)), "bal": np.ones(n), "com_b": com_b, "e_ref": e_ref,
       "phase": np.full(n, tr["phase"][-1], dtype=tr["phase"].dtype), "tilt_lim": np.full(n, tr["tilt_lim"][-1])}
out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tr.items()}
for k, v in app.items():
    out[k] = np.concatenate([tr[k], v], axis=0)
out["T"] = tr["T"] + n
out["t_end"] = out["T"] * tr["dt"]
p = SC / "traj" / f"getup_back_{a.name}.npz"
sha = save(out, str(p))
probs = validate(load_traj(str(p)), kp_max=None)
np.set_printoptions(precision=3, suppress=True, linewidth=220)
print(a.name, "rows", out["T"], "t_end", out["t_end"], "problems", probs, "sha256", sha)
print("q_ref last i2 ", q_last); print("q_ref target  ", q_tgt); print("e_ref last->end", tr["e_ref"][-1], e_ref[-1], "com_b", tr["com_b"][-1], com_b[-1])
# layout: copy of the i2 layout with the sha / comment replaced
lay_src = SC.parent / "runner" / "layout_scripted_g1_back_i2.yaml"
txt = lay_src.read_text()
txt = re.sub(r"traj_sha256: [0-9a-f]{64}", f"traj_sha256: {sha}", txt)
txt = re.sub(r"(  # sha256 of scripted/traj/)getup_back_i2\.npz \(= ", r"\1getup_back_%s.npz (= i2 + %.1f s blend + %.1f s hold of the stand pose to SONIC's settled idle stance (swap/stance_sonic_idle.json), built by swap/build_i2h.py; i2 = " % (a.name, a.blend, a.hold), txt)
txt = txt.replace("# SCRIPTED get-up layout", f"# ({a.name}, 2026-12-14, swap smoothing) SCRIPTED get-up layout", 1)
(SC.parent / "runner" / f"layout_scripted_g1_back_{a.name}.yaml").write_text(txt)
