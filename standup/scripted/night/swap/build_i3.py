"""Build the swap-smoothing get-up plans from getup_back_i2.npz (i2 itself is not touched): only rows are APPENDED (after the stand rows).
  i3   final segment of SEG_S s: the MEASURED pose -> SONIC default_angles (smoothstep), kp/kd -> the SONIC deploy gains (smoothstep), balancer on,
       q_ref = qt - dc*kp0/kp - off (load-preserving: the torque kp*(q_cmd - q_meas) measured at the i2 hold, deflection_i2.json, is kept; off = balancer's steady offset),
       then the plan holds the last row (player holds the last row after the end; DONE needs the PROTOCOL gate to hold 0.5 s).
  i3b  same pose move, gains kept at i2's stand gains (what the task spelled out literally).
  i3c  same pose move and gains as i3, but ends on a LONGER segment (4 s) -- tests slower blending.
com_b / e_ref: unchanged (the plan's last row already carries the calibration of SONIC's default stance).   usage: build_i3.py [--seg 2.5] [--out-prefix DIR]  (writes traj/getup_back_i3*.npz, prints sha256)
"""
import argparse, hashlib, os, sys
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
from pathlib import Path
import numpy as np
SC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SC)); sys.path.insert(0, str(SC.parent.parent))
from player_core import load_traj, validate
import json
sys.path.insert(0, str(SC.parent / "runner"))
from gate_spec import SONIC_DEFAULT
import yaml
_U = np.array(json.load(open(Path(__file__).resolve().parent / 'deflection_i2.json'))['used'])   # rows: q-q_ref, q-q_cmd, q_cmd-q_ref
D0 = _U

LAY = yaml.safe_load(open(SC.parent / "runner" / "layout_scripted_g1_back_i2.yaml"))
KP_S, KD_S = np.array(LAY["kp"], float), np.array(LAY["kd"], float)       # SONIC deploy gains (policy_parameters.hpp)


def s3(f):
    f = np.clip(f, 0.0, 1.0)
    return 3 * f * f - 2 * f ** 3


def build(tr, seg_s, gains, d0):
    """Load-preserving blend. d0 = measured deflection q_meas - q_ref_last at the i2 hold. Row r: the measured pose target qt moves from the held pose
    (q_ref_last + d0) to SONIC's default (smoothstep s); the command is q_ref = qt - d0 * kp0 / kp(r), so kp(r) * (q_ref - q_meas) = the load
    torque kp0 * (q_ref_last - q_meas0) stays what it was: no force step when the gains fall to SONIC's (gains=True) or stay (gains=False)."""
    n = int(round(seg_s / tr["dt"]))
    T = tr["T"]
    s = s3(np.arange(1, n + 1) / n)[:, None]
    q0, kp0, kd0 = tr["q_ref"][-1], tr["kp"][-1], tr["kd"][-1]
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tr.items()}
    qm0 = q0 + d0[0]
    d_cmd, off = d0[1], d0[2]                  # q_meas - q_cmd (torque = -kp * d_cmd) and the balancer's steady offset q_cmd - q_ref
    qt = qm0 + s * (SONIC_DEFAULT - qm0)
    if gains:
        kp_new, kd_new = kp0 + s * (KP_S - kp0), kd0 + s * (KD_S - kd0)
    else:
        kp_new, kd_new = np.tile(kp0, (n, 1)), np.tile(kd0, (n, 1))
    q_new = qt - d_cmd * kp0 / kp_new - off   # total command (ref + balancer offset) keeps the torque kp*(cmd - q_meas)
    # balancer reference: the plan's stored com_b / e_ref are the calibration of SONIC's default stance (stance_calib(default) = last row), keep them
    app = {"q_ref": q_new, "kp": kp_new, "kd": kd_new, "bal": np.ones(n), "com_b": np.tile(tr["com_b"][-1], (n, 1)), "e_ref": np.tile(tr["e_ref"][-1], (n, 1)),
           "phase": np.full(n, tr["phase"][-1], dtype=tr["phase"].dtype), "tilt_lim": np.full(n, tr["tilt_lim"][-1])}
    for k, v in app.items():
        out[k] = np.concatenate([tr[k], v], axis=0)
    out["T"] = T + n
    out["t_end"] = out["T"] * tr["dt"]
    return out


def save(tr, path):
    d = {k: v for k, v in tr.items() if k not in ("T", "t_end")}
    d["phase_names"] = np.array(tr["phase_names"])
    np.savez(path, **d)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__" and "--lean" not in sys.argv:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", type=float, default=2.5)
    ap.add_argument("--seg-c", type=float, default=4.0)
    a = ap.parse_args()
    tr = load_traj(str(SC / "traj" / "getup_back_i2.npz"))
    for name, seg, gains in (("i3", a.seg, True), ("i3b", a.seg, False), ("i3c", a.seg_c, True)):
        t = build(tr, seg, gains, D0)
        p = str(SC / "traj" / f"getup_back_{name}.npz")
        sha = save(t, p)
        pr = validate(load_traj(p), kp_max=None)
        print(name, "rows", t["T"], "t_end", t["t_end"], "problems", pr, "sha256", sha)
        print("  q_ref last", np.round(t["q_ref"][-1][[0, 3, 4, 14, 15, 18]], 3), "kp last", np.round(t["kp"][-1][[0, 3, 4, 12, 15]], 1), "e_ref", t["e_ref"][-1])


# ---- i4: lean trim only. Rows appended with q_ref / kp / kd of the last i2 row held constant; the balancer reference e_ref moves by `de` (m, x) with a
# smoothstep over `seg` s, so the standing pose settles at a different pelvis pitch before the gate (i2 settles at +2.1 deg forward; the 12-11 plan that
# swapped calmly stood at -0.1 deg). Nothing else changes.
def build_lean(tr, seg_s, de):
    n = int(round(seg_s / tr["dt"]))
    s = s3(np.arange(1, n + 1) / n)[:, None]
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tr.items()}
    er = tr["e_ref"][-1] + s * np.array([de, 0.0])
    app = {"q_ref": np.tile(tr["q_ref"][-1], (n, 1)), "kp": np.tile(tr["kp"][-1], (n, 1)), "kd": np.tile(tr["kd"][-1], (n, 1)), "bal": np.ones(n),
           "com_b": np.tile(tr["com_b"][-1], (n, 1)), "e_ref": er, "phase": np.full(n, tr["phase"][-1], dtype=tr["phase"].dtype),
           "tilt_lim": np.full(n, tr["tilt_lim"][-1])}
    for k, v in app.items():
        out[k] = np.concatenate([tr[k], v], axis=0)
    out["T"] = tr["T"] + n
    out["t_end"] = out["T"] * tr["dt"]
    return out


def main_lean(seg=2.0, des=(("i4a", -0.02), ("i4b", -0.04))):
    tr = load_traj(str(SC / "traj" / "getup_back_i2.npz"))
    for name, de in des:
        t = build_lean(tr, seg, de)
        p = str(SC / "traj" / f"getup_back_{name}.npz")
        sha = save(t, p)
        print(name, "rows", t["T"], "de", de, "problems", validate(load_traj(p)), "sha256", sha)


if __name__ == "__main__" and "--lean" in sys.argv:
    main_lean()
