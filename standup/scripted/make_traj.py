"""Build the 50 Hz trajectory file from a keyframe spec module.

python make_traj.py --spec spec_v1 --out traj/getup_v1.npz [--ilc N]

A spec module defines KEYS = [(t_end, q29, gain29, phase_name, balance_on), ...] and BAL (Balancer gains).
--ilc N: N passes of feed-forward learning on the nominal model: q_ref += ALPHA * (q_ref - q_measured), smoothed, only on
the joints/rows listed by the spec (ILC_MASK(row_phase) -> bool[29]); the offsets are stored inside q_ref.
"""
import argparse
import importlib
import json

import numpy as np

from gsim import Sim, KP0, KD0, stance_calib
from traj import target_at


def build(spec):
    keys = [(t, q, g) for (t, q, g, _, _) in spec.KEYS]
    names = []
    for k in spec.KEYS:
        if k[3] not in names:
            names.append(k[3])
    T = int(round(spec.KEYS[-1][0] / 0.02))
    q_ref = np.zeros((T, 29))
    gain = np.zeros((T, 29))
    bal = np.zeros(T)
    phase = np.zeros(T, int)
    q_start = spec.KEYS[0][1] if getattr(spec, "Q_LIE", None) is None else spec.Q_LIE
    for i in range(T):
        t = (i + 1) * 0.02  # row i is the target sent at t = i*dt, reached by the blend at (i+1)*dt
        q, g = target_at(keys, t, q_start)
        q_ref[i], gain[i] = q, g
        seg = next(k for k in range(len(spec.KEYS)) if t <= spec.KEYS[k][0] + 1e-9) if t <= spec.KEYS[-1][0] + 1e-9 else len(spec.KEYS) - 1
        phase[i] = names.index(spec.KEYS[seg][3])
        bal[i] = 1.0 if spec.KEYS[seg][4] else 0.0
    return q_ref, smooth_gain(gain), bal, phase, names


GAIN_RATE = 1.0 / 15  # max change of the kp multiplier per 20 ms row (x1 -> x2 takes 0.3 s)


def smooth_gain(g, r=GAIN_RATE):
    """Remove gain steps: ramps that rise BEFORE a step up and fall AFTER a step down (never below the plan)."""
    f, b = g.copy(), g.copy()
    for i in range(1, len(g)):
        f[i] = np.maximum(f[i], f[i - 1] - r)
    for i in range(len(g) - 2, -1, -1):
        b[i] = np.maximum(b[i], b[i + 1] - r)
    return np.maximum(f, b)


def write(path, spec, q_ref, gain, bal, phase, names, tilt_lim=None, extra=None, ff=False):
    sim = Sim()
    com_b = np.zeros((len(q_ref), 3))
    e_ref = np.zeros((len(q_ref), 2))
    for i in range(len(q_ref)):
        if bal[i] > 0 or i == len(q_ref) - 1:
            com_b[i], e_ref[i] = stance_calib(sim, q_ref[i])  # calibration from the planned pose (before feed-forward)
    B = spec.BAL
    if ff:
        import static_ff
        O, info = static_ff.compute(q_ref, gain, bal, B)
        print(json.dumps({"static_ff": info}))
        q_ref = q_ref + O
    # the player clips every target to [LO, HI] (range - 0.02 rad) anyway; store the clipped plan so the file passes
    # the runner's range check (knee keys + feed-forward reached 3.77 rad > 2.88 limit in the deep crouch, v5/v6)
    from player_core import LO, HI
    q_ref = np.clip(q_ref, LO, HI)
    np.savez(path, q_ref=q_ref, kp=KP0 * gain, kd=KD0 * np.sqrt(gain), bal=bal, com_b=com_b, e_ref=e_ref, phase=phase,
             phase_names=np.array(names), tilt_lim=np.full(len(q_ref), 180.0) if tilt_lim is None else tilt_lim,
             dt=0.02, kx=B["kx"], kv=B["kv"], ky=B["ky"], kvy=B["kvy"], max_shift=B.get("max_shift", 0.5),
             hip_k=B.get("hip_k", 0.0), retry_row=getattr(spec, "RETRY_ROW", -1), retry_max=getattr(spec, "RETRY_MAX", 0),
             **({"retry_kp_scale": np.minimum(np.asarray(spec.RETRY_KP_SCALE, float),   # escalated kp stays <= 3.95 x SONIC kp
                                              3.95 * KP0 / np.maximum((KP0 * gain)[phase == names.index("tuck")].max(0), 1e-6)),
                 "retry_phase": names.index("tuck")}
                if getattr(spec, "RETRY_KP_SCALE", None) is not None else {}),
             **(extra or {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ff", action="store_true", help="quasi-static feed-forward on stance rows (static_ff.py)")
    a = ap.parse_args()
    spec = importlib.import_module(a.spec)
    q_ref, gain, bal, phase, names = build(spec)
    write(a.out, spec, q_ref, gain, bal, phase, names, ff=a.ff)
    print(json.dumps({"rows": len(q_ref), "seconds": len(q_ref) * 0.02, "phases": names}))


if __name__ == "__main__":
    main()


class _Spec:
    pass


def traj_dict(keys5, bal, q_lie, tilt_lim=None, sim=None, ff=False):
    """In-memory trajectory (same content as the npz) from [(t_end, q, gain, phase, balance_on), ...]."""
    sp = _Spec()
    sp.KEYS, sp.BAL, sp.Q_LIE = keys5, bal, q_lie
    q_ref, gain, balf, phase, names = build(sp)
    sim = sim or Sim()
    com_b = np.zeros((len(q_ref), 3))
    e_ref = np.zeros((len(q_ref), 2))
    for i in range(len(q_ref)):
        if balf[i] > 0 or i == len(q_ref) - 1:
            com_b[i], e_ref[i] = stance_calib(sim, q_ref[i])
    T = len(q_ref)
    if ff:
        import static_ff
        q_ref = q_ref + static_ff.compute(q_ref, gain, balf, bal)[0]
    return {"q_ref": q_ref, "kp": KP0 * gain, "kd": KD0 * np.sqrt(gain), "bal": balf, "com_b": com_b, "e_ref": e_ref,
            "phase": phase, "phase_names": names, "tilt_lim": np.full(T, 180.0) if tilt_lim is None else tilt_lim,
            "dt": 0.02, "T": T, "t_end": T * 0.02, "kx": bal["kx"], "kv": bal["kv"], "ky": bal["ky"], "kvy": bal["kvy"],
            "max_shift": bal.get("max_shift", 0.5), "hip_k": bal.get("hip_k", 0.0)}
