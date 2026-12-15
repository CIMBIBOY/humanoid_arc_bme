"""Build + evaluate full hands-free plans: structured sit-up (13 params) + K free tuck keys + v9 squat/rise tail."""
import numpy as np
from traj import sym_pose, to_vars
from hf_floor import gains
import hf_plan as HP
import hf_lib as H

LO_S = np.array([-3.0, 0.1, 0.0, -1.8, 0.1, 0.0, 0.12, -2.3, -0.3, 0.15, 0.0, 0.0, 1.0])
HI_S = np.array([-2.0, 0.9, 0.8, 0.0, 1.0, 1.4, 0.8, -1.0, 0.6, 2.0, 0.24, 1.2, 4.0])
LO_T = np.array([-2.5, -0.1, 0.0, -0.87, -0.24, -2.5, 0.0, -0.9, -0.6])
HI_T = np.array([-0.5, 0.5, 2.85, 0.5, 0.24, 2.0, 1.2, 1.9, 0.6])


def P(hip, knee, ank, waist, shp, shr, elb, wr=0.0):
    return sym_pose([hip, 0.0, knee, ank, waist, shp, shr, elb, wr])


def sit_keys(a, dt_key=0.1):
    sh0, shr0, el0, sh1, shr1, el1, dsw, hipT, dly, dhip, waist, knee, ag = a
    Gs = gains(arm=ag, leg=2.0)
    p0 = P(0.0, 0.0, 0.0, 0.0, sh0, shr0, el0)
    t0 = 1.2
    ts, th = t0 + dsw, t0 + dly
    A0, A1 = np.array([sh0, shr0, el0]), np.array([sh1, shr1, el1])
    keys = [(t0, p0, Gs)]
    tt = np.arange(t0 + dt_key, max(th + dhip, ts) + 0.001, dt_key)
    for t in tt:
        f = np.clip((t - t0) / dsw, 0, 1); f = 0.5 - 0.5 * np.cos(np.pi * f)
        ar = (1 - f) * A0 + f * A1
        h = np.clip((t - th) / dhip, 0, 1); h = 0.5 - 0.5 * np.cos(np.pi * h)
        keys.append((float(t), P(hipT * h, knee * h, -0.3 * knee * h, waist * h, ar[0], ar[1], ar[2]), Gs))
    return keys


def tail_keys(xt, t0, ag=2.0, leg=2.0):
    K = len(xt) // 10
    keys, t = [], t0
    G = gains(arm=ag, leg=leg)
    for k in range(K):
        t += xt[k * 10 + 9]
        keys.append((float(t), sym_pose(xt[k * 10:k * 10 + 9]), G))
    return keys


def full_keys(a, xt, t_final=1.2):
    ks = sit_keys(a)
    tl = tail_keys(xt, ks[-1][0])
    keys = [(t, q, g, "situp", False) for (t, q, g) in ks] + [(t, q, g, "tuck", False) for (t, q, g) in tl]
    t = keys[-1][0] + t_final
    gsq = HP.KP_SQ.copy()
    keys.append((float(t), HP.Q_SQ.copy(), gsq, "tuck", True))
    return keys


def make(a, xt, t_final=1.2):
    return HP.plan(full_keys(a, xt, t_final))
