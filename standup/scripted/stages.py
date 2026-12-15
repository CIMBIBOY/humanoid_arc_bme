import os
"""Stages of the scripted get-up: fixed keyframes and the optimisable parts.

Stage 1 (sit-up, hand designed, t 0-7 s): knees up, prop on the elbows, hip flexion + elbow push to sitting.
Stage 'squat' (t 7 s - ): from sitting with legs forward to a deep squat on the feet, hands off the floor.
Stage 'rise': from the squat to SONIC's default standing pose.
"""
import json
from pathlib import Path

import numpy as np
from traj import sym_pose, gain_profile, VARS
from gsim import DEFAULT

HERE = Path(__file__).resolve().parent

G_ARM = gain_profile(leg=1.0, arm=3.0, wrist=1.0, waist=4.0)
G_LEG = gain_profile(leg=2.0, arm=3.0, wrist=1.0, waist=4.0)

#            hip_p  hip_r knee  ank_p  waist  sh_p  sh_r  elbow wrist
LIE = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0]
A = [-0.5, 0.0, 0.8, -0.3, 0.0, 0.0, 0.25, 0.0, 0.0]       # knees up a little, forearms up
B = [-0.5, 0.0, 0.8, -0.3, 0.0, 1.4, 0.25, -0.2, 0.0]      # prop on the elbows
C = [-1.2, 0.0, 0.8, -0.3, 0.24, 1.6, 0.25, 0.6, 0.0]      # hip flexion, start pushing with the hands
D = [-1.6, 0.0, 0.8, -0.3, 0.24, 1.2, 0.25, 1.3, 0.0]      # sitting, propped on the hands


def stage1_keys():
    return [(1.5, sym_pose(A), G_ARM), (3.0, sym_pose(B), G_ARM), (5.0, sym_pose(C), G_ARM), (7.0, sym_pose(D), G_ARM)]


PATH0 = [-2.159, 0.2, 2.6, -0.8, 0.0, -1.2, 0.25, 1.0, 0.0]   # first pose of the statically balanced rise (design_rise.py)
D2 = [-2.0, 0.0, 0.6, -0.3, 0.24, 1.4, 0.25, 1.4, 0.0]   # lean forward, legs still long
D3 = [-2.2, 0.0, 0.6, -0.3, 0.24, -0.8, 0.25, 1.2, 0.0]  # arms forward


def stage2_keys():
    return stage1_keys() + [(9.0, sym_pose(D2), G_LEG), (10.5, sym_pose(D3), G_LEG)]


class Tuck:
    Z_GOAL = 0.26
    """Sitting, leaning forward (t 10.5 s) -> squat on the feet at PATH0. 3 free keyframes x (9 vars + duration),
    then PATH0 after a free duration."""
    NK = 3
    HOLD = 1.5
    T0 = 10.5
    SEED = [
        ([-2.4, 0.2, 1.8, -0.6, 0.24, -1.0, 0.25, 1.2, 0.0], 1.5),
        ([-2.5, 0.25, 2.6, -0.8, 0.24, -0.6, 0.25, 1.4, 0.0], 1.5),
        ([-2.5, 0.25, 2.8, -0.85, 0.1, -1.2, 0.25, 1.2, 0.0], 1.5),
    ]
    LO = np.array([-2.5, -0.1, 0.0, -0.85, -0.24, -2.5, -0.2, -0.9, -1.0])
    HI = np.array([0.5, 0.5, 2.85, 0.5, 0.24, 2.0, 1.5, 1.9, 1.0])

    def prefix(self):
        return stage2_keys(), self.T0

    def seed_x(self):
        return np.concatenate([np.r_[v, d] for v, d in self.SEED] + [[1.5]])

    def bounds(self):
        lo = np.concatenate([np.r_[self.LO, 0.6] for _ in range(self.NK)] + [[0.6]])
        hi = np.concatenate([np.r_[self.HI, 3.0] for _ in range(self.NK)] + [[3.0]])
        return lo, hi

    def keys_from_x(self, x, t0):
        keys, t = [], t0
        for k in range(self.NK):
            t += x[k * 10 + 9]
            keys.append((t, sym_pose(x[k * 10:k * 10 + 9]), G_LEG))
        t += x[-1]
        keys.append((t, sym_pose(PATH0), G_LEG))
        return keys

    def cost(self, sim, log, t0):
        return Squat.cost(self, sim, log, t0)


class Squat:
    Z_GOAL = 0.32
    """Sitting -> deep squat on the feet. 4 keyframes x (9 vars + duration)."""
    NK = 4
    HOLD = 1.5
    T0 = 7.0
    SEED = [
        ([-2.2, 0.0, 2.6, -0.6, 0.24, 1.2, 0.25, 1.3, 0.0], 2.0),
        ([-2.5, 0.0, 2.8, -0.75, 0.24, 1.8, 0.25, 1.5, 0.0], 2.0),
        ([-2.3, 0.2, 2.8, -0.7, 0.24, -1.5, 0.25, 1.0, 0.0], 2.0),
        ([-2.0, 0.2, 2.3, -0.7, 0.24, -1.5, 0.25, 1.0, 0.0], 2.0),
    ]
    LO = np.array([-2.5, -0.1, 0.0, -0.85, -0.24, -2.5, -0.2, -0.9, -1.0])
    HI = np.array([0.5, 0.5, 2.85, 0.5, 0.24, 2.0, 1.5, 1.9, 1.0])

    def prefix(self):
        return stage1_keys(), self.T0

    def seed_x(self):
        return np.concatenate([np.r_[v, d] for v, d in self.SEED])

    def bounds(self):
        lo = np.concatenate([np.r_[self.LO, 0.8] for _ in range(self.NK)])
        hi = np.concatenate([np.r_[self.HI, 3.0] for _ in range(self.NK)])
        return lo, hi

    def keys_from_x(self, x, t0):
        keys, t = [], t0
        for k in range(self.NK):
            v = x[k * 10:k * 10 + 9]
            t += x[k * 10 + 9]
            keys.append((t, sym_pose(v), G_LEG))
        return keys

    def cost(self, sim, log, t0):
        z = np.array(log["z"])
        n = len(z)
        last = slice(n - 25, n)
        zf = float(z[last].mean())
        tilt = float(np.array(log["tilt"])[last].mean())
        fb = float(np.array(log["fbody"])[last].mean())
        fmax = float(np.max(log["fmax"]))
        jv = float(np.mean(log["jv"][n - 25:]))
        tau = np.array(log["tau_abs"])
        sat = float((tau.max(axis=1) > 0.98).mean())
        wrist = float(tau[:, [20, 21, 27, 28]].mean())
        c = (20 * max(0.0, self.Z_GOAL - zf) + 0.01 * fb + 0.05 * max(0.0, tilt - 30) + 0.2 * jv + 2.0 * sat + 1.0 * wrist
             + 0.005 * max(0.0, fmax - 700))
        return c, {"zf": round(zf, 3), "tilt": round(tilt, 1), "fbody": round(fb), "fmax": round(fmax), "sat": round(sat, 2),
                   "wrist": round(wrist, 2), "jv": round(jv, 2)}


STAGES = {"squat": Squat(), "tuck": Tuck()}


class Tuck2(Tuck):
    """Variant: straddle allowed (hip roll up to 0.9), shorter segments allowed, seed = legs apart, hands to the floor in
    front, then pelvis up (frog / quadruped crouch); cost also penalises time spent tipped back (tilt > 45 deg)."""
    LO = np.array([-2.5, -0.1, 0.0, -0.85, -0.24, -2.5, -0.2, -0.9, -1.0])
    HI = np.array([0.5, 0.9, 2.85, 0.5, 0.24, 2.0, 1.5, 1.9, 1.0])
    SEED = [
        ([-2.3, 0.6, 1.6, -0.5, 0.24, -1.2, 0.1, 1.5, 0.0], 1.5),
        ([-2.5, 0.7, 2.4, -0.8, 0.24, -1.4, 0.1, 1.5, 0.0], 1.5),
        ([-2.4, 0.5, 2.6, -0.85, 0.15, -1.2, 0.2, 1.2, 0.0], 1.5),
    ]

    def bounds(self):
        lo, hi = super().bounds()
        lo[9::10] = 0.4
        lo[-1] = 0.4
        return lo, hi

    def cost(self, sim, log, t0):
        c, info = super().cost(sim, log, t0)
        tilt = np.array(log["tilt"])
        back = float(np.mean(np.maximum(0.0, tilt - 45.0)))
        info["back"] = round(back, 1)
        return c + 0.05 * back, info


STAGES["tuck2"] = Tuck2()


class Crab(Tuck):
    """Sitting propped on the hands (t 7 s) -> feet in -> pelvis lifted on hands and feet (crab) -> body moved forward over
    the feet -> hands off -> PATH0 squat. 4 free keyframes + final duration."""
    NK = 4
    T0 = 7.0
    LO = np.array([-2.5, -0.1, 0.0, -0.85, -0.24, -2.5, -0.2, -0.9, -1.0])
    HI = np.array([0.5, 0.9, 2.85, 0.5, 0.24, 2.6, 1.5, 1.9, 1.0])
    SEED = [
        ([-2.0, 0.15, 2.3, -0.7, 0.24, 1.2, 0.25, 1.5, 0.0], 1.5),
        ([-1.2, 0.15, 2.1, -0.7, 0.0, 0.9, 0.25, 1.5, 0.0], 1.5),
        ([-1.8, 0.15, 2.5, -0.85, 0.24, 1.6, 0.25, 1.5, 0.0], 1.5),
        ([-2.3, 0.15, 2.6, -0.85, 0.24, 0.0, 0.25, 1.2, 0.0], 1.5),
    ]

    def prefix(self):
        return stage1_keys(), self.T0

    def bounds(self):
        lo, hi = super().bounds()
        lo[9::10] = 0.5
        lo[-1] = 0.5
        return lo, hi

    def cost(self, sim, log, t0):
        c, info = Squat.cost(self, sim, log, t0)
        back = float(np.mean(np.maximum(0.0, np.array(log["tilt"]) - 45.0)))
        info["back"] = round(back, 1)
        return c + 0.05 * back, info


STAGES["crab"] = Crab()


class Push(Crab):
    """Variant seed: tight tuck with the hands just behind the buttocks, shoulders extend to push the body forward over
    the feet, then the arms swing forward."""
    SEED = [
        ([-2.1, 0.2, 2.2, -0.7, 0.24, 1.0, 0.25, 1.5, 0.0], 1.5),
        ([-2.4, 0.25, 2.7, -0.85, 0.24, 1.4, 0.25, 1.5, 0.0], 1.5),
        ([-2.4, 0.25, 2.6, -0.85, 0.24, 2.0, 0.25, 1.5, 0.0], 1.0),
        ([-2.3, 0.2, 2.6, -0.85, 0.2, -0.5, 0.25, 1.2, 0.0], 1.0),
    ]


STAGES["push"] = Push()


class Full(Push):
    """Whole get-up optimised end to end through the deployed player (player_core.Player, balancer on from the squat):
    stage 1 fixed, 4 free keyframes + duration to PATH0 (seed: best push run), then the fixed statically balanced rise."""
    FULL = True
    FF = True
    HOLD = 3.0
    T_RISE = 1.5
    BAL = dict(kx=10.0, kv=2.0, ky=5.0, kvy=1.0, max_shift=0.5)

    NX_EXTRA = 2  # appended to x: arm kp multiplier, wrist kp multiplier (push keys only)

    def seed_x(self):
        p = HERE / "runs/push1/best.json"
        base = np.array(json.load(open(p))["x"]) if p.exists() else super().seed_x()
        return np.r_[base, 3.0, 1.0]

    def bounds(self):
        lo, hi = super().bounds()
        return np.r_[lo, 1.5, 0.5], np.r_[hi, 4.0, 3.0]

    def keys_from_x(self, x, t0):
        x = np.asarray(x)
        base, (ga, gw) = x[:-self.NX_EXTRA], x[-self.NX_EXTRA:]
        out = []
        for (t, q, g) in super().keys_from_x(base, t0):
            g = np.array(g, float).copy()
            g[[15, 16, 17, 18, 22, 23, 24, 25]] = ga
            g[[19, 20, 21, 26, 27, 28]] = gw
            out.append((t, q, g))
        return out

    def full_keys(self, x):
        from gsim import DEFAULT
        path = json.load(open(HERE / "dev/path_w0.json"))
        prefix, t0 = self.prefix()
        keys = [(t, q, g, "situp", False) for (t, q, g) in prefix]
        tk = self.keys_from_x(x, t0)
        # balancer on while approaching the final crouch (measured: 9/12 vs 0-5/12 without, nominal physics)
        keys += [(t, q, g, "tuck", j == len(tk) - 1) for j, (t, q, g) in enumerate(tk)]
        t = keys[-1][0] + 1.0
        gl = G_LEG.copy()
        gl[[4, 5, 10, 11]] = 2.0
        keys.append((t, keys[-1][1], gl, "squat", True))
        for k in (2, 4, 6):
            t += self.T_RISE
            keys.append((t, sym_pose(path[k]), gl, "rise", True))
        keys.append((t + self.T_RISE, DEFAULT.copy(), gl, "rise", True))
        keys.append((t + self.T_RISE + 1.0, DEFAULT.copy(), gl, "stand", True))
        return keys

    def full_cost(self, res):
        log = res["log"]
        z, tilt = np.array(log["z"]), np.array(log["tilt"])
        n = len(z)
        k3 = min(n, 150)
        zf, tf = float(z[-k3:].min()), float(tilt[-k3:].max())
        fb = np.array(log["fbody"])
        w = 50  # progress: highest pelvis height held for 1 s anywhere in the episode (squat ~0.25, standing 0.75)
        zs = max(float(z[i:i + w].min()) for i in range(0, max(1, n - w), 5))
        c = (0.0 if res["ok"] else 3.0) + 4 * max(0.0, 0.74 - zf) + 12 * max(0.0, 0.74 - zs) + (0.03 * min(tf, 90) if res["ok"] else 0.0) + 0.02 * max(0.0, float(np.max(log["fmax"])) - 900) / 10
        c += 1.0 * float(np.mean(np.array(log["taufrac"]) > 0.98))
        c += float(os.environ.get("OPT_VEL_W", "5")) * max(0.0, res.get("vel_ratio_max", 0.0) - float(os.environ.get("OPT_VEL_REF", "0.8")))   # the runner faults at 0.9 x motor speed limit
        return c, {"ok": res["ok"], "zf": round(zf, 3), "zs": round(zs, 3), "vr": res.get("vel_ratio_max"), "tilt": round(tf, 1), "fmax": round(float(np.max(log["fmax"])))}


STAGES["full"] = Full()
