"""Standing controller of the loop (Player balancer at the end of a plan) plus a scripted stepping overlay used to make the
robot walk into obstacles. Everything here sits on top of player_core.Player (unchanged): the stepping overlay only
(1) shifts the balancer's reference error e_ref in a COPY of the plan (weight shift) and (2) adds joint offsets to the
swing leg of the player's command. The stepping is not a good walker: it is a slow open-loop step with the balancer.
"""
import copy
import math
import sys
from pathlib import Path

import numpy as np

SCRIPTED = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTED))
from player_core import Player, load_traj, LO, HI  # noqa: E402
from balance import sole_points  # noqa: E402

HIP_P, HIP_R, HIP_Y, KNEE, ANK_P, ANK_R = 0, 1, 2, 3, 4, 5


def smooth(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x ** 3


class Stand:
    """Stand-hold player: the plan's Player stepped beyond the last row (balancer on). Optionally with a step overlay."""

    def __init__(self, plan, step=None):
        self.plan = plan
        self.tr = dict(plan)
        self.tr["e_ref"] = np.array(plan["e_ref"], float).copy()
        self.player = Player(self.tr)
        self.e_ref_last = self.tr["e_ref"][-1].copy()
        self.t0 = 0.0
        self.step = step                  # StepProgram or None
        self.step_t0 = None

    def start(self, q, t):
        self.player.start(q, t)
        self.t0 = t

    def begin_step(self, t, program):
        self.step, self.step_t0 = program, t
        bal = self.player.bal
        self._bal0 = (bal.ky, bal.kvy)
        if getattr(program, "ky", None) is not None:
            bal.ky, bal.kvy = program.ky, program.kvy

    def stop_step(self):
        self.step = None
        if hasattr(self, "_bal0"):
            self.player.bal.ky, self.player.bal.kvy = self._bal0
        self.tr["e_ref"][-1] = self.e_ref_last

    def step_cmd(self, t, q, dq, quat, gyro):
        if self.step is not None:
            ts = t - self.step_t0
            self.tr["e_ref"][-1] = self.e_ref_last + self.step.e_shift(ts)
        cmd = self.player.step(t, q, dq, quat, gyro)
        if self.step is not None:
            off = self.step.offsets(t - self.step_t0)
            cmd = dict(cmd)
            cmd["q"] = np.clip(cmd["q"] + off, LO, HI)
        return cmd


class LegIK:
    """Planar leg IK around the plan's end pose: foot (sole centre) offset (dx, dz) in the pelvis frame -> offsets of hip pitch,
    knee, ankle pitch (sole kept parallel to the pelvis: hp + kn + ap constant). Table lookup (bilinear), built by Newton."""

    DX = np.arange(-0.30, 0.3001, 0.01)
    DZ = np.arange(-0.02, 0.1601, 0.01)

    def __init__(self, q_end, side):
        import hashlib
        import os
        self.side = side
        self.off = 0 if side == 0 else 6
        name = "left" if side == 0 else "right"
        q0 = np.array(q_end, float)
        key = hashlib.sha1(np.round(q0[:12], 6).tobytes() + bytes([side])).hexdigest()[:12]
        cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ik_cache_%s.npy" % key)
        if os.path.exists(cache):
            self.tab = np.load(cache)
            return
        s0 = sole_points(q0, name).mean(0)

        def fk(x):
            q = q0.copy()
            q[self.off + 0] += x[0]
            q[self.off + 3] += x[1]
            q[self.off + 4] -= x[0] + x[1]
            return sole_points(q, name).mean(0)[[0, 2]]

        def newton(tgt, x):
            for _ in range(30):
                p = fk(x)
                err = tgt - p
                if np.linalg.norm(err) < 1e-5:
                    return x, True
                J = np.stack([(fk(x + np.eye(2)[k] * 1e-4) - p) / 1e-4 for k in range(2)], 1)
                x = x + np.linalg.solve(J + 1e-6 * np.eye(2), err)
                if abs(x[1]) > 2.0 or abs(x[0]) > 1.5:
                    return x, False
            return x, False

        nx, nz = len(self.DX), len(self.DZ)
        tab = np.full((nx, nz, 3), np.nan)
        i0, j0 = int(round(0.30 / 0.01)), int(round(0.02 / 0.01))
        done = np.zeros((nx, nz), bool)
        tab[i0, j0] = (0.0, 0.0, 0.0)
        done[i0, j0] = True
        queue = [(i0, j0)]
        while queue:
            i, j = queue.pop(0)
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i + di, j + dj
                if 0 <= ii < nx and 0 <= jj < nz and not done[ii, jj]:
                    done[ii, jj] = True
                    tgt = s0[[0, 2]] + np.array([self.DX[ii], self.DZ[jj]])
                    x, ok = newton(tgt, tab[i, j, :2].copy())
                    if ok:
                        tab[ii, jj] = (x[0], x[1], -(x[0] + x[1]))
                        queue.append((ii, jj))
        self.tab = tab
        np.save(cache, tab)

    def offsets(self, dx, dz):
        """(d hp, d kn, d ap) for the foot offset; nearest-valid bilinear."""
        fx = (np.clip(dx, self.DX[0], self.DX[-1] - 1e-9) - self.DX[0]) / 0.01
        fz = (np.clip(dz, self.DZ[0], self.DZ[-1] - 1e-9) - self.DZ[0]) / 0.01
        i, j = int(fx), int(fz)
        a, b = fx - i, fz - j
        c = (self.tab[i, j] * (1 - a) * (1 - b) + self.tab[i + 1, j] * a * (1 - b)
             + self.tab[i, j + 1] * (1 - a) * b + self.tab[i + 1, j + 1] * a * b)
        if not np.all(np.isfinite(c)):
            c = np.nan_to_num(self.tab[i, j])
        return c


class WalkProgram:
    """Slow forward walking with the balancer: n_steps alternating steps of length `stride`, starting with leg `side`
    (0 left, 1 right), first step half the stride-offset convention: feet end even. Per step: weight shift (e_ref y),
    swing with lift clearance `clear` (m, foot sole height) while the support centre (and with it the pelvis target) moves
    forward, touch-down. Open loop in joint space (planar IK) + the balancer's feedback. Not a good walker; slow (<~0.15 m/s).
    """

    def __init__(self, q_end, side, n_steps=2, stride=0.10, clear=0.07, dy=0.085, Tsh=0.5, Tsw=0.55, Tdb=0.35, iks=None,
                 k_abd=1.0, ky=None, kvy=None, k_fx=0.0, arc=False):
        self.side, self.n_steps, self.stride, self.clear, self.dy = side, n_steps, stride, clear, dy
        self.Tsh, self.Tsw, self.Tdb = Tsh, Tsw, Tdb
        self.T_step = Tsh + Tsw + Tdb
        self.T_total = n_steps * self.T_step + 0.4
        self.iks = iks or [LegIK(q_end, 0), LegIK(q_end, 1)]
        self.k_abd = k_abd
        self.k_fx = k_fx
        self.arc = arc                    # swing foot goes forward and comes back to where it started (stepping in place)
        self.ky, self.kvy = ky, kvy
        # absolute foot x (m, along the start heading) before each step
        self.x = np.zeros(2)
        self.targets = []                 # (swing side, x_from, x_to)
        x = np.zeros(2)
        for k in range(n_steps):
            sw = side if k % 2 == 0 else 1 - side
            x_to = x[1 - sw] + stride if k < 2 else x[1 - sw] + stride   # land `stride` ahead of the stance foot (k<2: the other is at the start)
            if k == 0:
                x_to = stride / 2 * 2          # first foot goes `stride` ahead of the start
            else:
                x_to = x[1 - sw]               # k=1: the other foot joins the first (feet even); k>=2: alternate with a full stride
                if k >= 2:
                    x_to = x[1 - sw] + stride
            self.targets.append((sw, x[sw], x_to))
            x = x.copy()
            x[sw] = x_to
        self.end_x = x

    def state(self, ts):
        """(foot abs x [L,R], foot lift z [L,R], swing side or -1, local phase) at program time ts."""
        x = np.zeros(2)
        z = np.zeros(2)
        k = int(ts // self.T_step)
        for i, (sw, xf, xt) in enumerate(self.targets):
            if i < k:
                x[sw] = xf if self.arc else xt
        if k >= self.n_steps:
            return x, z, -1, 0.0, k
        sw, xf, xt = self.targets[k]
        # earlier steps' feet already placed; unplaced feet at start (0) or previous
        for i in range(k):
            pass
        for s in (0, 1):                 # feet not moved yet in this program stay at their last target
            last = [(f if self.arc else t) for (ss, f, t) in self.targets[:k] if ss == s]
            x[s] = last[-1] if last else 0.0
        tl = ts - k * self.T_step
        if tl < self.Tsh:
            return x, z, sw, tl, k
        u = (tl - self.Tsh) / self.Tsw
        if u < 1.0:
            if self.arc:
                x[sw] = xf + (xt - xf) * math.sin(math.pi * u)
            else:
                x[sw] = xf + (xt - xf) * smooth(u)
            z[sw] = self.clear * math.sin(math.pi * u)
        else:
            x[sw] = xf if self.arc else xt
        return x, z, sw, tl, k

    def shift_frac(self, ts):
        """weight-shift fraction 0..1..0 of the current step (1 while the swing foot is in the air)."""
        if ts >= self.n_steps * self.T_step:
            return 0.0
        x, z, sw, tl, k = self.state(ts)
        t_lift_end = self.Tsh + self.Tsw
        if tl < self.Tsh:
            return smooth(tl / self.Tsh)
        if tl < t_lift_end:
            return 1.0
        return 1.0 - smooth((tl - t_lift_end) / self.Tdb)

    def e_shift(self, ts):
        if ts >= self.n_steps * self.T_step:
            return np.zeros(2)
        x, z, sw, tl, k = self.state(ts)
        s = self.shift_frac(ts)
        sgn = 1.0 if sw == 1 else -1.0           # swing right -> COM over the left foot (+y)
        # the balancer's support centre is the mean of both feet: shift its reference so that the COM follows the stance foot
        ex = -0.5 * (x[sw] - x[1 - sw]) * s * self.k_fx
        return np.array([ex, sgn * self.dy * s])

    def swing_info(self, ts):
        """(swing side, foot lift (m), forward foot travel progress u in [0,1]) for the trip logic; side -1 if none."""
        if ts >= self.n_steps * self.T_step:
            return -1, 0.0, 0.0
        x, z, sw, tl, k = self.state(ts)
        u = (tl - self.Tsh) / self.Tsw
        return sw, float(z[sw]) if sw >= 0 else 0.0, min(max(u, 0.0), 1.0)

    def offsets(self, ts):
        off = np.zeros(29)
        if ts >= self.n_steps * self.T_step:
            ts = self.n_steps * self.T_step - 1e-6
            x, z, sw, tl, k = self.state(ts)
            sw = -1
            z[:] = 0.0
        else:
            x, z, sw, tl, k = self.state(ts)
        sf = self.shift_frac(ts) * self.k_fx if sw >= 0 else 0.0
        p = (x[1 - sw] if sw >= 0 else 0.0) * sf + 0.5 * (x[0] + x[1]) * (1 - sf)
        for s in (0, 1):
            d = self.iks[s].offsets(x[s] - p, z[s])
            b = 6 * s
            off[b + 0], off[b + 3], off[b + 4] = d
            if s == sw:
                # keep the swing foot's world y: abduct by (pelvis shift / leg length) once the lift starts, release as the
                # weight shifts back (the foot stays where it landed)
                es = abs(float(self.e_shift(ts)[1]))
                gate = smooth((tl - self.Tsh) / (0.2 * self.Tsw))
                off[b + 1] = self.k_abd * es / 0.55 * gate * (1.0 if s == 0 else -1.0)
        return off
