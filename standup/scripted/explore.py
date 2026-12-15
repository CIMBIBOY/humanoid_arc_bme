"""Quick exploratory runs: play a keyframe list (time, {joint: angle}) with linear interpolation, print state, render sheet.
python explore.py name  (keyframe sets defined in KEYS below)"""
import sys
import json
import numpy as np
from gsim import Sim, J, DEFAULT, Camera, render_sheet
import importlib

def pose(base, **kw):
    q = np.array(base, float).copy()
    for k, v in kw.items():
        if k.startswith("both_"):
            n = k[5:]
            q[J["left_" + n]] = v
            # mirror roll / yaw for the right side
            q[J["right_" + n]] = -v if ("roll" in n or "yaw" in n) else v
        else:
            q[J[k]] = v
    return q


def play(keys, gain=None, seconds=None, seed=0, frames_every=0.5, out=None, rand=None, verbose=True, az=90):
    sim = Sim(rand)
    rng = np.random.default_rng(seed)
    sim.reset_lying(rng, joint_noise=0.0, yaw=0.0)
    q_start = sim.q()
    times = [k[0] for k in keys]
    T = seconds or times[-1] + 2.0
    cam = Camera(sim.m) if out else None
    frames = []
    log = []
    n = int(T / 0.02)
    for i in range(n):
        t = i * 0.02
        # interpolate (cosine) between keyframes; key 0 = measured start
        qs = [q_start] + [k[1] for k in keys]
        ts = [0.0] + times
        if t >= ts[-1]:
            tgt = qs[-1]
            g = keys[-1][2] if len(keys[-1]) > 2 else None
        else:
            s = max(j for j in range(len(ts)) if ts[j] <= t)
            a = (t - ts[s]) / (ts[s + 1] - ts[s])
            a = 0.5 - 0.5 * np.cos(np.pi * a)
            tgt = (1 - a) * qs[s] + a * qs[s + 1]
            g = keys[s][2] if len(keys[s]) > 2 else None  # gain of the segment being entered
        st = sim.step(tgt, gain=g if g is not None else gain)
        com = sim.com()
        log.append((t, sim.pelvis_z(), sim.tilt_deg(), st["fmax"], st["taufrac"]))
        if verbose and i % int(0.25 / 0.02) == 0:
            print(f"t {t:5.2f} z {sim.pelvis_z():.3f} tilt {sim.tilt_deg():5.1f} com ({com[0]:+.2f},{com[2]:.2f}) "
                  f"fmax {st['fmax']:6.0f} taufrac {st['taufrac']:.2f} qerr {np.abs(sim.q()-tgt).max():.2f}@{np.argmax(np.abs(sim.q()-tgt))}")
        if cam and (i % int(frames_every / 0.02) == 0 or i == n - 1):
            frames.append((cam.shot(sim, az=az), f"t={t:.1f} z={sim.pelvis_z():.2f}"))
    if out:
        render_sheet(frames, out)
    return sim, log


if __name__ == "__main__":
    mod = importlib.import_module(sys.argv[1])
    keys = mod.KEYS
    play(keys, gain=getattr(mod, "GAIN", None), out=sys.argv[2] if len(sys.argv) > 2 else None)
