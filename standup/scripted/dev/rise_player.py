"""Isolated rise through the deployed Player: robot placed on its feet in PATH0 (squat), hold, rise, stand.
python dev/rise_player.py N T_RISE ff(0/1)"""
import json, sys, os
import numpy as np, mujoco
sys.path.insert(0, "pydeps")
from gsim import Sim, place_on_feet, DEFAULT, KP0, KD0
from player_core import Player
from make_traj import traj_dict
from opt_stage import sample_cond
from traj import sym_pose
import stages as S
N, TR, FF = int(sys.argv[1]), float(sys.argv[2]), bool(int(sys.argv[3]))
BAL = dict(kx=10.0, kv=2.0, ky=5.0, kvy=1.0, max_shift=0.5)
path = json.load(open("dev/path_w0.json"))
gl = S.G_LEG.copy(); gl[[4, 5, 10, 11]] = 2.0
q0 = sym_pose(path[0])
keys = [(1.0, q0, gl, "squat", True)]
t = 1.0
for k in (2, 4, 6):
    t += TR; keys.append((t, sym_pose(path[k]), gl, "rise", True))
keys += [(t + TR, DEFAULT.copy(), gl, "rise", True), (t + TR + 1, DEFAULT.copy(), gl, "stand", True)]
tr = traj_dict(keys, BAL, q0, ff=FF)
rng = np.random.default_rng(5); ok = 0; fails = []
for n in range(N):
    c = sample_cond(rng, nominal=(n == 0))
    sim = Sim(c["rand"]); m, d = sim.m, sim.d
    place_on_feet(m, d, sim.qadr, q0); d.qpos[2] += 0.005; mujoco.mj_forward(m, d)
    pl = Player(tr); pl.start(sim.q(), 0.0); zs, ts = [], []
    for i in range(int((tr["t_end"] + 3) / 0.02)):
        cmd = pl.step(i * 0.02, sim.q(), sim.dq(), d.qpos[3:7].copy(), sim.gyro())
        sim.step(cmd["q"], gain=cmd["kp"] / KP0, dgain=cmd["kd"] / KD0); zs.append(sim.pelvis_z()); ts.append(sim.tilt_deg())
    good = min(zs[-150:]) >= 0.73 and max(ts[-150:]) < 10
    ok += good
    if not good: fails.append((round(c["rand"].get("friction", 1), 2), round(c["rand"].get("dmass", 0), 2), round(min(zs[-150:]), 2)))
print(json.dumps({"ok": ok, "n": N, "T_RISE": TR, "ff": FF, "fails": fails[:6]}))
