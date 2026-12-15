"""make_clip.py TICKS.npz OUT.npz LABEL : Isaac ig_sim per-tick log -> viewer clip (format of viz/clips_front/front_i1_*.npz): qpos (T,50) = root x,y,z (xy relative to the start), quat wxyz,
43 joints in the USD-with-hands order (Dex3 finger joints 0), dt 0.02, hand_floor / hand_self flags, events string F/S/FS."""
import numpy as np, sys
z = np.load(sys.argv[1], allow_pickle=True); N = z["n"]; T = len(N)
q = np.asarray(z["q"], float); qp = np.zeros((T, 50))
qp[:, 0] = z["x"] - z["x"][0]; qp[:, 1] = z["y"] - z["y"][0]; qp[:, 2] = z["z"]; qp[:, 3:7] = z["quat"]
qp[:, 7:22] = q[:, 0:15]; qp[:, 22:29] = q[:, 15:22]; qp[:, 36:43] = q[:, 22:29]
F = np.zeros(T, bool); S = np.zeros(T, bool)
lo = np.r_[N[0] - 10, N[:-1]]
for e in z["ev"]:
    if e[3] not in ("floor", "self"): continue
    if e[3] == "floor" and "hand" not in e[1]: continue
    k = int(np.searchsorted(N, e[0]));
    if k >= T: continue
    (F if e[3] == "floor" else S)[k] = True
ev = np.array([("F" if f else "") + ("S" if s else "") for f, s in zip(F, S)])
np.savez(sys.argv[2], qpos=qp, joint_names=np.load(str(__import__("pathlib").Path(__file__).resolve().parents[4] / "standup/scripted/night/viz/clips_front/front_i1_plane.npz"), allow_pickle=True)["joint_names"],
         dt=np.float64(0.02), label=np.str_(sys.argv[3]), hand_floor=F, hand_self=S, events=ev)
print(sys.argv[2], qp.shape, "F ticks", int(F.sum()), "S ticks", int(S.sum()))
