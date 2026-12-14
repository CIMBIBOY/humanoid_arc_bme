"""Pose lab: place a joint pose in the sim, settle it under PD, report contacts / hand clearance / torque.
python night/front/pose_lab.py   (set GR00T_WBC_DIR, GSIM_SELFCOL=1)"""
import os, sys, math
os.environ.setdefault("GSIM_SELFCOL", "1")
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
import numpy as np, mujoco
import hf_lib as H
from gsim import Sim, KP0, KD0, EFF, J, DEFAULT
from traj import sym_pose
from hf_floor import gains

def settle(q29, pitch_deg=80.0, z0=0.5, T=1.5, cond=None, gain=None, yaw=0.0, verbose=True, x0=0.0):
    cond = cond or H.cal_cond({"rand": {"self_collision": True}, "seed": 0, "noise": 0.0})
    cond["rand"]["self_collision"] = True
    sim = Sim(cond["rand"]); m, d = sim.m, sim.d
    mujoco.mj_resetData(m, d)
    q = np.zeros(4); qy = np.zeros(4); qp = np.zeros(4)
    mujoco.mju_axisAngle2Quat(qy, [0, 0, 1], yaw); mujoco.mju_axisAngle2Quat(qp, [0, 1, 0], math.radians(pitch_deg))
    mujoco.mju_mulQuat(q, qy, qp)
    d.qpos[0:3] = [x0, 0, z0]; d.qpos[3:7] = q
    d.qpos[sim.qadr] = np.clip(q29, sim.lo, sim.hi)
    mujoco.mj_forward(m, d)
    # lower the robot until its lowest geom touches (no impact drop)
    if z0 > 0.2:
        z = z0
        while z > 0.0:
            d.qpos[2] = z
            mujoco.mj_forward(m, d)
            if d.ncon > 0:
                break
            z -= 0.004
    mon = H.Monitor(sim, np.ones(29))
    g = np.ones(29) if gain is None else gain
    tgt = np.clip(q29, sim.lo, sim.hi)
    sim.tgt = tgt
    L = {"z": [], "tilt": [], "tau": []}
    for i in range(int(T / 0.02)):
        H.step_mon(sim, tgt, g, np.sqrt(g), mon)
        L["z"].append(sim.pelvis_z()); L["tilt"].append(sim.tilt_deg()); L["tau"].append(sim.tau.copy())
    return sim, mon, L

def settle_feet(q29, T=1.2, cond=None, gain=None, yaw=0.0):
    """like settle(), but the root is placed kinematically with the left foot flat on the floor (gsim.place_on_feet)."""
    from gsim import place_on_feet
    cond = cond or H.cal_cond({"rand": {"self_collision": True}, "seed": 0, "noise": 0.0})
    cond["rand"]["self_collision"] = True
    sim = Sim(cond["rand"]); m, d = sim.m, sim.d
    mujoco.mj_resetData(m, d)
    q29 = np.clip(q29, sim.lo, sim.hi)
    place_on_feet(m, d, sim.qadr, q29, yaw)
    d.qpos[2] += 0.004
    mujoco.mj_forward(m, d)
    mon = H.Monitor(sim, np.ones(29))
    g = np.ones(29) if gain is None else gain
    sim.tgt = q29
    L = {"z": [], "tilt": [], "tau": []}
    for i in range(int(T / 0.02)):
        H.step_mon(sim, q29, g, np.sqrt(g), mon)
        L["z"].append(sim.pelvis_z()); L["tilt"].append(sim.tilt_deg()); L["tau"].append(sim.tau.copy())
    return sim, mon, L

def contacts(sim, floor_only=True):
    m, d = sim.m, sim.d
    out = {}
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
        if m.geom_bodyid[c.geom1] == 0 or m.geom_bodyid[c.geom2] == 0:
            b = b2 if m.geom_bodyid[c.geom1] == 0 else b1
            out.setdefault("floor:" + b, 0); out["floor:" + b] += 1
        elif not floor_only:
            out.setdefault(b1 + "|" + b2, 0); out[b1 + "|" + b2] += 1
    return out

def report(sim, mon, L, name=""):
    s = mon.summary()
    tau = np.abs(L["tau"][-10:]).mean(0) / EFF
    top = np.argsort(-tau)[:4]
    com = sim.com()
    print(f"{name} z {sim.pelvis_z():.3f} tilt {sim.tilt_deg():.1f} dz_last {abs(L['z'][-1]-L['z'][-25]):.4f} t_floor {s['t_floor']} t_self {s['t_self']} clear {s['min_clear']} "
          f"tau top {[(int(i), round(float(tau[i]),2)) for i in top]}")
    print("   floor contacts:", contacts(sim), " self:", contacts(sim, False) and {k: v for k, v in contacts(sim, False).items() if not k.startswith('floor')})

if __name__ == "__main__":
    pass

def snap(sim, path, views=((None, -10), (0.0, -10)), size=(480, 360)):
    """side view (perpendicular to heading) + front view image saved to path (PNG)."""
    from PIL import Image
    import gsim
    r = mujoco.Renderer(sim.m, size[1], size[0])
    imgs = []
    for az, el in views:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [sim.d.qpos[0], sim.d.qpos[1], 0.25]
        if az is None:
            R = sim.d.xmat[sim.pelvis].reshape(3, 3)
            hx = R[:, 0] if np.hypot(R[0, 0], R[1, 0]) > 0.3 else R[:, 2]
            az = math.degrees(math.atan2(hx[1], hx[0])) + 90.0
        cam.distance, cam.azimuth, cam.elevation = 1.6, az, el
        r.update_scene(sim.d, camera=cam); imgs.append(r.render().copy())
    Image.fromarray(np.concatenate(imgs, 1)).save(path)

def mkpose(base=None, **kw):
    """29-vector from names. A name in J (e.g. left_knee) sets one joint; a name without left_/right_ (e.g. hip_pitch) sets both,
    roll/yaw mirrored (right = -left). waist_* single."""
    q = np.zeros(29) if base is None else np.array(base, float).copy()
    for k, v in kw.items():
        if k in J:
            q[J[k]] = v
        else:
            q[J["left_" + k]] = v
            q[J["right_" + k]] = -v if ("roll" in k or "yaw" in k) else v
    return q

def settle_place(q29, pitch_deg, z0, T=1.2, cond=None, yaw=0.0):
    return settle(q29, pitch_deg=pitch_deg, z0=z0, T=T, cond=cond, yaw=yaw)

def body_pos(sim, name):
    return sim.d.xpos[sim.m.body(name).id].copy()

def run_from(q0, keys, pitch=0.0, z0=0.8, cond=None, sheet=None, every=0.5, cb=None, settle_s=1.0, gain0=None, fb=None):
    """settle pose q0 (physics drop), then open-loop keyframes keys=[(t_end,q,gain)] (t from 0 after the settle). returns sim, mon, L"""
    from traj import target_at
    cond = cond or H.cal_cond({"rand": {"self_collision": True}, "seed": 0, "noise": 0.0})
    cond["rand"]["self_collision"] = True
    sim, mon0, L0 = settle(q0, pitch, z0, T=settle_s, cond=cond, gain=gain0)
    mon = H.Monitor(sim, np.ones(29))
    qs = sim.q()
    L = {"t": [], "z": [], "tilt": [], "tau": [], "q": [], "com": []}
    r = mujoco.Renderer(sim.m, 240, 320) if sheet else None
    frames = []
    from PIL import Image
    n = int(round(keys[-1][0] / 0.02))
    for i in range(n):
        t = i * 0.02
        tgt, g = target_at(keys, t, qs)
        if fb is not None and fb["t0"] <= t < fb["t1"]:
            from balance import quat_to_rot
            R = quat_to_rot(sim.d.qpos[3:7].copy()); roll = float(np.arctan2(R[2, 1], R[2, 2]))
            fb["rate"] = 0.6 * fb.get("rate", 0.0) + 0.4 * (roll - fb.get("prev", roll)) / 0.02; fb["prev"] = roll
            tgt = tgt + float(np.clip(fb["k"] * roll + fb["kd"] * fb["rate"], -fb["cap"], fb["cap"])) * fb["vec"]
        H.step_mon(sim, tgt, g, np.sqrt(g), mon)
        L["t"].append(t); L["z"].append(sim.pelvis_z()); L["tilt"].append(sim.tilt_deg()); L["tau"].append(sim.tau.copy()); L["q"].append(sim.q()); L["com"].append(sim.com())
        if cb: cb(sim, t)
        if r is not None and abs(t / every - round(t / every)) < 1e-6:
            cam = mujoco.MjvCamera(); cam.lookat[:] = [sim.d.qpos[0], sim.d.qpos[1], 0.35]; cam.distance, cam.azimuth, cam.elevation = 2.2, 90.0, -8
            r.update_scene(sim.d, camera=cam); frames.append((r.render().copy(), f"{t:.1f}s z{sim.pelvis_z():.2f}"))
    if sheet:
        import hf_front
        hf_front.snap_sheet(frames, sheet)
    return sim, mon, L
