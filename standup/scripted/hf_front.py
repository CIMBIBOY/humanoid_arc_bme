"""Face-down (prone) get-up tooling: pose helpers, keyframe rollouts from a prone start through the hands-free monitor.
Uses hf_lib's Monitor (t_floor / t_self need GSIM_SELFCOL=1 or rand['self_collision']=True: set here)."""
import os, sys, math
os.environ.setdefault("GSIM_SELFCOL", "1")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np, mujoco
import hf_lib as H
from gsim import Sim, KP0, KD0, EFF, J
from traj import target_at


def mkpose(base=None, **kw):
    """29-vector from joint names. 'left_knee' sets one joint; 'knee' (no left_/right_) sets both, roll/yaw mirrored."""
    q = np.zeros(29) if base is None else np.array(base, float).copy()
    for k, v in kw.items():
        if k in J:
            q[J[k]] = v
        else:
            q[J["left_" + k]] = v
            q[J["right_" + k]] = -v if ("roll" in k or "yaw" in k) else v
    return q


def gains(leg=2.0, waist=4.0, arm=3.0, wrist=1.0):
    g = np.ones(29)
    g[0:12] = leg; g[12:15] = waist; g[15:29] = arm; g[[19, 20, 21, 26, 27, 28]] = wrist
    return g


def conds(seed, n, extra=None):
    """H.conditions(seed, n, cal=True) with robot self-collision on (so t_self is measured)."""
    out = []
    for c, yaw in H.conditions(seed, n, cal=True):
        c["rand"]["self_collision"] = True
        if extra:
            extra(c)
        out.append((c, yaw))
    return out


def start(cond, yaw, arm_var=0.0, noise=None):
    sim = Sim(cond["rand"])
    rng = np.random.default_rng(cond["seed"])
    sim.reset_prone(rng, joint_noise=cond["noise"] if noise is None else noise, yaw=yaw, arm_var=arm_var)
    return sim


def snap_sheet(frames, path, cols=4, size=(300, 200)):
    """frames: list of (sim-render image rgb, label)."""
    from PIL import Image, ImageDraw
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (size[0] * cols, size[1] * rows), (255, 255, 255))
    for k, (img, label) in enumerate(frames):
        im = Image.fromarray(img).resize(size)
        ImageDraw.Draw(im).text((5, 5), label, fill=(255, 255, 0))
        sheet.paste(im, ((k % cols) * size[0], (k // cols) * size[1]))
    sheet.save(path)


def heading_az(sim):
    """camera azimuth for a side view: perpendicular to the horizontal pelvis->torso direction (head side)."""
    h = sim.d.xpos[sim.m.body("torso_link").id] - sim.d.xpos[sim.pelvis]
    return math.degrees(math.atan2(h[1], h[0])) + 90.0


def shot(r, sim, az=None, dist=1.9, el=-8, center=None):
    cam = mujoco.MjvCamera()
    com = sim.com() if center is None else center
    cam.lookat[:] = [com[0], com[1], 0.25]
    if az is None:
        az = heading_az(sim)
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    r.update_scene(sim.d, camera=cam)
    return r.render().copy()


def rollout_keys(keys, cond, yaw, arm_var=0.0, tend=None, sheet=None, every=0.5, log=True, cb=None, fb=None):
    """Open-loop keyframe rollout from the prone start. keys = [(t_end, q29, gain29), ...] (traj.target_at). Returns (sim, mon, L)."""
    sim = start(cond, yaw, arm_var)
    mon = H.Monitor(sim, H.eff_scale_from())
    q0 = sim.q()
    # start-pose contact (before the plan moves anything)
    mon0 = H.Monitor(sim, H.eff_scale_from())
    for i in range(10):
        H.step_mon(sim, sim.tgt, np.ones(29), np.ones(29), mon0)
    L = {"t": [], "z": [], "tilt": [], "com": [], "tau": [], "q": [], "gx": [], "tz": [], "clear": [], "tf": [], "ts": [], "start": mon0.summary()}
    tend = keys[-1][0] if tend is None else tend
    n = int(round(tend / 0.02))
    r = mujoco.Renderer(sim.m, 240, 320) if sheet else None
    frames = []
    az0, c0 = heading_az(sim), sim.com().copy()
    for i in range(n):
        t = i * 0.02
        tgt, g = target_at(keys, t, q0)
        if fb is not None and fb["t0"] <= t < fb["t1"]:       # same law as Player._roll_fb (fb_k, fb_kd, fb_cap, fb_vec)
            from balance import quat_to_rot
            R = quat_to_rot(sim.d.qpos[3:7].copy()); roll = float(np.arctan2(R[2, 1], R[2, 2]))
            fb["rate"] = 0.6 * fb.get("rate", 0.0) + 0.4 * (roll - fb.get("prev", roll)) / 0.02; fb["prev"] = roll
            u = float(np.clip(fb["k"] * roll + fb["kd"] * fb["rate"], -fb["cap"], fb["cap"]))
            tgt = tgt + u * fb["vec"]
        H.step_mon(sim, tgt, g, np.sqrt(g), mon)
        if log:
            L["t"].append(t); L["z"].append(sim.pelvis_z()); L["tilt"].append(sim.tilt_deg()); L["com"].append(sim.com())
            L["tau"].append(sim.tau.copy()); L["q"].append(sim.q()); L["gx"].append(float(sim.grav_b()[0]))
            L["tz"].append(float(sim.d.xpos[sim.m.body("torso_link").id][2])); L["clear"].append(mon.min_clear); L["tf"].append(mon.t_floor); L["ts"].append(mon.t_self)
        if cb:
            cb(sim, t)
        if r is not None and abs(t / every - round(t / every)) < 1e-6:
            frames.append((shot(r, sim, az=az0, center=c0), f"{t:.1f}s z{sim.pelvis_z():.2f} tl{sim.tilt_deg():.0f}"))
    if sheet:
        snap_sheet(frames, sheet)
    return sim, mon, L


# ---------------------------------------------------------------------------------------------------- plan evaluation (F4)
def run_plan(tr, cond, yaw, hold=3.0, arm_var=0.0, dy=0.0, kpL=1.0, noise=None, log=False, extra_s=0.0, split_tick=None):
    """Closed loop through player_core.Player from a prone start. tr = traj dict (load_traj / traj_dict).
    dy: torso COM offset in y (m); kpL: kp scale of the left leg. Returns metrics dict (hand contact split into the start lift-off
    interval = ticks until the first tick without any hand contact, and the rest = 'getup')."""
    from player_core import Player
    cond = dict(cond); r = dict(cond["rand"] or {}); r["self_collision"] = True
    if kpL != 1.0:
        ks = np.asarray(r.get("kp_scale", np.ones(29)), float).copy(); ks[0:6] *= kpL; r["kp_scale"] = ks
    sim = Sim(r)
    if dy:
        sim.m.body_ipos[sim.torso, 1] += dy
        mujoco.mj_setConst(sim.m, sim.d)
    rng = np.random.default_rng(cond["seed"])
    sim.reset_prone(rng, joint_noise=cond["noise"] if noise is None else noise, yaw=yaw, arm_var=arm_var)
    mon = H.Monitor(sim, H.eff_scale_from())
    start_contact = 0.0
    mon0 = H.Monitor(sim, H.eff_scale_from())
    for _ in range(10):
        H.step_mon(sim, sim.tgt, np.ones(29), np.ones(29), mon0)
    start_contact = mon0.t_floor + mon0.t_self
    pl = Player(tr)
    pl.start(sim.q(), 0.0)
    T = tr["t_end"] * (1 + int(tr.get("retry_max", 0))) + hold + extra_s
    n = int(round(T / 0.02))
    z, tilt, jv, tfs, tss, tauf, gxs = [], [], [], [], [], [], []
    lifted = False
    L = {"q": [], "tau": [], "com": [], "pel": [], "z": [], "tilt": [], "row": []} if log else None
    abort, t_done = None, None
    for i in range(n):
        t = i * 0.02
        cmd = pl.step(t, sim.q(), sim.dq(), sim.d.qpos[3:7].copy(), sim.gyro())
        if cmd["abort"]:
            abort = cmd["abort"]
            break
        if cmd.get("hand_q") is not None:
            sim.hand_tgt = cmd["hand_q"]          # opt-in finger posture of the plan (row key hand_q)
        H.step_mon(sim, cmd["q"], cmd["kp"] / KP0, cmd["kd"] / KD0, mon)
        z.append(sim.pelvis_z()); tilt.append(sim.tilt_deg()); jv.append(float(np.abs(sim.dq()).max()))
        tfs.append(mon.t_floor); tss.append(mon.t_self); gxs.append(float(sim.grav_b()[0]))
        if not lifted and len(tfs) > 15 and tfs[-1] == tfs[-16] and tss[-1] == tss[-16]:
            lifted = True; mon.min_clear = 9.9          # hand clearance is reported from the first contact-free 0.3 s window on (start lift-off excluded)
        tauf.append(np.abs(sim.tau) / EFF)
        if log:
            L["q"].append(sim.q()); L["tau"].append(sim.tau.copy()); L["com"].append(sim.com()); L["pel"].append(sim.d.qpos[0:3].copy())
            L["z"].append(z[-1]); L["tilt"].append(tilt[-1]); L["row"].append(cmd["row"]); L.setdefault("gx", []).append(float(sim.grav_b()[0]))
        if cmd["done"] and t_done is None:
            t_done = t
        if t_done is not None and t >= t_done + hold - 1e-9:
            break
    z, tilt, jv = np.array(z), np.array(tilt), np.array(jv)
    tfs, tss = np.array(tfs), np.array(tss)
    # start lift-off interval: ticks until the first tick that adds no hand contact
    # start lift-off interval: ticks until the first contact-free window of LIFT_WIN ticks (0.3 s); contacts before it are the
    # start pose being left (reported as tf_start / ts_start), contacts after it are get-up contacts (tf_getup / ts_getup)
    LIFT_WIN = 15
    k0 = len(tfs)
    for k in range(1, len(tfs) - LIFT_WIN + 1):
        if tfs[k + LIFT_WIN - 1] - tfs[k - 1] == 0 and tss[k + LIFT_WIN - 1] - tss[k - 1] == 0:
            k0 = k
            break
    t_floor_start = float(tfs[k0 - 1]) if k0 > 0 else 0.0
    t_self_start = float(tss[k0 - 1]) if k0 > 0 else 0.0
    tf_getup = float(tfs[-1] - t_floor_start) if len(tfs) else 0.0
    ts_getup = float(tss[-1] - t_self_start) if len(tss) else 0.0
    k3 = min(len(z), int(1.0 / 0.02))
    stood = bool(abort is None and len(z) > k3 and t_done is not None and z[-k3:].min() > 0.70 and tilt[-k3:].max() < 5.0)
    zmax_run = np.maximum.accumulate(z) if len(z) else z
    fall = bool(len(z) and (zmax_run - z).max() > 0.2 and not stood)
    tau_peak = np.max(tauf, 0) if tauf else np.zeros(29)
    res = dict(stood=stood, abort=abort, z_end=float(z[-1]) if len(z) else 0.0, tilt_end=float(tilt[-1]) if len(tilt) else 0.0, fall=fall,
               tf_getup=round(tf_getup, 3), ts_getup=round(ts_getup, 3), liftoff_s=round(k0 * 0.02, 2), tf_start=round(t_floor_start, 3),
               ts_start=round(t_self_start, 3), start_contact=round(float(start_contact), 3), min_clear=round(float(mon.min_clear), 3),
               tau_peak=round(float(tau_peak.max()), 3), tau_peak_j=int(np.argmax(tau_peak)), heat_max=round(float(mon.heat.max()), 2),
               heat_arm=round(float(mon.heat[15:29].max()), 2), heat_leg=round(float(mon.heat[:15].max()), 2), t_done=t_done,
               jv_max=round(float(jv.max()), 2) if len(jv) else 0.0)
    res["gx_end"] = float(np.mean(gxs[-25:])) if gxs else 1.0
    res["retries"] = int(pl.retries); res["pace_retries"] = int(getattr(pl, "pace_retries", 0))
    if split_tick is not None and len(tfs):
        # hand contacts of the plan split at tick split_tick (the roll part = before, the back part = after); each counted from the lift-off window on
        sp = min(split_tick, len(tfs))
        res["tf_roll"] = round(float(tfs[sp - 1] - t_floor_start), 3) if sp > k0 else 0.0
        res["ts_roll"] = round(float(tss[sp - 1] - t_self_start), 3) if sp > k0 else 0.0
        res["tf_back"] = round(float(tfs[-1] - tfs[sp - 1]), 3)
        res["ts_back"] = round(float(tss[-1] - tss[sp - 1]), 3)
    res["tau_vec"] = tau_peak
    res["heat_vec"] = mon.heat.copy()
    if log:
        res["L"] = {k: np.array(v) for k, v in L.items()}
    res["sim"] = sim
    return res
