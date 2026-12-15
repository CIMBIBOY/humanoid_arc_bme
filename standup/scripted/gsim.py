"""MuJoCo simulation for the scripted get-up (CPU). Model building, PD and motor limits are COPIED from
../policy/mj_sim.py (not imported, so that file can change without changing these results); additions here:
per-episode randomisation (floor friction, torso mass, kp/kd scale, command latency), contact-force logging, a
kinematic helper that places the robot on flat feet, and a still-frame sheet renderer.

Joint order = hardware order (robot_params.JOINTS). Everything runs at 50 Hz commands, physics 200 Hz (dt 0.005,
same as the Isaac env) unless dt is given.
"""
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "policy"))
from standup import robot_params as P  # noqa: E402  (pure-python constants: joint order, kp/kd, effort, velocity)

# the G1 model of NVIDIA's GR00T-WholeBodyControl checkout (commit 1e1ec4f); GR00T_WBC_DIR (required) points at it
if not os.environ.get("GR00T_WBC_DIR"):
    raise ImportError("set GR00T_WBC_DIR to the GR00T-WholeBodyControl checkout (it holds the G1 MuJoCo model)")
XML = os.path.join(os.environ["GR00T_WBC_DIR"], "motionbricks/assets/skeletons/g1/g1_29dof_with_hand.xml")
JOINTS = P.JOINTS
DEFAULT = np.array(P.DEFAULT_ANGLES)
KP0 = np.array(P.KP)
KD0 = np.array(P.KD)
EFF = np.array(P.EFFORT, float)
VEL = np.array(P.VELOCITY)
SAT = np.array([{88: 180, 139: 180, 50: 70, 25: 35, 5: 7}[e] for e in P.EFFORT], float)
for _j, _n in enumerate(JOINTS):
    if "hip_yaw" in _n or _n == "waist_yaw_joint":
        SAT[_j] = 120
J = {n.replace("_joint", ""): i for i, n in enumerate(JOINTS)}
# waist roll / pitch: today's safety yaml (robot_tree/config/g1_limits_today.yaml) is +-0.262; stay inside it
WAIST_SAFE = 0.24


_NEAR = None
# face-down start pose: LYING_ANGLES with the arms abducted (shoulder roll +-0.45, elbow 0.3): arms down the sides, hands beside the hips
PRONE_ANGLES = np.array(P.LYING_ANGLES, float)
PRONE_ANGLES[[16, 23]] = [0.45, -0.45]
PRONE_ANGLES[[18, 25]] = 0.3


def _near_pairs(maxdist=3):
    global _NEAR
    if _NEAR is None:
        m0 = mujoco.MjSpec.from_file(XML).compile()
        par = m0.body_parentid
        def anc(b):
            out = [b]
            while out[-1] != 0:
                out.append(int(par[out[-1]]))
            return out
        A = {b: anc(b) for b in range(1, m0.nbody)}
        pairs = []
        for b1 in range(1, m0.nbody):
            for b2 in range(b1 + 1, m0.nbody):
                common = next(a for a in A[b1] if a in A[b2])
                dist = A[b1].index(common) + A[b2].index(common)
                n1, n2 = m0.body(b1).name, m0.body(b2).name
                same_hand = ("left_hand" in n1 and "left_hand" in n2) or ("right_hand" in n1 and "right_hand" in n2)
                if dist <= maxdist or same_hand:
                    pairs.append((n1, n2))
        _NEAR = pairs
    return _NEAR


def build_model(dt=0.005, floor_friction=1.0, self_collision=False):
    spec = mujoco.MjSpec.from_file(XML)
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            if self_collision:
                g.contype, g.conaffinity, g.condim = 3, 3, 3
            else:  # as mj_sim.py: robot geoms touch the floor only (mesh-hull self contacts chattered)
                g.contype, g.conaffinity, g.condim = 2, 1, 3
            g.friction = [0.8, 0.005, 0.0001]
    w = spec.worldbody
    fl = w.add_geom()
    fl.type = mujoco.mjtGeom.mjGEOM_PLANE
    fl.size = [0, 0, 0.05]
    fl.contype, fl.conaffinity, fl.condim = 1, 2, 3
    fl.friction = [floor_friction, 0.005, 0.0001]
    fl.rgba = [0.55, 0.6, 0.65, 1]
    li = w.add_light()
    li.pos = [0, 0, 4]
    li.dir = [0, 0, -1]
    li.diffuse = [0.8, 0.8, 0.8]
    spec.option.timestep = dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if self_collision:  # exclude bodies <= 3 links apart in the tree and finger-finger pairs (mesh hulls overlap at joints)
        for b1, b2 in _near_pairs():
            ex = spec.add_exclude()
            ex.bodyname1, ex.bodyname2 = b1, b2
    m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = 640, 480
    return m


class Sim:
    """One episode. rand: dict(friction, dmass, kp_scale[29], kd_scale[29], delay_steps) or None (nominal)."""

    def __init__(self, rand=None, dt=0.005):
        rand = rand or {}
        self.rand = rand
        # MuJoCo combines friction with max(geom1, geom2): robot geoms are 0.8, so a floor below 0.8 would be ignored.
        # Set robot geoms to the same value so the episode friction is the real one.
        fr = rand.get("friction", 1.0)
        # robot-robot contacts: env GSIM_SELFCOL=1 or rand["self_collision"] (policy/mj_sim.py has them off)
        sc = bool(rand.get("self_collision", os.environ.get("GSIM_SELFCOL", "0") == "1"))
        self.m = build_model(dt, fr, self_collision=sc)
        m = self.m
        hf = rand.get("hand_friction")  # optional: hands/wrists get at least this (e.g. rubber gloves); MuJoCo takes the max
        for g in range(m.ngeom):
            if m.geom_contype[g] in (2, 3):
                m.geom_friction[g, 0] = fr
                if hf is not None and any(k in m.body(m.geom_bodyid[g]).name for k in ("hand", "wrist")):
                    m.geom_friction[g, 0] = max(fr, hf)
        self.d = mujoco.MjData(m)
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in JOINTS])
        self.dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in JOINTS])
        hand = [i for i in range(m.njnt) if "hand" in m.joint(i).name]
        self.hand_q = np.array([m.jnt_qposadr[i] for i in hand])
        self.hand_d = np.array([m.jnt_dofadr[i] for i in hand])
        self.hand_tgt = np.zeros(len(hand))   # opt-in finger posture target (rad), default open = 0: unchanged behaviour; order: model joint order (left thumb0..2, middle0..1, index0..1, right ...)
        self.kp_true = KP0 * np.asarray(rand.get("kp_scale", np.ones(29)))
        self.kd_true = KD0 * np.asarray(rand.get("kd_scale", np.ones(29)))
        m.dof_armature[self.dadr] = np.array(P.ARMATURE)
        self.lo = m.jnt_range[[m.joint(j).id for j in JOINTS], 0] + 0.02
        self.hi = m.jnt_range[[m.joint(j).id for j in JOINTS], 1] - 0.02
        self.torso = m.body("torso_link").id
        self.pelvis = m.body("pelvis").id
        dm = rand.get("dmass", 0.0)
        if dm:
            b = self.torso
            s = (m.body_mass[b] + dm) / m.body_mass[b]
            m.body_mass[b] *= s
            m.body_inertia[b] *= s
        mujoco.mj_setConst(m, self.d)
        self.mass = float(m.body_subtreemass[1])
        self.n_sub = int(round(P.CONTROL_DT / m.opt.timestep))
        self.delay = int(rand.get("delay_steps", 0))  # physics steps between command and motor
        self.cmd_queue = []
        self.tau = np.zeros(29)
        self.tgt = None
        self.gain = np.ones(29)  # commanded kp multiplier (the player's choice), applied on top of SONIC kp
        self.dgain = np.ones(29)
        self.implicit_damping = rand.get("implicit_damping", True)
        self.floor_geom = m.ngeom - 1
        self.foot_bodies = {m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id}

    # ------------------------------------------------------------------ state set-up
    def reset_lying(self, rng, joint_noise=0.15, yaw=None, q_lying=None):
        """Same as mj_sim.Sim.reset_lying (supine), then 0.3 s settle holding the start pose."""
        d, m = self.d, self.m
        mujoco.mj_resetData(m, d)
        pitch = -math.pi / 2 + rng.uniform(-0.1, 0.1)
        roll = rng.uniform(-0.15, 0.15)
        yaw = rng.uniform(-math.pi, math.pi) if yaw is None else yaw
        q = np.zeros(4)
        qy, qp, qr, t = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(qy, [0, 0, 1], yaw)
        mujoco.mju_axisAngle2Quat(qp, [0, 1, 0], pitch)
        mujoco.mju_axisAngle2Quat(qr, [0, 0, 1], roll)
        mujoco.mju_mulQuat(t, qp, qr)
        mujoco.mju_mulQuat(q, qy, t)
        d.qpos[0:3] = [0, 0, 0.10]
        d.qpos[3:7] = q
        base = np.array(P.LYING_ANGLES) if q_lying is None else np.asarray(q_lying)
        qj = base + rng.uniform(-joint_noise, joint_noise, 29)
        d.qpos[self.qadr] = np.clip(qj, self.lo, self.hi)
        mujoco.mj_forward(m, d)
        hold = d.qpos[self.qadr].copy()
        for _ in range(int(0.3 / m.opt.timestep)):
            self._pd(hold)
            mujoco.mj_step(m, d)
        self.tgt = hold

    def reset_prone(self, rng, joint_noise=0.15, yaw=None, q_prone=None, arm_var=0.0, settle=1.0):
        """Opt-in face-down start (reset_lying is unchanged): pelvis x axis pointing DOWN (pitch +90 deg, the mirror of the
        supine start), arms in a natural fall pose (down the sides by default), joint noise on every joint, plus arm_var (rad,
        uniform +-) extra variation on the arm joints (shoulder pitch/roll, elbow); then `settle` s holding the start pose."""
        d, m = self.d, self.m
        mujoco.mj_resetData(m, d)
        pitch = math.pi / 2 + rng.uniform(-0.1, 0.1)
        roll = rng.uniform(-0.15, 0.15)
        yaw = rng.uniform(-math.pi, math.pi) if yaw is None else yaw
        q = np.zeros(4)
        qy, qp, qr, t = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(qy, [0, 0, 1], yaw)
        mujoco.mju_axisAngle2Quat(qp, [0, 1, 0], pitch)
        mujoco.mju_axisAngle2Quat(qr, [0, 0, 1], roll)
        mujoco.mju_mulQuat(t, qp, qr)
        mujoco.mju_mulQuat(q, qy, t)
        d.qpos[0:3] = [0, 0, 0.16]
        d.qpos[3:7] = q
        base = np.array(PRONE_ANGLES) if q_prone is None else np.asarray(q_prone)
        qj = base + rng.uniform(-joint_noise, joint_noise, 29)
        if arm_var:
            arm = np.r_[15, 16, 18, 22, 23, 25]            # shoulder pitch, roll, elbow of both arms
            qj[arm] += rng.uniform(-arm_var, arm_var, len(arm))
        d.qpos[self.qadr] = np.clip(qj, self.lo, self.hi)
        mujoco.mj_forward(m, d)
        hold = d.qpos[self.qadr].copy()
        for _ in range(int(settle / m.opt.timestep)):
            self._pd(hold)
            mujoco.mj_step(m, d)
        self.tgt = hold

    # ------------------------------------------------------------------ control
    def _pd(self, tgt, ff=None):
        d = self.d
        q, qd = d.qpos[self.qadr], d.qvel[self.dadr]
        tau = self.kp_true * self.gain * (tgt - q) - self.kd_true * self.dgain * qd
        if ff is not None:
            tau = tau + ff
        v = np.clip(qd, -VEL * (1 + EFF / SAT), VEL * (1 + EFF / SAT))
        hi = np.minimum(SAT * (1.0 - v / VEL), EFF)
        lo = np.maximum(SAT * (-1.0 - v / VEL), -EFF)
        tau = np.clip(tau, lo, hi)
        d.qfrc_applied[:] = 0
        if self.implicit_damping:
            # the damping part as MuJoCo joint damping (integrated implicitly: stable for the 1-2 kHz motor loop's kd, e.g.
            # damping mode kd 8 on a wrist), the stiffness part as applied force; a saturated joint gets the clipped total
            kd = self.kd_true * self.dgain
            sat = (tau <= lo + 1e-9) | (tau >= hi - 1e-9)
            self.m.dof_damping[self.dadr] = np.where(sat, 0.0, kd)
            d.qfrc_applied[self.dadr] = np.where(sat, tau, tau + kd * qd)
        else:
            d.qfrc_applied[self.dadr] = tau
        d.qfrc_applied[self.hand_d] = np.clip(2.0 * (self.hand_tgt - d.qpos[self.hand_q]) - 0.1 * d.qvel[self.hand_d], -1, 1)
        self.tau = tau

    def step(self, tgt, gain=None, dgain=None):
        """One 20 ms control tick with joint target tgt (clipped to the joint range)."""
        if gain is not None:
            self.gain = np.asarray(gain)
        if dgain is not None:
            self.dgain = np.asarray(dgain)
        tgt = np.clip(tgt, self.lo, self.hi)
        stats = {"fmax": 0.0, "fbody": 0.0, "taufrac": 0.0}
        for k in range(self.n_sub):
            self.cmd_queue.append(tgt)
            use = self.cmd_queue[0] if len(self.cmd_queue) > self.delay else self.cmd_queue[-1]
            if len(self.cmd_queue) > self.delay:
                self.cmd_queue.pop(0)
            self._pd(use)
            mujoco.mj_step(self.m, self.d)
            stats["taufrac"] = max(stats["taufrac"], float(np.max(np.abs(self.tau) / EFF)))
        f, fb = self.contact_forces()
        stats["fmax"], stats["fbody"] = f, fb
        self.tgt = tgt
        return stats

    def contact_forces(self):
        """(largest single-body normal force on the floor, largest non-foot body normal force), N."""
        d, m = self.d, self.m
        per = {}
        c6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b = m.geom_bodyid[c.geom1] if c.geom2 == self.floor_geom else m.geom_bodyid[c.geom2]
            mujoco.mj_contactForce(m, d, i, c6)
            per[b] = per.get(b, 0.0) + abs(c6[0])
        if not per:
            return 0.0, 0.0
        fb = max([v for b, v in per.items() if b not in self.foot_bodies] or [0.0])
        return max(per.values()), fb

    # ------------------------------------------------------------------ measurements
    def q(self):
        return self.d.qpos[self.qadr].copy()

    def dq(self):
        return self.d.qvel[self.dadr].copy()

    def pelvis_z(self):
        return float(self.d.qpos[2])

    def R(self):
        return self.d.xmat[self.pelvis].reshape(3, 3)

    def tilt_deg(self):
        return math.degrees(math.acos(max(-1.0, min(1.0, self.R()[2, 2]))))

    def gyro(self):
        return self.d.qvel[3:6].copy()  # body frame

    def grav_b(self):
        return self.R().T @ np.array([0, 0, -1.0])

    def com(self):
        return self.d.subtree_com[1].copy()


def place_on_feet(m, d, qadr, q29, yaw=0.0):
    """Kinematics only: root pose such that the left foot (ankle_roll_link) is level and its sole (frame z - 0.035) at z=0."""
    d.qpos[:] = 0
    d.qpos[3] = 1
    d.qpos[qadr] = q29
    mujoco.mj_kinematics(m, d)
    fb = m.body("left_ankle_roll_link").id
    Rf = d.xmat[fb].reshape(3, 3).copy()
    pf = d.xpos[fb].copy()
    # rotate the whole robot by Rf^T about the origin -> foot level; then shift
    Rroot = Rf.T
    qroot = np.zeros(4)
    mujoco.mju_mat2Quat(qroot, Rroot.flatten())
    d.qpos[3:7] = qroot
    d.qpos[0:3] = 0
    mujoco.mj_kinematics(m, d)
    pf = d.xpos[fb].copy()
    d.qpos[0:3] = -pf + np.array([0, 0, 0.035])
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    return d.qpos[0:7].copy()


def render_sheet(frames, path, cols=6, size=(320, 240)):
    from PIL import Image, ImageDraw
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (size[0] * cols, size[1] * rows), (255, 255, 255))
    for k, (img, label) in enumerate(frames):
        im = Image.fromarray(img).resize(size)
        ImageDraw.Draw(im).text((5, 5), label, fill=(0, 0, 0))
        sheet.paste(im, ((k % cols) * size[0], (k // cols) * size[1]))
    sheet.save(path)


class Camera:
    def __init__(self, m):
        self.r = mujoco.Renderer(m, 480, 640)

    def shot(self, sim, az=None, dist=None, elev=-12):
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [sim.d.qpos[0], sim.d.qpos[1], max(0.15, 0.6 * sim.d.qpos[2])]
        if az is None:  # side view of the robot: perpendicular to its heading (pelvis x axis projected)
            R = sim.d.xmat[sim.pelvis].reshape(3, 3)
            hx = R[:, 0] if np.hypot(R[0, 0], R[1, 0]) > 0.3 else R[:, 2]
            az = math.degrees(math.atan2(hx[1], hx[0])) + 90.0
        dist = dist or (1.3 + 1.2 * min(1.0, sim.d.qpos[2]))
        cam.distance, cam.azimuth, cam.elevation = dist, az, elev
        self.r.update_scene(sim.d, camera=cam)
        return self.r.render().copy()


def stance_calib(sim, q29):
    """(COM in the pelvis frame, Balancer error at this pose) for q29 placed on flat feet. Kinematics only; uses a scratch
    MjData so the simulation state is not touched."""
    from balance import Balancer
    m = sim.m
    d = mujoco.MjData(m)
    place_on_feet(m, d, sim.qadr, q29)
    mujoco.mj_forward(m, d)
    R = d.xmat[1].reshape(3, 3)
    com_b = R.T @ (d.subtree_com[1] - d.xpos[1])
    e = Balancer(com_pelvis=com_b, e_ref=np.zeros(2)).error(q29, d.qpos[3:7])
    return com_b, e
