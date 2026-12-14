"""Stress-test environment for the standing -> disturbance -> fall -> get-up loop (MuJoCo, CPU).

Opt-in only: nothing in gsim.py / hf_lib.py / player_core.py is changed. TripSim subclasses gsim.Sim and builds the same
model (copy of gsim.build_model) plus static extras that are parked far away until used:
  - N_BOX  obstacle boxes (trip): moved before an episode phase, never moving while the robot interacts with them,
  - N_BUMP small boxes (uneven floor) scattered around the start,
  - the floor plane can be tilted (slope +-3 deg), friction set per episode (0.4-1.0).
Disturbances act as external forces (mujoco xfrc_applied) so there are no impossible forces: pushes are capped in force and
duration and reported as impulse in N*s; the snag is a spring-damper tether on the swing foot capped in force.
"""
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
import numpy as np
import mujoco

SCRIPTED = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTED))
import gsim  # noqa: E402
from gsim import Sim, EFF, KP0, KD0, JOINTS  # noqa: E402

N_BOX = 3
N_BUMP = 16
PARK = np.array([60.0, 60.0, -1.0])
BOX_HALF = [0.03, 0.30, 0.04]      # obstacle box: half sizes (m); its top is set by the z of the body (max height 8 cm)
BUMP_HALF_Z = 0.02


def build_model_ext(dt=0.005, floor_friction=1.0, self_collision=False):
    """gsim.build_model + parked static extras (obstacle boxes and bumps). Geom order: ... plane, boxes, bumps."""
    spec = mujoco.MjSpec.from_file(gsim.XML)
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            if self_collision:
                g.contype, g.conaffinity, g.condim = 3, 3, 3
            else:
                g.contype, g.conaffinity, g.condim = 2, 1, 3
            g.friction = [0.8, 0.005, 0.0001]
    w = spec.worldbody
    fl = w.add_geom()
    fl.name = "trip_floor"
    fl.type = mujoco.mjtGeom.mjGEOM_PLANE
    fl.size = [0, 0, 0.05]
    fl.contype, fl.conaffinity, fl.condim = 1, 2, 3
    fl.friction = [floor_friction, 0.005, 0.0001]
    fl.rgba = [0.55, 0.6, 0.65, 1]
    shape_rng = np.random.default_rng(0)
    for i in range(N_BOX + N_BUMP):
        # obstacles / bumps are MOCAP bodies (static for physics, but their pose may change between phases; geoms moved in
        # body 0 would be missed by MuJoCo's static collision tree). Fixed shapes; the height is set by the pose (z shift).
        bd = w.add_body()
        bd.name = ("trip_box%d" % i) if i < N_BOX else ("trip_bump%d" % (i - N_BOX))
        bd.mocap = True
        bd.pos = PARK + np.array([3.0 * i, 0, 0])
        g = bd.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = BOX_HALF if i < N_BOX else [*shape_rng.uniform(0.04, 0.10, 2), BUMP_HALF_Z]
        g.contype, g.conaffinity, g.condim = 1, 2, 3
        g.friction = [floor_friction, 0.005, 0.0001]
        g.rgba = [0.8, 0.4, 0.2, 1]
    li = w.add_light()
    li.pos = [0, 0, 4]
    li.dir = [0, 0, -1]
    li.diffuse = [0.8, 0.8, 0.8]
    spec.option.timestep = dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if self_collision:
        for b1, b2 in gsim._near_pairs():
            ex = spec.add_exclude()
            ex.bodyname1, ex.bodyname2 = b1, b2
    m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = 640, 480
    return m


class TripSim(Sim):
    """gsim.Sim with obstacles / bumps / slope and external forces. Same API otherwise."""

    def __init__(self, rand=None, dt=0.005):
        orig = gsim.build_model
        gsim.build_model = build_model_ext      # Sim.__init__ calls the module-level name
        try:
            super().__init__(rand, dt)
        finally:
            gsim.build_model = orig
        m = self.m
        self.g_floor = m.geom("trip_floor").id
        self.floor_geom = self.g_floor
        self.b_box = [m.body("trip_box%d" % i).id for i in range(N_BOX)]
        self.b_bump = [m.body("trip_bump%d" % i).id for i in range(N_BUMP)]
        self.g_box = [int(np.nonzero(m.geom_bodyid == b)[0][0]) for b in self.b_box]
        self.g_bump = [int(np.nonzero(m.geom_bodyid == b)[0][0]) for b in self.b_bump]
        fr = (rand or {}).get("friction", 1.0)
        for g in self.g_box + self.g_bump:      # extras: same friction as the floor (robot geoms already carry fr)
            m.geom_friction[g, 0] = fr
        self.effects = []                        # active external effects: objects with .apply(sim)
        self.slope = (0.0, 0.0)
        self.b_pelvis, self.b_torso = self.pelvis, self.torso
        self.b_foot = {"left": m.body("left_ankle_roll_link").id, "right": m.body("right_ankle_roll_link").id}
        self.is_world = np.zeros(m.ngeom, bool)
        self.is_world[self.g_floor] = True
        self.is_world[self.g_box + self.g_bump] = True
        self.is_world[m.geom_bodyid == 0] = True
        for k in range(N_BOX):
            self.park_box(k)
        for k in range(N_BUMP):
            self._set_pose(self.b_bump[k], PARK + np.array([3.0 * (N_BOX + k), 0, 0]), [1, 0, 0, 0])

    def _set_pose(self, body, pos, quat):
        """pose of a mocap body: model (survives mj_resetData) and data."""
        m, d = self.m, self.d
        m.body_pos[body] = pos
        m.body_quat[body] = quat
        mid = int(m.body_mocapid[body])
        d.mocap_pos[mid] = pos
        d.mocap_quat[mid] = quat

    # --------------------------------------------------------------- environment shaping (call between episodes / phases)
    def set_slope(self, pitch_deg, roll_deg):
        """Tilt the floor plane: normal = R_y(pitch) R_x(roll) z. Positive pitch raises the +x side."""
        q1, q2, q = np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(q1, [0, 1, 0], math.radians(-pitch_deg))
        mujoco.mju_axisAngle2Quat(q2, [1, 0, 0], math.radians(roll_deg))
        mujoco.mju_mulQuat(q, q1, q2)
        self.m.geom_quat[self.g_floor] = q
        self.slope = (pitch_deg, roll_deg)

    def floor_height(self, x, y):
        pitch, roll = (math.radians(a) for a in self.slope)
        # plane through the origin with normal n: z = -(nx x + ny y)/nz
        n = np.zeros(3)
        mujoco.mju_rotVecQuat(n, [0, 0, 1], self.m.geom_quat[self.g_floor])
        return float(-(n[0] * x + n[1] * y) / n[2])

    def place_bumps(self, rng, n, hmax=0.04, radius=0.9, hmin=0.01, keep_clear=0.25):
        """n small boxes (top height hmin..hmax above the floor line, 8-20 cm footprint) scattered around the origin, random yaw.
        The start footprint is kept clear."""
        for k in range(N_BUMP):
            b = self.b_bump[k]
            if k >= n:
                self._set_pose(b, PARK + np.array([3.0 * (N_BOX + k), 0, 0]), [1, 0, 0, 0])
                continue
            while True:
                x, y = rng.uniform(-radius, radius, 2)
                if math.hypot(x, y) > keep_clear:
                    break
            h = rng.uniform(hmin, hmax)
            yq = np.zeros(4)
            mujoco.mju_axisAngle2Quat(yq, [0, 0, 1], rng.uniform(0, math.pi))
            self._set_pose(b, [x, y, self.floor_height(x, y) + h - BUMP_HALF_Z], yq)

    def place_box(self, k, center_xy, yaw, height):
        """Obstacle box k with its top `height` (<= 8 cm) above the local floor, centred at center_xy, long side across `yaw`."""
        assert 0.0 < height <= 2 * BOX_HALF[2] + 1e-9
        yq = np.zeros(4)
        mujoco.mju_axisAngle2Quat(yq, [0, 0, 1], yaw)
        self._set_pose(self.b_box[k], [center_xy[0], center_xy[1], self.floor_height(*center_xy) + height - BOX_HALF[2]], yq)
        self.box_top = height

    def park_box(self, k):
        self._set_pose(self.b_box[k], PARK + np.array([3.0 * k, 0, 0]), [1, 0, 0, 0])

    # --------------------------------------------------------------- stepping with external effects
    def sub_step(self):
        """One physics substep with the external effects applied. Caller has done sim._pd()."""
        d = self.d
        d.xfrc_applied[:] = 0
        for e in self.effects:
            e.apply(self)
        mujoco.mj_step(self.m, d)


class Push:
    """Constant force on a body for `dur` seconds from t0 (sim time). Force and duration are bounded by the generator."""

    def __init__(self, body, F_vec, t0, dur):
        self.body, self.F, self.t0, self.dur = body, np.asarray(F_vec, float), t0, dur
        self.J = float(np.linalg.norm(self.F) * dur)

    def active(self, t):
        return self.t0 <= t < self.t0 + self.dur

    def apply(self, sim):
        t = sim.d.time
        if self.active(t):
            sim.d.xfrc_applied[self.body, :3] += self.F


class Tether:
    """Snag: spring-damper pulling a foot towards a fixed world anchor (set at t0 from the foot position), force capped at
    fmax, active for `dur` seconds. Models a foot caught on cable/rug/edge, not a rigid weld."""

    def __init__(self, body, t0, dur, k=2500.0, c=60.0, fmax=250.0):
        self.body, self.t0, self.dur, self.k, self.c, self.fmax = body, t0, dur, k, c, fmax
        self.anchor = None
        self.fpeak = 0.0

    def active(self, t):
        return self.t0 <= t < self.t0 + self.dur

    def apply(self, sim):
        t = sim.d.time
        if not self.active(t):
            return
        p = sim.d.xpos[self.body]
        if self.anchor is None:
            self.anchor = p.copy()
        v = np.zeros(6)
        mujoco.mj_objectVelocity(sim.m, sim.d, mujoco.mjtObj.mjOBJ_BODY, self.body, v, 0)
        f = self.k * (self.anchor - p) - self.c * v[3:6]
        n = np.linalg.norm(f)
        if n > self.fmax:
            f = f * self.fmax / n
        self.fpeak = max(self.fpeak, float(np.linalg.norm(f)))
        sim.d.xfrc_applied[self.body, :3] += f


# ======================================================================================== disturbance generators
PUSH_J = (2.0, 30.0)         # N*s impulse range
PUSH_DUR = (0.05, 0.30)      # s
PUSH_FMAX = 350.0            # N, hard cap on the force (a person pushing hard)


def sample_push(rng, t0, sim, j_range=None, ang_deg=None):
    """Impulse of random direction (horizontal, small vertical part), magnitude and duration at pelvis or torso.
    J is drawn uniformly in j_range; F = J / dur, capped at PUSH_FMAX (the duration is lengthened if needed)."""
    jlo, jhi = j_range or PUSH_J
    J = float(rng.uniform(jlo, jhi))
    dur = float(rng.uniform(*PUSH_DUR))
    if J / dur > PUSH_FMAX:
        dur = J / PUSH_FMAX
    ang = float(rng.uniform(-math.pi, math.pi)) if ang_deg is None else math.radians(ang_deg)
    # direction in the robot's heading frame (so that "forward" push means towards where the robot faces)
    R = sim.R()
    yaw = math.atan2(R[1, 0], R[0, 0])
    dirw = np.array([math.cos(ang + yaw), math.sin(ang + yaw), float(rng.uniform(-0.1, 0.1))])
    dirw /= np.linalg.norm(dirw)
    where = "pelvis" if rng.uniform() < 0.5 else "torso"
    body = sim.b_pelvis if where == "pelvis" else sim.b_torso
    p = Push(body, dirw * (J / dur), t0, dur)
    p.info = {"kind": "push", "where": where, "J": round(J, 2), "dur": round(dur, 3), "F": round(J / dur, 1),
              "ang_deg": round(math.degrees(ang), 0), "dv_ms": round(J / sim.mass, 2)}
    return p


def sample_floor(rng, sim, slope_deg=3.0, fr=(0.4, 1.0), bumps=True, fr_on=True):
    """Floor variation: friction (applied to all world geoms + robot geoms like gsim does), slope, bump boxes. Returns info."""
    f = float(rng.uniform(*fr)) if fr_on else float((sim.rand or {}).get("friction", 1.0))
    m = sim.m
    for g in range(m.ngeom):
        if m.geom_contype[g] in (2, 3) or sim.is_world[g]:
            if sim.is_world[g] or m.geom_contype[g] in (2, 3):
                m.geom_friction[g, 0] = f
    pit, rol = float(rng.uniform(-slope_deg, slope_deg)), float(rng.uniform(-slope_deg, slope_deg))
    sim.set_slope(pit, rol)
    nb = int(rng.integers(6, N_BUMP + 1)) if bumps else 0
    sim.place_bumps(rng, nb)
    return {"friction": round(f, 2), "slope_pitch": round(pit, 1), "slope_roll": round(rol, 1), "bumps": nb}
