"""Round 3: signed-distance clearance of the Dex3 hand geoms (hand_*, wrist_pitch, wrist_yaw bodies) per control tick.
d_min(tick) = min over (hand geom, allowed other geom) of mj_geomDistance; the other geoms are the floor/boxes/bumps ("floor") and the
robot's own non-hand geoms ("self", only pairs MuJoCo would collide: contype/conaffinity, not the same / parent-child body, not excluded).
hinge = sum over ticks of max(0, margin - d_min) * dt   (m*s; margin 0.03 m).  Separate floor / self parts and a pre/post-fire split.
"""
import numpy as np
import mujoco

HAND_KEYS = ("wrist_pitch", "wrist_yaw", "hand")


class ClearMon:
    def __init__(self, sim, margin=0.03, dt=0.02, cull=0.12):
        m = sim.m
        self.sim, self.m, self.margin, self.dt, self.cull = sim, m, margin, dt, cull
        hb = np.array([any(k in m.body(b).name for k in HAND_KEYS) for b in range(m.nbody)])
        self.hb = hb
        isw = np.asarray(sim.is_world)
        self.gh = np.array([g for g in range(m.ngeom) if hb[m.geom_bodyid[g]] and not isw[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH])
        self.gw = np.array([g for g in range(m.ngeom) if isw[g] and m.geom_contype[g] != 0 or (isw[g] and m.geom_conaffinity[g] != 0)])
        sig = set(int(s) for s in m.exclude_signature[:m.nexclude]) if m.nexclude else set()
        self.pairs_self = []
        for h in self.gh:
            bh = int(m.geom_bodyid[h])
            for g in range(m.ngeom):
                if isw[g] or hb[m.geom_bodyid[g]]:
                    continue
                bg = int(m.geom_bodyid[g])
                if bg == bh or bg == 0:
                    continue
                if not ((m.geom_contype[h] & m.geom_conaffinity[g]) or (m.geom_contype[g] & m.geom_conaffinity[h])):
                    continue
                b1, b2 = min(bh, bg), max(bh, bg)
                if (b1 << 16) + b2 in sig:
                    continue
                if m.body_parentid[bh] == bg or m.body_parentid[bg] == bh:
                    continue
                self.pairs_self.append((int(h), g))
        self.ph = np.array([p[0] for p in self.pairs_self]); self.pg = np.array([p[1] for p in self.pairs_self])
        self.rb = m.geom_rbound
        self.gw_plane = [int(g) for g in self.gw if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
        wp = [(int(h), int(g)) for h in self.gh for g in self.gw if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
        self.wh = np.array([p[0] for p in wp], int); self.wg = np.array([p[1] for p in wp], int)
        self.ft = np.zeros(6)
        self.reset()

    def reset(self):
        self.h_floor = 0.0
        self.h_self = 0.0
        self.h_floor_pre = 0.0
        self.h_self_pre = 0.0
        self.dmin = 9.9
        self.n = 0
        self.n_fix = 0
        self.fired = False
        self.log = []

    def _wv(self, g):
        m, d = self.m, self.sim.d
        me = m.geom_dataid[g]
        a, n = m.mesh_vertadr[me], m.mesh_vertnum[me]
        v = m.mesh_vert[a:a + n]
        v = v[::max(1, n // 300)]
        return d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T

    def _dist(self, h, g, cap):
        """mj_geomDistance; MuJoCo 3.11 returns an exact 0.0 for some well-separated mesh pairs (GJK failure, vertex distance 9-12 cm while no contact):
        such a 0.0 is replaced by the vertex-set distance when that is > 1 cm (a real touch keeps 0.0; the contact monitors t_floor/t_self cover it)."""
        v = mujoco.mj_geomDistance(self.m, self.sim.d, int(h), int(g), cap, self.ft)
        if v == 0.0 and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and self.m.geom_type[h] == mujoco.mjtGeom.mjGEOM_MESH:
            A, B = self._wv(h), self._wv(g)
            dv = float(np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1).min()))
            if dv > 0.01:
                self.n_fix += 1
                return dv
        return v

    def measure(self):
        """(d_floor, d_self) minimum signed distances now (capped at cull)."""
        d, m = self.sim.d, self.m
        cap = self.cull
        c = d.geom_xpos
        # world geoms (floor plane, boxes, bumps): bounding-sphere cull for the boxes; the plane is cheap and always evaluated
        df = cap
        for g in self.gw_plane:
            for h in self.gh:
                v = mujoco.mj_geomDistance(m, d, int(h), int(g), cap, self.ft)
                if v < df:
                    df = v
                    self._arg_f = (int(h), int(g))
        if len(self.wh):
            dist = np.linalg.norm(c[self.wh] - c[self.wg], axis=1) - self.rb[self.wh] - self.rb[self.wg]
            for i in np.nonzero(dist < cap)[0]:
                v = mujoco.mj_geomDistance(m, d, int(self.wh[i]), int(self.wg[i]), cap, self.ft)
                if v < df:
                    df = v
                    self._arg_f = (int(self.wh[i]), int(self.wg[i]))
        ds = cap
        if len(self.ph):
            dist = np.linalg.norm(c[self.ph] - c[self.pg], axis=1) - self.rb[self.ph] - self.rb[self.pg]
            for i in np.nonzero(dist < cap)[0]:
                v = self._dist(self.ph[i], self.pg[i], cap)
                if v < ds:
                    ds = v
                    self._arg_s = (int(self.ph[i]), int(self.pg[i]))
        return float(df), float(ds)

    def tick(self, fired=None):
        df, ds = self.measure()
        if fired is not None:
            self.fired = fired
        dm = min(df, ds)
        if dm < self.dmin:
            a = getattr(self, "_arg_f" if df <= ds else "_arg_s", None)
            self.dmin_pair = None if a is None else (self.m.body(self.m.geom_bodyid[a[0]]).name, self.m.body(self.m.geom_bodyid[a[1]]).name, round(dm, 4), self.n)
        self.dmin = min(self.dmin, dm)
        hf = max(0.0, self.margin - df) * self.dt
        hs = max(0.0, self.margin - ds) * self.dt
        self.h_floor += hf
        self.h_self += hs
        if not self.fired:
            self.h_floor_pre += hf
            self.h_self_pre += hs
        self.n += 1
        return df, ds

    def summary(self):
        # the per-tick hinge uses min over pairs separately for floor and self (a tick can count both)
        return {"h_floor": round(self.h_floor, 5), "h_self": round(self.h_self, 5), "h_total": round(self.h_floor + self.h_self, 5),
                "h_post": round(self.h_floor + self.h_self - self.h_floor_pre - self.h_self_pre, 5),
                "dmin": round(self.dmin, 4), "n_fix": self.n_fix, "dmin_pair": getattr(self, "dmin_pair", None)}
