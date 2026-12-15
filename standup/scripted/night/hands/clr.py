"""Hand clearance (signed distance) monitor: per control tick, min distance of every hand geom (wrist_pitch / wrist_yaw / hand_* bodies) to the
floor and to every robot geom it can collide with (same pair filter as gsim: contype/conaffinity + the near-tree exclude list).
Floor: min z over the geom's hull vertices (exact for a plane). Robot pairs: mujoco.mj_geomDistance with a bounding-sphere prefilter.
Cost: hinge = integral of max(0, margin_pair - d) dt  (m s), margin_pair = min(margin, cap[pair]); cap = reference-stance distance (exempt by design).
usage: cl = Clr(margin=0.03, caps=None); rollout(..., probe=cl.probe); cl.result()"""
import numpy as np, mujoco
import hf_lib as H

_TOPO = {}


def topo(m):
    key = (m.ngeom, m.nbody, m.nexclude)
    if key in _TOPO:
        return _TOPO[key]
    body_hand = np.zeros(m.nbody, bool)
    for b in range(m.nbody):
        if any(k in m.body(b).name for k in H.HAND_BODY_KEYS):
            body_hand[b] = True
    gh = body_hand[m.geom_bodyid]
    gf = m.geom_bodyid == 0
    ex = set(int(s) for s in m.exclude_signature)
    hg = np.nonzero(gh)[0]
    rg = np.nonzero(~gf)[0]          # every non-floor geom, including the other hand (thumb against thumb)
    pairs = []
    for a in hg:
        for b in rg:
            ba, bb = int(m.geom_bodyid[a]), int(m.geom_bodyid[b])
            if ba == bb:
                continue
            if gh[b] and b < a:       # hand-hand pair once
                continue
            lo, hi = min(ba, bb), max(ba, bb)
            if (lo << 16) + hi in ex or (hi << 16) + lo in ex:       # exclude_signature = (body1 << 16) + body2
                continue
            if m.body_parentid[ba] == bb or m.body_parentid[bb] == ba:      # parent-child pairs are never collided by MuJoCo
                continue
            if not ((m.geom_contype[a] & m.geom_conaffinity[b]) or (m.geom_contype[b] & m.geom_conaffinity[a])):
                continue
            pairs.append((int(a), int(b)))
    # hand geoms vs the floor: contype filter
    fg = np.nonzero(gf)[0]
    fl = [int(a) for a in hg if any((m.geom_contype[a] & m.geom_conaffinity[f]) or (m.geom_contype[f] & m.geom_conaffinity[a]) for f in fg)]
    # hull vertices of hand geoms that collide with the floor (all vertices; boxes: corners)
    vg, vv = [], []
    for g in fl:
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            me = m.geom_dataid[g]
            a, n = m.mesh_vertadr[me], m.mesh_vertnum[me]
            v = m.mesh_vert[a:a + n].copy()
        else:
            s = m.geom_size[g]
            v = np.array([[x, y, z] for x in (-s[0], s[0]) for y in (-s[1], s[1]) for z in (-s[2], s[2])])
        vg.append(g); vv.append(v)
    names = {int(g): m.body(m.geom_bodyid[g]).name.replace('_link', '') for g in range(m.ngeom)}
    T = dict(pairs=pairs, A=np.array([p[0] for p in pairs]), B=np.array([p[1] for p in pairs]), pset=set(pairs), vg=vg, vv=vv, names=names, rb=m.geom_rbound.copy())
    _TOPO[key] = T
    return T


class Clr:
    def __init__(self, margin=0.03, caps=None, t_end=None, keep_log=True, margin_s=None, t_lo=0.0):
        self.t_lo = t_lo
        self.margin = margin
        self.margin_s = margin if margin_s is None else margin_s
        self.caps = caps or {}
        self.t_end = t_end
        self.hf = 0.0; self.hs = 0.0
        self.dmin_f = 9.9; self.dmin_s = 9.9
        self.pair_hinge = {}
        self.pair_dmin = {}
        self.log = []
        self.keep_log = keep_log
        self.last = {}

    def measure(self, sim):
        """-> (d_floor, {pairname: dist}) with pair dist only for pairs within 2 x margin (others omitted)"""
        m, d = sim.m, sim.d
        T = topo(m)
        df = 9.9
        self.dfb = {}
        for g, v in zip(T['vg'], T['vv']):
            z = d.geom_xpos[g][2] + v @ d.geom_xmat[g].reshape(3, 3)[2]
            zm = float(z.min())
            df = min(df, zm)
            nm = m.body(m.geom_bodyid[g]).name.replace('_link', '')
            if zm < self.dfb.get(nm, 9.9):
                self.dfb[nm] = zm
        out = {}
        dm = 2 * max(self.margin, self.margin_s) + 0.02
        fromto = np.zeros(6)
        xp, rb = d.geom_xpos, T['rb']
        names = T['names']
        c = np.linalg.norm(xp[T['A']] - xp[T['B']], axis=1) - rb[T['A']] - rb[T['B']]
        for ii in np.nonzero(c <= dm)[0]:
            a, b = T['pairs'][ii]
            dist = mujoco.mj_geomDistance(m, d, a, b, dm, fromto)
            k = names[a] + '|' + names[b]
            if dist < out.get(k, 9.9):
                out[k] = float(dist)
        # penetration depth (mj_geomDistance saturates at 0): from the active contacts of the last step
        n = d.ncon
        if n:
            g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
            for i in range(n):
                a, b = int(g1[i]), int(g2[i])
                if (a, b) in T['pset'] or (b, a) in T['pset']:
                    k = names[a] + '|' + names[b] if (a, b) in T['pset'] else names[b] + '|' + names[a]
                    out[k] = min(out.get(k, 9.9), float(d.contact.dist[i]))
        return df, out

    def probe(self, sim, t, cmd):
        if t < self.t_lo:
            return
        df, ds = self.measure(sim)
        dt = 0.02
        self.dmin_f = min(self.dmin_f, df)
        mf = self.margin
        if self.t_end is None or t <= self.t_end:
            self.hf += max(0.0, mf - df) * dt
        for k, v in ds.items():
            mp = min(self.margin_s, self.caps.get(k, self.margin_s))
            self.dmin_s = min(self.dmin_s, v)
            self.pair_dmin[k] = min(self.pair_dmin.get(k, 9.9), v)
            if (self.t_end is None or t <= self.t_end) and v < mp:
                h = (mp - v) * dt
                self.hs += h
                self.pair_hinge[k] = self.pair_hinge.get(k, 0.0) + h
        if self.keep_log:
            ds2 = dict(ds)
            for k, v in self.dfb.items():
                if v < self.margin:
                    ds2['floor|' + k] = v
            self.log.append((t, df, ds2))
        self.last = ds
        self.last_dfb = self.dfb

    def result(self):
        return dict(hf=self.hf, hs=self.hs, dmin_f=self.dmin_f, dmin_s=self.dmin_s, pair_hinge=self.pair_hinge, pair_dmin=self.pair_dmin)
