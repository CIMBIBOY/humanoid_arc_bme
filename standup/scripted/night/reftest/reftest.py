"""Isaac reference test: does a Dex3 hand of the G1 touch / come too close to the hips, the other hand, the body or the floor?

Kinematic, no dynamics.  Every tick the articulation root pose and the 29 motor + 14 Dex3 joint positions are SET in Isaac Sim (gravity
off, self-collision off, drive targets = positions, velocities 0), the physics world steps once, and the PhysX link transforms are read
(this is Isaac's own forward kinematics).  Distances are then computed between the SAME collider meshes PhysX would use (the USD collision
meshes of the G1 asset + the shared helper isaac_common/colliders.py, which adds the hip/thigh/arm/waist/ankle colliders the asset lacks):
the convex hull of every collider is posed with the PhysX link transform and the exact separation distance is found with GJK
(convex.py).  Overlapping pairs get a negative distance = -(upper bound of the penetration depth, SAT over the facet normals).
PhysX contact reports are NOT used: robot-vs-robot contacts do not show up in them in this setup (reported by the get-up agent).

Inputs (exactly one):  --log runner_log.npz | --plan plan.npz | --clip isaac_clip.npz | --synth hip|hands|none
Outputs: JSON (--out) with per-tick min distances per category and per-phase summary; a table on stdout; exit code 1 if any hand-hip or
hand-hand tick is in contact (< --contact-mm, default 5 mm), 0 otherwise.

    py.sh reftest.py --log standup/robot_logs/2026-12-14/getup_run_20261214_195728.npz --plan getup_back_i2 --out r.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = Path(os.environ.get("IG_TREE", "/home/satiadmin/isaacsim/wt_night_front"))
STANDUP = TREE / "standup"

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--log", help="real-robot runner log npz (t, q, quat, phase, foreign_lowcmd, meta['phases'])")
g.add_argument("--plan", help="get-up plan npz (q_ref rows at 50 Hz): path or name in standup/scripted/traj/")
g.add_argument("--clip", help="Isaac clip npz (qpos (T,50) = root pos + quat wxyz + 43 joints, joint_names)")
g.add_argument("--synth", choices=["hip", "hands", "none"], help="synthetic control: hand on the hip / hands together / standing default")
ap.add_argument("--plan-name", default="", help="with --log: plan used to label sit-up/tuck/squat/rise/stand (e.g. getup_back_i2)")
ap.add_argument("--root-log", default="", help="with --plan: runner log supplying root quat/height (aligned by q_cmd matching); else joint-space only")
ap.add_argument("--use", default="q", choices=["q", "q_cmd"], help="--log: measured joints (default) or commanded")
ap.add_argument("--out", default="", help="JSON output path (default reftest_<input>.json next to this file)")
ap.add_argument("--contact-mm", type=float, default=5.0)
ap.add_argument("--near-mm", type=float, default=20.0)
ap.add_argument("--stride", type=int, default=1, help="evaluate every n-th tick")
ap.add_argument("--max-ticks", type=int, default=0)
ap.add_argument("--rebuild-hulls", action="store_true")
ap.add_argument("--selftest", action="store_true", help="also check the PhysX link transforms against the USD at q=0")
args = ap.parse_args()
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(HERE))

from humanoid_arc_bme.isaac.app import make_app  # noqa: E402  (Kit must start before numpy/scipy are imported)
app = make_app("reftest", lidar=False)

import numpy as np  # noqa: E402

CAV = "joint-space/kinematic test of a convex-hull proxy of PhysX's own collider meshes; Dex3 fingers fixed at their default (open) pose unless the input has them"
CATS = ("hip", "hand", "torso", "legs", "arm")
SIDES = ("left", "right")
HIP_BODIES = [f"{s}_hip_{j}_link" for s in SIDES for j in ("pitch", "roll", "yaw")] + ["pelvis"]
HAND_FINGERS = ["index_0", "index_1", "middle_0", "middle_1", "thumb_0", "thumb_1", "thumb_2"]


def hand_bodies(s):
    return [f"{s}_hand_{f}_link" for f in HAND_FINGERS] + [f"{s}_hand_palm_link", f"{s}_wrist_yaw_link"]


def role_of(body):
    for s in SIDES:
        if body in hand_bodies(s):
            return f"hand_{s}"
        if body.startswith(s + "_shoulder") or body == f"{s}_elbow_link":
            return f"uparm_{s}"
        if body in (f"{s}_wrist_roll_link", f"{s}_wrist_pitch_link"):
            return f"forearm_{s}"
        if body in (f"{s}_knee_link", f"{s}_ankle_pitch_link", f"{s}_ankle_roll_link"):
            return "legs"
    if body in HIP_BODIES:
        return "hip"
    if body in ("torso_link", "waist_yaw_link", "waist_roll_link"):
        return "torso"
    return "other"


# ------------------------------------------------------------------------------------------------------------------ Isaac side
class Ctx:
    pass


def build_ctx():
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from humanoid_arc_bme.isaac import g1_model as M
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS
    from humanoid_arc_bme.robots.assets import G1_29DOF_USD
    from convex import hull

    c = Ctx()
    world = World(physics_dt=1.0 / 200, rendering_dt=1.0 / 200, stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()
    prim_path = "/World/Robot"
    prim = stage.DefinePrim(prim_path, "Xform")
    prim.GetReferences().AddReference(str(G1_29DOF_USD))
    sys.path.insert(0, str(STANDUP / "scripted" / "night" / "isaac_common"))
    import colliders as COL
    COL.add_extra_colliders(stage, prim_path, verbose=False)
    bodies = {p.GetName(): p for p in stage.Traverse() if str(p.GetPath()).startswith(prim_path) and p.HasAPI(UsdPhysics.RigidBodyAPI)}
    cache = HERE / "_cache" / "hulls.npz"
    parts = []
    cached = None
    if cache.exists() and not args.rebuild_hulls:
        cached = np.load(cache, allow_pickle=True)
    store = {}
    xc = UsdGeom.XformCache()
    for bn, b in bodies.items():
        Mb_inv = xc.GetLocalToWorldTransform(b).GetInverse()
        k = 0
        for d in Usd.PrimRange(b, Usd.TraverseInstanceProxies()):
            if not d.HasAPI(UsdPhysics.CollisionAPI):
                continue
            key = f"{bn}#{k}"
            k += 1
            if cached is not None and key + "/p" in cached.files:
                V, N, P = cached[key + "/v"], cached[key + "/n"], cached[key + "/p"]
            else:
                Mrel = xc.GetLocalToWorldTransform(d) * Mb_inv
                if d.IsA(UsdGeom.Mesh):
                    pts = np.array(UsdGeom.Mesh(d).GetPointsAttr().Get(), dtype=np.float64)
                elif d.IsA(UsdGeom.Cube):
                    s = float(d.GetAttribute("size").Get()) / 2
                    pts = np.array([[x, y, z] for x in (-s, s) for y in (-s, s) for z in (-s, s)])
                elif d.IsA(UsdGeom.Sphere):
                    r = float(d.GetAttribute("radius").Get())
                    u = np.random.default_rng(0).normal(size=(400, 3)); pts = r * u / np.linalg.norm(u, axis=1, keepdims=True)
                else:
                    print("[reftest] skipping collider", d.GetPath(), d.GetTypeName(), flush=True)
                    continue
                m = np.array([[Mrel[i][j] for j in range(4)] for i in range(4)])        # row-vector convention
                pts = pts @ m[:3, :3] + m[3, :3]
                V, N = hull(pts)
                rr = np.random.default_rng(0)
                P = np.vstack([V, pts[rr.choice(len(pts), size=min(len(pts), 6000), replace=False)]])
            store[key + "/v"], store[key + "/n"], store[key + "/p"] = V, N, P
            ctr = 0.5 * (V.min(0) + V.max(0))
            parts.append(dict(body=bn, key=key, V=V, N=N, P=P, c=ctr, r=float(np.linalg.norm(V - ctr, axis=1).max()), role=role_of(bn)))
    if cached is None or args.rebuild_hulls:
        cache.parent.mkdir(exist_ok=True)
        np.savez_compressed(cache, **store)
    # authored body world transforms (for --selftest)
    c.usd_pose = {bn: np.array([[xc.GetLocalToWorldTransform(b)[i][j] for j in range(4)] for i in range(4)]) for bn, b in bodies.items()}
    # joint limits: the logged / clip poses are what the real robot (or a physics run) reached, so the kinematic test must not clamp them to the USD
    # limits. Record the USD limits (for the report) and open every revolute limit to +-4 pi before the physics view is built.
    c.usd_limits = {}
    for p in stage.Traverse():
        if str(p.GetPath()).startswith(prim_path) and p.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(p)
            c.usd_limits[p.GetName()] = (np.deg2rad(float(j.GetLowerLimitAttr().Get())), np.deg2rad(float(j.GetUpperLimitAttr().Get())))
            j.GetLowerLimitAttr().Set(-720.0)
            j.GetUpperLimitAttr().Set(720.0)
    from pxr import PhysxSchema
    for p in stage.Traverse():                                  # no robot link may push another (also not before the first step)
        if str(p.GetPath()).startswith(prim_path) and p.HasAPI(UsdPhysics.ArticulationRootAPI):
            PhysxSchema.PhysxArticulationAPI.Apply(p).CreateEnabledSelfCollisionsAttr().Set(False)
        if str(p.GetPath()).startswith(prim_path) and p.HasAPI(UsdPhysics.CollisionAPI) and not p.IsInstanceProxy():
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr().Set(False)
    world.reset()
    art = Articulation(prim_paths_expr=prim_path, name="g1_reftest")
    art.initialize()
    art.set_enabled_self_collisions(np.array([False]))
    try:
        world.get_physics_context().set_gravity(0.0)
    except Exception as e:  # noqa: BLE001
        print("[reftest] gravity:", e)
    names = list(art.dof_names)
    c.world, c.art, c.parts, c.names = world, art, parts, names
    c.i_motor = np.array([names.index(n) for n in MOTOR_JOINTS])
    c.i_hand = {"left": np.array([names.index(n) for n in LEFT_HAND_JOINTS]), "right": np.array([names.index(n) for n in RIGHT_HAND_JOINTS])}
    c.hand_default = {"left": np.array(M.default_pose(LEFT_HAND_JOINTS)), "right": np.array(M.default_pose(RIGHT_HAND_JOINTS))}
    c.motor_default = np.array(M.default_pose(MOTOR_JOINTS))
    c.motor_names, c.lh_names, c.rh_names = list(MOTOR_JOINTS), list(LEFT_HAND_JOINTS), list(RIGHT_HAND_JOINTS)
    mt = getattr(art._physics_view, "shared_metatype", None)
    c.link_names = list(mt.link_names) if mt is not None and hasattr(mt, "link_names") else list(art.body_names)
    c.link_idx = {n: i for i, n in enumerate(c.link_names)}
    c.limits = np.array([c.usd_limits.get(n, (-np.inf, np.inf)) for n in names])
    print(f"[reftest] {len(parts)} collider hulls on {len(bodies)} bodies; roles:", {r: sum(p['role'] == r for p in parts) for r in sorted({p['role'] for p in parts})}, flush=True)
    miss = [b for b in HIP_BODIES + hand_bodies("left") + hand_bodies("right") + ["torso_link"] if not any(p["body"] == b for p in parts)]
    if miss:
        print("[reftest] WARNING: no collider for", miss, flush=True)
    c.missing = miss
    return c


def set_pose(c, q29, fl, fr, root_pos, root_quat):
    n = len(c.names)
    q = np.zeros(n)
    q[c.i_motor] = q29
    q[c.i_hand["left"]] = fl
    q[c.i_hand["right"]] = fr
    c.art.set_world_poses(np.asarray(root_pos, float)[None], np.asarray(root_quat, float)[None])
    c.art.set_joint_positions(q[None])
    c.art.set_joint_velocities(np.zeros((1, n)))
    c.art.set_joint_position_targets(q[None])
    c.art.set_linear_velocities(np.zeros((1, 3))); c.art.set_angular_velocities(np.zeros((1, 3)))
    c.world.step(render=False)
    tf = np.asarray(c.art._physics_view.get_link_transforms())[0]            # (links, 7): xyz, quat xyzw
    qj = np.asarray(c.art.get_joint_positions())[0]
    ej = np.abs(qj - q)
    c.last_err_joint = (c.names[int(ej.argmax())], float(q[int(ej.argmax())]), float(qj[int(ej.argmax())]))
    return tf, float(ej.max())


def quat_to_R(qxyzw):
    x, y, z, w = qxyzw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ------------------------------------------------------------------------------------------------------------------ geometry
def prepare(c):
    from convex import gjk_distance, penetration_depth_ub
    c.gjk, c.pen = gjk_distance, penetration_depth_ub
    c.by_role = {}
    for i, p in enumerate(c.parts):
        c.by_role.setdefault(p["role"], []).append(i)
    c.by_body = {}
    for i, p in enumerate(c.parts):
        c.by_body.setdefault(p["body"], []).append(i)
    c.part_link = np.array([c.link_idx[p["body"]] for p in c.parts])
    c.cat_roles = {}
    for s in SIDES:
        o = "right" if s == "left" else "left"
        c.cat_roles[s] = {"hip": ["hip"], "hand": [f"hand_{o}"], "torso": ["torso"], "legs": ["legs"],
                          "arm": [f"uparm_{s}", f"uparm_{o}", f"forearm_{o}"]}


class Tick:
    """Posed hulls of one tick (lazy)."""

    def __init__(self, c, tf):
        self.c, self.R, self.p, self.W, self.C = c, {}, tf[:, :3], {}, {}
        self.tf = tf

    def rot(self, li):
        if li not in self.R:
            self.R[li] = quat_to_R(self.tf[li, 3:7])
        return self.R[li]

    def verts(self, i):
        if i not in self.W:
            li = self.c.part_link[i]
            self.W[i] = self.c.parts[i]["V"] @ self.rot(li).T + self.p[li]
        return self.W[i]

    def cen(self, i):
        if i not in self.C:
            li = self.c.part_link[i]
            self.C[i] = self.rot(li) @ self.c.parts[i]["c"] + self.p[li]
        return self.C[i]


def min_dist(c, T, A_idx, B_idx):
    """Exact minimum separation (m, negative = penetration upper bound) between two sets of parts; branch and bound on bounding spheres."""
    cand = []
    for a in A_idx:
        ca, ra = T.cen(a), c.parts[a]["r"]
        for b in B_idx:
            lb = max(np.linalg.norm(ca - T.cen(b)) - ra - c.parts[b]["r"], 0.0)
            cand.append((lb, a, b))
    cand.sort()
    best, arg = np.inf, None
    for lb, a, b in cand:
        if lb >= best and lb > 0:
            break
        d, _, _ = c.gjk(T.verts(a), T.verts(b))
        if d == 0.0:
            ax = np.vstack([c.parts[a]["N"] @ T.rot(c.part_link[a]).T, c.parts[b]["N"] @ T.rot(c.part_link[b]).T])
            d = -c.pen(T.verts(a), T.verts(b), ax)
            if d == 0.0:
                d = -1e-6
        if d < best:
            best, arg = d, (a, b)
    return best, arg


def mesh_check(c, tf, side, cat):
    """Worst pair of `cat` for hand `side` at this tick: hull distance (mm) and the distance between the raw collider-mesh point clouds (mm, ~ surface
    distance within the vertex spacing; it cannot go below the surface-to-surface gap, so it shows how much of a hull overlap is the hull's own slack)."""
    from scipy.spatial import cKDTree
    T = Tick(c, tf)
    hp = c.by_role[f"hand_{side}"]
    tgt = [i for r in c.cat_roles[side][cat] for i in c.by_role.get(r, [])]
    d, arg = min_dist(c, T, hp, tgt)
    if arg is None:
        return None
    a, b = arg
    pa = c.parts[a]["P"] @ T.rot(c.part_link[a]).T + T.p[c.part_link[a]]
    pb = c.parts[b]["P"] @ T.rot(c.part_link[b]).T + T.p[c.part_link[b]]
    dm = float(cKDTree(pb).query(pa)[0].min())
    return dict(pair=f"{c.parts[a]['body']}|{c.parts[b]['body']}", hull_mm=d * 1000, mesh_points_mm=dm * 1000)


def eval_tick(c, tf, floor_mode_height=True):
    T = Tick(c, tf)
    out = {}
    for s in SIDES:
        hp = [i for r in (f"hand_{s}",) for i in c.by_role.get(r, [])]
        for cat in CATS:
            tgt = [i for r in c.cat_roles[s][cat] for i in c.by_role.get(r, [])]
            d, arg = min_dist(c, T, hp, tgt)
            out[f"{cat}_{s}"] = (d, f"{c.parts[arg[0]]['body'].replace('_link','')}|{c.parts[arg[1]]['body'].replace('_link','')}" if arg else "")
        out[f"zmin_{s}"] = float(min(T.verts(i)[:, 2].min() for i in hp))
    out["zmin_body"] = float(min(T.verts(i)[:, 2].min() for i in range(len(c.parts))))        # lowest point of the whole robot = the floor
    return out


# ------------------------------------------------------------------------------------------------------------------ inputs
def load_plan(spec):
    p = Path(spec)
    if not p.exists():
        p = STANDUP / "scripted" / "traj" / (spec if spec.endswith(".npz") else spec + ".npz")
    return np.load(p, allow_pickle=True), p


def align_rows(q_cmd, q_ref, start=0):
    """Monotone greedy match of commanded rows to plan rows (a tick may stay on, or skip a few, plan rows)."""
    rows, r = [], start
    for q in q_cmd:
        lo, hi = r, min(r + 4, len(q_ref))
        r = lo + int(np.argmin(np.abs(q_ref[lo:hi] - q).sum(1)))
        rows.append(r)
    return np.array(rows)


def traj_from_log(path, plan_name):
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    names = meta["phases"]
    ph = d["phase"].astype(int)
    pn = [names[i] if 0 <= i < len(names) else f"code{i}" for i in ph]
    T = len(ph)
    labels = []
    rows = np.full(T, -1)
    plan = None
    if plan_name:
        plan, _ = load_plan(plan_name)
        pol = [i for i in range(T) if pn[i] == "POLICY"]
        lin = np.minimum(np.arange(len(pol)), len(plan["q_ref"]) - 1)        # the plan runs 1 row per 50 Hz tick from the first POLICY tick
        rows[pol] = lin
        grd = align_rows(d["q_cmd"][pol], plan["q_ref"])
        res_lin = float(np.abs(d["q_cmd"][pol] - plan["q_ref"][lin]).mean())
        res_grd = float(np.abs(d["q_cmd"][pol] - plan["q_ref"][grd]).mean())
    for i in range(T):
        if pn[i] in ("PRECHECK", "RAMP"):
            labels.append("ramp")
        elif pn[i] == "POLICY":
            labels.append(str(plan["phase_names"][int(plan["phase"][rows[i]])]) if plan is not None else "policy")
        elif pn[i] == "HOLD_FOR_SONIC":
            labels.append("hold")
        else:
            labels.append("sonic")
    foreign = np.where(d["foreign_lowcmd"] > 0)[0]
    info = {"runner_phases": {k: int(pn.count(k)) for k in dict.fromkeys(pn)}, "first_foreign_lowcmd_tick": int(foreign[0]) if len(foreign) else None,
            "last_sent_tick": int(np.where(d["sent"])[0][-1]) if d["sent"].any() else None, "plan_rows_aligned": int((rows >= 0).sum()),
            "plan_row_range": [int(rows[rows >= 0].min()), int(rows[rows >= 0].max())] if (rows >= 0).any() else None,
            "plan_len": int(len(plan["q_ref"])) if plan is not None else None,
            "plan_align": ({"mean_abs_qcmd_minus_qref_linear_rad": res_lin, "mean_abs_greedy_rad": res_grd, "policy_ticks": int(len(pol))} if plan is not None else None), "log_height_first_last": [float(d["height"][0]), float(d["height"][-1])]}
    h = np.nan_to_num(d["height"], nan=0.8)
    return dict(t=d["t"] - d["t"][0], q=d[args.use].astype(float), fl=None, fr=None, quat=np.nan_to_num(d["quat"], nan=0.0), height=h,
                labels=labels, rows=rows, info=info, kind="log", root=True)


def traj_from_plan(spec, root_log):
    p, path = load_plan(spec)
    q = p["q_ref"].astype(float)
    labels = [str(p["phase_names"][int(k)]) for k in p["phase"]]
    T = len(q)
    quat = np.tile([1.0, 0, 0, 0], (T, 1)); height = np.full(T, 0.8); root = False
    info = {"plan": str(path), "dt": float(p["dt"])}
    if root_log:
        L = np.load(root_log, allow_pickle=True)
        meta = json.loads(str(L["meta"]))
        pol = np.where(np.array(meta["phases"])[L["phase"].astype(int)] == "POLICY")[0]
        rows = align_rows(L["q_cmd"][pol], q)
        for r in range(T):
            m = pol[rows == r]
            if len(m):
                quat[r], height[r] = L["quat"][m[0]], L["height"][m[0]]
            elif r:
                quat[r], height[r] = quat[r - 1], height[r - 1]
        quat[:int(rows.min()) + 1] = quat[int(rows.min())]
        root = True
        info["root_from_log"] = str(root_log)
    else:
        info["note"] = "plan has no root orientation: joint-space-only (hand-hip, hand-hand, hand-torso/legs are root-invariant; floor n/a)"
    return dict(t=np.arange(T) * float(p["dt"]), q=q, fl=None, fr=None, quat=quat, height=height, labels=labels, rows=np.arange(T), info=info, kind="plan", root=root)


def traj_from_clip(path):
    d = np.load(path, allow_pickle=True)
    qp = d["qpos"].astype(float)
    jn = [str(x) for x in d["joint_names"]][1:]                  # drop floating_base_joint
    j = qp[:, 7:]
    return dict(t=np.arange(len(qp)) * float(d["dt"]), clipq=j, clipnames=jn, pos=qp[:, :3], quat=qp[:, 3:7], labels=["clip"] * len(qp),
                rows=np.arange(len(qp)), info={"label": str(d["label"]), "note": "root pose and finger joints from the clip"}, kind="clip", root=True)


# ------------------------------------------------------------------------------------------------------------------ synthetic
def synth_traj(c, kind):
    rng = np.random.default_rng(1)
    q0 = c.motor_default.copy()
    root_pos, root_quat = np.array([0, 0, 0.8]), np.array([1.0, 0, 0, 0])
    if kind == "none":
        T = 60
        q = np.tile(q0, (T, 1))
        return dict(t=np.arange(T) / 50, q=q, fl=None, fr=None, quat=np.tile(root_quat, (T, 1)), height=np.full(T, 0.8), labels=["synthetic_default"] * T,
                    rows=np.arange(T), info={"note": "standing default pose, expected: no violation"}, kind="synth", root=True)
    arm_idx = list(range(15, 22)) if kind == "hip" else list(range(15, 29))
    lo, hi = c.limits[c.i_motor, 0], c.limits[c.i_motor, 1]
    T_ = Tick  # noqa: N806
    prepare_done = hasattr(c, "gjk")
    assert prepare_done

    def score(q):
        tf, _ = set_pose(c, q, c.hand_default["left"], c.hand_default["right"], root_pos, root_quat)
        T = T_(c, tf)
        hp = c.by_role["hand_left"]
        tgt = [i for i in (c.by_role["hip"] if kind == "hip" else c.by_role["hand_right"])]
        if kind == "hip":
            tgt = [i for i in tgt if c.parts[i]["body"].startswith("left")]
        return min_dist(c, T, hp, tgt)[0]

    q = q0.copy()
    if kind == "hands":
        q[16], q[23] = 0.2, -0.2        # shoulder roll in
        q[15] = q[22] = -0.6            # shoulder pitch forward
        q[18], q[25] = 0.0, 0.0
        q[19] = q[26] = 1.4             # elbows
    best = score(q)
    sig = 0.4
    for it in range(600):
        qq = q.copy()
        k = rng.choice(arm_idx, size=2, replace=False)
        qq[k] += rng.normal(scale=sig, size=2)
        qq = np.clip(qq, lo, hi)
        s = score(qq)
        if s < best:
            q, best = qq, s
        if best < -0.01:
            break
        if it % 100 == 99:
            sig *= 0.7
    print(f"[reftest] synthetic '{kind}': search ended after {it+1} evals, min distance {best*1000:.1f} mm", flush=True)
    ramp, hold = 60, 40
    Q = np.vstack([q0 + (q - q0) * (i / ramp) for i in range(ramp + 1)] + [q] * hold)
    T = len(Q)
    lab = ["approach"] * (ramp + 1) + ["hold_on_target"] * hold
    return dict(t=np.arange(T) / 50, q=Q, fl=None, fr=None, quat=np.tile(root_quat, (T, 1)), height=np.full(T, 0.8), labels=lab, rows=np.arange(T),
                info={"note": f"synthetic positive control '{kind}': random search on the left-arm joints {'toward the left hip' if kind=='hip' else 'toward the other hand (both arms)'}",
                      "search_min_mm": best * 1000, "q_target": q.tolist()}, kind="synth", root=True)


# ------------------------------------------------------------------------------------------------------------------ run
def run(c, tr):
    from humanoid_arc_bme.isaac import g1_model as M  # noqa: F401
    T = len(tr["t"])
    idx = list(range(0, T, args.stride))
    if args.max_ticks:
        idx = idx[:args.max_ticks]
    res = {f"{cat}_{s}": [] for cat in CATS for s in SIDES}
    pairs = {f"{cat}": [] for cat in CATS}
    fl_, fr_ = [], []
    zmin_h = {s: [] for s in SIDES}
    zmin_b, fkerr, tfs, lim_exc = [], [], [], {}
    t0 = time.time()
    clip_map = None
    if tr["kind"] == "clip":
        cn = tr["clipnames"]
        clip_map = (np.array([cn.index(n) for n in c.motor_names]), np.array([cn.index(n) for n in c.lh_names]), np.array([cn.index(n) for n in c.rh_names]))
    for n, i in enumerate(idx):
        if tr["kind"] == "clip":
            q29 = tr["clipq"][i, clip_map[0]]; fl = tr["clipq"][i, clip_map[1]]; fr = tr["clipq"][i, clip_map[2]]
            pos, quat = tr["pos"][i], tr["quat"][i]
        else:
            q29, fl, fr = tr["q"][i], c.hand_default["left"], c.hand_default["right"]
            quat = tr["quat"][i] if np.linalg.norm(tr["quat"][i]) > 0.5 else np.array([1.0, 0, 0, 0])
            quat = quat / np.linalg.norm(quat)
            pos = np.array([0.0, 0.0, tr["height"][i]])
        tf, err = set_pose(c, q29, fl, fr, pos, quat)
        fkerr.append(err)
        if err > 0.01 and not hasattr(c, "err_report"):
            c.err_report = (i,) + c.last_err_joint
            print("[reftest] FK mismatch: tick %d joint %s commanded %.3f read %.3f" % c.err_report, flush=True)
        qq = np.zeros(len(c.names)); qq[c.i_motor] = q29; qq[c.i_hand["left"]] = fl; qq[c.i_hand["right"]] = fr
        for jn, v in zip(c.names, qq):
            lo_, hi_ = c.usd_limits.get(jn, (-9, 9))
            e_ = max(v - hi_, lo_ - v, 0.0)
            if e_ > 1e-3:
                lim_exc[jn] = max(lim_exc.get(jn, 0.0), e_)
        tfs.append(tf.copy())
        o = eval_tick(c, tf)
        for k in res:
            res[k].append(o[k][0])
        for cat in CATS:
            dl, dr = o[f"{cat}_left"], o[f"{cat}_right"]
            m = dl if dl[0] <= dr[0] else dr
            pairs[cat].append(("L:" if m is dl else "R:") + m[1] if m[0] < 0.05 else "")
        for s in SIDES:
            zmin_h[s].append(o[f"zmin_{s}"])
        zmin_b.append(o["zmin_body"])
        if n % 100 == 0:
            print(f"[reftest] tick {n}/{len(idx)}  {time.time()-t0:.0f}s  hip {min(o['hip_left'][0], o['hip_right'][0])*1000:.0f} mm  hand {o['hand_left'][0]*1000:.0f} mm", flush=True)
    A = {k: np.array(v) for k, v in res.items()}
    zh = np.minimum(np.array(zmin_h["left"]), np.array(zmin_h["right"]))
    zb = np.array(zmin_b)
    # root z: runner/clip root height is the pelvis height above the floor -> floor_height = hand zmin (pelvis z = height), floor_lowest = hand zmin - lowest body point
    floor_h = zh if tr["root"] else np.full_like(zh, np.nan)
    floor_l = zh - zb if tr["root"] else np.full_like(zh, np.nan)
    sel = np.array(idx)
    return dict(idx=sel, A=A, pairs=pairs, floor_h=floor_h, floor_l=floor_l, fkerr=np.array(fkerr), zb=zb, tfs=tfs, lim_exc=lim_exc)


def summarize(tr, R, contact, near):
    sel = R["idx"]
    labels = np.array(tr["labels"])[sel]
    order = list(dict.fromkeys(labels))
    A = R["A"]
    cat_min = {cat: np.minimum(A[f"{cat}_left"], A[f"{cat}_right"]) for cat in CATS}
    cat_min["torso_legs"] = np.minimum.reduce([cat_min["torso"], cat_min["legs"], cat_min["arm"]])
    cat_min["floor"] = R["floor_l"]
    cat_min["floor_pelvis_height"] = R["floor_h"]
    dt = float(np.median(np.diff(tr["t"]))) * max(args.stride, 1) if len(tr["t"]) > 1 else 0.02
    ph = {}
    for name in order + ["ALL"]:
        m = np.ones(len(sel), bool) if name == "ALL" else labels == name
        e = {"ticks": int(m.sum()), "t_from": float(tr["t"][sel][m][0]), "t_to": float(tr["t"][sel][m][-1])}
        for cat, v in cat_min.items():
            x = v[m]
            if np.all(np.isnan(x)):
                e[cat] = None
                continue
            k = int(np.nanargmin(x))
            ent = {"min_mm": float(x[k] * 1000), "t_at_min": float(tr["t"][sel][m][k]), "tick_at_min": int(sel[m][k]),
                   "contact_ticks": int((x < contact / 1000).sum()), "near_ticks": int((x < near / 1000).sum())}
            if cat in R["pairs"]:
                ent["pair_at_min"] = R["pairs"][cat][int(np.where(m)[0][k])]
            e[cat] = ent
        ph[name] = e
    return order, cat_min, ph


def print_table(order, ph, title):
    print(f"\n=== {title} ===")
    print(f"{'phase':<16}{'ticks':>6} | {'hand-hip mm':>12}{'ct':>5} | {'hand-hand mm':>13}{'ct':>5} | {'torso/legs/arm mm':>18}{'ct':>5} | {'floor mm':>9}{'ct':>5}")
    for name in order + ["ALL"]:
        e = ph[name]
        row = f"{name:<16}{e['ticks']:>6} |"
        for cat in ("hip", "hand", "torso_legs", "floor"):
            x = e[cat]
            row += (f" {x['min_mm']:>11.1f}{x['contact_ticks']:>5} |" if x else f" {'n/a':>11}{'':>5} |") if cat in ("hip", "hand") else (f" {x['min_mm']:>17.1f}{x['contact_ticks']:>5} |" if x and cat == "torso_legs" else (f" {x['min_mm']:>8.1f}{x['contact_ticks']:>5}" if x else f" {'n/a':>8}"))
        print(row)
    for cat in ("hip", "hand"):
        x = ph["ALL"][cat]
        mc = x.get("mesh_check")
        print(f"  worst {cat}: {x['min_mm']:.1f} mm at t={x['t_at_min']:.2f}s (tick {x['tick_at_min']}) pair {x.get('pair_at_min','')}"
              + (f"  [raw-mesh point distance for that pair: {mc['mesh_points_mm']:.1f} mm]" if mc else ""))


def main():
    c = build_ctx()
    prepare(c)
    if args.selftest:
        q0 = np.zeros(29)
        sp = np.array([0.0, 0.0, 0.0])
        tf, err = set_pose(c, np.zeros(29), np.zeros(7), np.zeros(7), c.usd_pose["pelvis"][3, :3], [1.0, 0, 0, 0])
        e = max(np.abs(quat_to_R(tf[c.link_idx[b], 3:7]) - c.usd_pose[b][:3, :3].T).max() for b in c.usd_pose if b in c.link_idx)
        ep = max(np.abs(tf[c.link_idx[b], :3] - c.usd_pose[b][3, :3]).max() for b in c.usd_pose if b in c.link_idx)
        print(f"[selftest] PhysX link pose vs USD at q=0: max |dR| {e:.2e}, max |dp| {ep:.2e} m, joint err {err:.2e}")
    if args.log:
        tr = traj_from_log(args.log, args.plan_name); src = args.log
    elif args.plan:
        tr = traj_from_plan(args.plan, args.root_log); src = args.plan
    elif args.clip:
        tr = traj_from_clip(args.clip); src = args.clip
    else:
        tr = synth_traj(c, args.synth); src = "synth_" + args.synth
    R = run(c, tr)
    order, cat_min, ph = summarize(tr, R, args.contact_mm, args.near_mm)
    title = f"{Path(src).name}  ({tr['kind']}, {len(R['idx'])} ticks, contact < {args.contact_mm:g} mm)"
    for name, e in ph.items():                                      # raw-mesh cross-check at each phase's worst hand-hip / hand-hand tick
        for cat in ("hip", "hand"):
            x = e[cat]
            if x and x["min_mm"] < 60:
                k = int(np.where(R["idx"] == x["tick_at_min"])[0][0])
                side = "left" if R["pairs"][cat][k].startswith("L:") else "right"
                x["mesh_check"] = mesh_check(c, R["tfs"][k], side, cat)
    print_table(order, ph, title)
    print(f"  FK check: max |q_read - q_cmd| = {R['fkerr'].max():.2e} rad (ticks > 0.01 rad: {(R['fkerr']>0.01).sum()})")
    if R["lim_exc"]:
        print("  joints beyond the USD limits (rad, max excess; the test does NOT clamp them):", {k: round(v, 3) for k, v in R["lim_exc"].items()})
    print("  note:", CAV)
    if tr["info"].get("note"):
        print("  note:", tr["info"]["note"])
    viol = {cat: int((cat_min[cat] < args.contact_mm / 1000).sum()) for cat in ("hip", "hand")}
    ok = viol["hip"] == 0 and viol["hand"] == 0
    print(f"RESULT: {'PASS' if ok else 'FAIL'}  (hand-hip contact ticks {viol['hip']}, hand-hand contact ticks {viol['hand']})")
    out = Path(args.out) if args.out else HERE / "results" / f"reftest_{Path(src).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    sel = R["idx"]
    js = dict(input=str(src), kind=tr["kind"], method="Isaac PhysX FK (set joint positions, read link transforms) + GJK on convex hulls of the USD/helper collider meshes; "
              "negative distance = penetration upper bound; PhysX contact reports not used", caveat=CAV, contact_mm=args.contact_mm, near_mm=args.near_mm,
              stride=args.stride, info=tr["info"], pass_=ok, violations=viol, phases=ph, phase_order=order, missing_colliders=c.missing,
              fk_err_max_rad=float(R["fkerr"].max()), usd_limit_excess_rad=R["lim_exc"], colliders=sorted({p["body"] for p in c.parts}),
              ticks=dict(idx=sel.tolist(), t=tr["t"][sel].tolist(), label=np.array(tr["labels"])[sel].tolist(),
                         **{f"{k}_mm": (np.round(v * 1000, 2)).tolist() for k, v in cat_min.items()},
                         **{f"{k}_mm": np.round(v * 1000, 2).tolist() for k, v in R["A"].items()},
                         pairs=R["pairs"]))
    out.write_text(json.dumps(js, default=lambda o: None if o is None else float(o)))
    print("JSON:", out)
    return 0 if ok else 1


if __name__ == "__main__":
    rc = 2
    try:
        rc = main()
    finally:
        sys.stdout.flush()
    os._exit(rc)
