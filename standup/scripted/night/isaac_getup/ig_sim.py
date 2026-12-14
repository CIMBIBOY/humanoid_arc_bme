"""Get-up-only Isaac harness (no deploy, lockstep, faster than real time) for the scripted get-up plans.

Same physics objects as night/pipeline/pipeline_loop.py and handover_runner.py (SimG1 asset, G1Sim, generated room scene, friction
material bound to every collider, torso-mass / PD-gain / start-pose randomisation, PhysX contact reports on the robot's bodies, robot
self-collision ON), but the get-up runs through the ROBOT-SIDE ScriptedRunner (runner/getup_scripted.py, unchanged) with
handover=False, i.e. DONE -> POLICY_HOLD (the balancer keeps the robot up) instead of the SONIC swap. Lockstep: the runner sees
simulated time only (except its wall-clock compute check, last_compute, which a loaded host can trip: reported as overrun_compute).

Per trial: randomise (seed) -> spawn lying (back / front, or a landed pose from a file) -> 1 s passive settle -> runner precheck ->
plan -> DONE + --hold s of balancing. Scored from simulator truth. Logged per 50 Hz tick: runner phase, plan phase / row, pelvis
z / tilt, PD torque estimate per motor (kp (q_cmd - q) - kd dq) against the asset's max efforts, minimum hand-body height, hand
contacts (floor, own body) from the PhysX contact reports.

    ig_sim.py --plan getup_back_v3 --layout layout_scripted_g1_back_v3.yaml --pose back --seeds 1-10 --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import traceback
from pathlib import Path

TREE = Path(os.environ.get("IG_TREE", "/home/satiadmin/isaacsim/wt_night_front"))
STANDUP = TREE / "standup"
SCR = STANDUP / "scripted"
RUNDIR = STANDUP / "runner"
DATA = Path(os.environ.get("ARC_DATA_DIR", "/media/satiadmin/data0/humanoid_arc_data"))

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default=str(DATA / "datasets/worldgen/scenes/wg0.2.0-house-001124"))
ap.add_argument("--plan", required=True, help="traj name without .npz (standup/scripted/traj/)")
ap.add_argument("--layout", required=True, help="layout yaml file name in standup/runner/")
ap.add_argument("--pose", default="back", choices=["back", "front", "landed"])
ap.add_argument("--landed", default="", help="npz/json with a landed pose list (pose=landed): see load_landed()")
ap.add_argument("--seeds", default="1-5", help="a-b or a,b,c")
ap.add_argument("--out", required=True)
ap.add_argument("--selfcol", type=int, default=1)
ap.add_argument("--hold", type=float, default=3.0)
ap.add_argument("--getup-timeout", type=float, default=75.0)
ap.add_argument("--settle", type=float, default=1.0)
ap.add_argument("--no-rand", action="store_true", help="friction 0.8, no mass/PD/pose randomisation (pose noise off)")
ap.add_argument("--prone-arms", default=os.environ.get("PIPE_PRONE_ARMS", "abd"), help="abd (pipeline default) | fwd | none")
ap.add_argument("--effort", default="asset", help="asset (drive maxForce of the USD) | none (very large)")
ap.add_argument("--save-ticks", type=int, default=1)
ap.add_argument("--conds", default="", help="'f,dm,pd;f,dm,pd;...': fixed conditions (friction, torso dmass kg, PD scale), one per seed in order (pose noise stays)")
ap.add_argument("--serve", default="", help="server mode: DIR with req/ and res/ (see serve())")
ap.add_argument("--ground", default="plane", choices=["plane", "scene"], help="plane = flat default ground plane, nothing around the robot; scene = the generated room (walls, furniture: cluttered)")
ap.add_argument("--xy", default="auto", help="auto = the point of the room with the most free floor around it | spawn | x,y")
args = ap.parse_args()
sys.path.insert(0, str(TREE))

from humanoid_arc_bme.isaac.app import make_app  # noqa: E402
app = make_app("ig_sim", lidar=False)


def parse_seeds(s):
    if "-" in s and "," not in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main() -> dict:
    import numpy as np
    from isaacsim.core.api import World
    from pxr import PhysxSchema, Sdf, UsdPhysics, UsdShade
    import omni.usd
    from humanoid_arc_bme.isaac import scene as SC
    from humanoid_arc_bme.isaac.lowlevel import LowCmd, LoopbackLink
    from humanoid_arc_bme.isaac.rates import PHYSICS_HZ
    from humanoid_arc_bme.isaac.robot import SimG1
    from humanoid_arc_bme.isaac.sim import G1Sim
    from humanoid_arc_bme.robots.assets import G1_29DOF_USD

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    world = World(physics_dt=1.0 / PHYSICS_HZ, rendering_dt=1.0 / PHYSICS_HZ, stage_units_in_meters=1.0)
    if args.ground == "plane":
        world.scene.add_default_ground_plane()
        sx, sy = 0.0, 0.0
        args.xy = "spawn" if args.xy == "auto" else args.xy
    else:
        man = SC.load_scene(args.scene)
        sx, sy, _ = SC.spawn_pose(man)
    if args.xy == "auto":
        obst = SC.obstacles_2d(man)
        xs_ = [c[0] for c in obst]; ys_ = [c[1] for c in obst]
        best = (-1.0, sx, sy)
        for gx in np.arange(min(xs_), max(xs_), 0.25):
            for gy in np.arange(min(ys_), max(ys_), 0.25):
                c_ = SC.clearance(obst, gx, gy)
                if c_ > best[0] and abs(gx - sx) + abs(gy - sy) < 12:
                    best = (c_, float(gx), float(gy))
        XY = np.array([best[1], best[2]])
        print("[ig] lying spot", XY.tolist(), "free radius", round(best[0], 2), flush=True)
    elif args.xy == "spawn":
        XY = np.array([sx, sy])
    else:
        XY = np.array([float(v) for v in args.xy.split(",")])
    robot = SimG1(str(G1_29DOF_USD), floor_pose=(float(XY[0]), float(XY[1]), 0.0))
    stage = omni.usd.get_context().get_stage()
    n_cr = 0
    for p in stage.Traverse():                                  # contact reports on every rigid body of the robot (before the physics views exist)
        if str(p.GetPath()).startswith(robot.prim_path) and p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.0)
            n_cr += 1
    world.reset()
    robot.start()
    art = robot.art
    ctrl_proxy = type("P", (), {})()
    sim = G1Sim(world, robot, link=LoopbackLink(), controller=None, realtime=False)
    print("[ig] contact reports on", n_cr, "bodies", flush=True)
    art.set_enabled_self_collisions(np.array([bool(args.selfcol)]))
    sc_on = bool(np.asarray(art.get_enabled_self_collisions()).ravel()[0])
    print("[ig] robot self collisions enabled:", sc_on, flush=True)

    mat = UsdShade.Material.Define(stage, Sdf.Path("/World/RandFloorMat"))
    mapi = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    mapi.CreateStaticFrictionAttr(1.0)
    mapi.CreateDynamicFrictionAttr(1.0)
    mapi.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr().Set("min")
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
    bn = list(art.body_names)
    ti = bn.index("torso_link")
    m0 = np.asarray(art.get_body_masses()).reshape(-1)
    me = np.asarray(art.get_max_efforts())[0].copy()
    if args.effort == "none":
        me[:] = 1e4
        art.set_max_efforts(me[None])
    EFF = me[robot.i_motor].copy()
    print("[ig] motor max efforts (N m):", np.round(EFF, 1).tolist(), flush=True)
    lim = np.asarray(art.get_dof_limits()).reshape(-1, len(robot.dof_names), 2)[0][robot.i_motor]
    pv = art._physics_view

    # ---------------------------------------------------------------- contact reports
    HAND_L = [n for n in bn if "hand" in n or "wrist" in n]
    hand_idx = [bn.index(n) for n in HAND_L]
    ct = {"on": False, "ev": []}                      # ev: (physics step n, hand body, other, kind)
    robot_root = robot.prim_path
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    def side_chain(n):
        return "left" if n.startswith("left") else "right" if n.startswith("right") else ""

    def on_contact(headers, data):
        if not ct["on"]:
            return
        for h in headers:
            try:
                if h.type.name.endswith("LOST"):
                    continue
            except Exception:  # noqa: BLE001
                pass
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            n0, n1 = a0.split("/")[-1], a1.split("/")[-1]
            r0, r1 = a0.startswith(robot_root), a1.startswith(robot_root)
            for (na, ra, nb, rb, pb) in ((n0, r0, n1, r1, a1), (n1, r1, n0, r0, a0)):
                if not (ra and na in HAND_L):
                    continue
                if not rb:
                    kind = "floor" if ("/floors/" in pb.lower() or "groundplane" in pb.lower()) else "other"
                    ct["ev"].append((sim.n, na, "/".join(pb.split("/")[-2:]), kind))
                elif nb != na and not (nb in HAND_L and side_chain(nb) == side_chain(na)) and not (side_chain(nb) == side_chain(na) and ("elbow" in nb or "wrist" in nb)):
                    ct["ev"].append((sim.n, na, nb, "self"))
    contact_sub = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)

    # ---------------------------------------------------------------- runner imports (robot-side code)
    sys.path.insert(0, str(RUNDIR))
    sys.path.insert(0, str(SCR))
    sys.path.insert(0, str(STANDUP / "handover"))
    import getup_runner as G
    import getup_scripted as GS
    traj_path = SCR / "traj" / (args.plan + ".npz")
    layout_path = RUNDIR / args.layout
    traj, probs, sha = GS.load_checked(str(traj_path))
    pin = (G.load_layout(str(layout_path)).scripted or {}).get("traj_sha256")
    print(f"[ig] plan {args.plan} sha {sha[:16]} layout pin ok {pin == sha} problems {probs}", flush=True)
    sys.path.insert(0, str(STANDUP / "policy"))
    from standup import robot_params as _P
    LYING_Q = np.array(_P.LYING_ANGLES, float)
    PRONE_Q = LYING_Q.copy()
    if args.prone_arms == "abd":
        PRONE_Q[[16, 23]] = [0.45, -0.45]
        PRONE_Q[[18, 25]] = 0.3
    elif args.prone_arms == "fwd":
        PRONE_Q[[15, 22]] = -0.3

    class IsaacLink:
        can_command = True

        def __init__(self):
            self.cv = threading.Condition()
            self.s = None
            self.clock = 0.0
            self.cmd = None
            self.published = 0
            self.foreign = 0
            self.waiting_until = None
            self.stop_flag = False
            self.done = False
            self.keys = []

        def now(self):
            return self.clock

        def feed(self, obs, t, tick):
            with self.cv:
                self.s = G.Sample(t=t, q=obs["q"].copy(), dq=obs["dq"].copy(), tau=np.zeros(29), quat=obs["quat"].copy(), gyro=obs["gyro"].copy(),
                                  acc=np.asarray(obs["accel"], float).copy(), tick=tick, temp=np.full(29, 35.0), err=np.zeros(29, int))
                self.clock = t
                self.cv.notify_all()
                w0 = time.time()
                while not self.stop_flag and not self.done and (self.waiting_until is None or self.waiting_until <= t + 1e-9) and time.time() - w0 < 5.0:
                    self.cv.wait(0.05)

        def sleep_until(self, t):
            with self.cv:
                self.waiting_until = t
                self.cv.notify_all()
                while not self.stop_flag and self.clock + 1e-9 < t:
                    self.cv.wait(0.05)

        def end(self):
            return self.stop_flag

        def latest(self):
            return self.s

        def foreign_lowcmd(self):
            return self.foreign

        def poll_keys(self):
            return []

        def publish(self, cmd):
            self.cmd = cmd
            self.published += 1

        def close(self):
            pass

    class RunnerCtrl:
        def __init__(self, tag, lay_path):
            self.link = IsaacLink()
            GS.ScriptedRunner.traj = traj
            self.r = GS.ScriptedRunner(G.load_layout(str(lay_path)), None, self.link, live=True, handover=False,
                                       log_path=str(out / f"{tag}_runner.npz"), verbose=False, gate_file=None, sonic_log=None, starter=None, reposition="off")
            self.th = None
            self.t_tick = 0
            self.code = None
            self.precheck = None
            self.last = None

        def _run(self):
            try:
                self.code = self.r.run()
            except Exception as e:  # noqa: BLE001
                self.code = f"exception {e!r}"
                traceback.print_exc()
            finally:
                self.link.done = True

        def step(self, obs):
            self.t_tick += 20
            if self.th is None:
                with self.link.cv:
                    self.link.s = G.Sample(t=obs["t"], q=obs["q"].copy(), dq=obs["dq"].copy(), tau=np.zeros(29), quat=obs["quat"].copy(), gyro=obs["gyro"].copy(),
                                           acc=np.asarray(obs["accel"], float).copy(), tick=self.t_tick, temp=np.full(29, 35.0), err=np.zeros(29, int))
                    self.link.clock = obs["t"]
                self.precheck = self.r.precheck(self.link.latest(), 500.0, foreign_since=0)
                if self.precheck:
                    return None
                self.th = threading.Thread(target=self._run, daemon=True)
                self.th.start()
                with self.link.cv:
                    w0 = time.time()
                    while self.link.waiting_until is None and time.time() - w0 < 5.0:
                        self.link.cv.wait(0.05)
            else:
                self.link.feed(obs, obs["t"], self.t_tick)
            c = self.link.cmd
            if c is None:
                return self.last
            self.last = {"q": np.asarray(c.q, float), "kp": np.asarray(c.kp, float), "kd": np.asarray(c.kd, float)}
            return self.last

        def finish(self):
            self.link.stop_flag = True
            with self.link.cv:
                self.link.cv.notify_all()
            if self.th is not None:
                self.th.join(5.0)

    # ---------------------------------------------------------------- spawn
    def qmul(a_, b_):
        w1, x1, y1, z1 = a_
        w2, x2, y2, z2 = b_
        return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

    def lying_quat(pose, yaw, dpitch, roll):
        pt = (-math.pi / 2 if pose == "back" else math.pi / 2) + dpitch
        return qmul(np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]),
                    qmul(np.array([math.cos(pt / 2), 0, math.sin(pt / 2), 0]), np.array([math.cos(roll / 2), 0, 0, math.sin(roll / 2)])))

    def spawn_lying(pose, xy, yaw, rng, noise=True):
        qa = np.zeros(len(robot.dof_names))
        base = PRONE_Q if pose == "front" else LYING_Q
        jn = rng.uniform(-0.15, 0.15, 29) if noise else np.zeros(29)
        qa[robot.i_motor] = np.clip(base + jn, lim[:, 0], lim[:, 1])
        dp, rl = (float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.15, 0.15))) if noise else (0.0, 0.0)
        q = lying_quat(pose, yaw, dp, rl)
        art.set_world_poses(np.array([[xy[0], xy[1], 0.16]]), q[None])
        art.set_velocities(np.zeros((1, 6)))
        art.set_joint_positions(qa[None])
        art.set_joint_velocities(np.zeros((1, len(robot.dof_names))))

    def load_landed():
        d = json.loads(Path(args.landed).read_text())
        return d                                            # list of {"q": [29], "pos": [3], "quat": [4 wxyz], "hand_q": optional}

    def spawn_landed(item):
        qa = np.zeros(len(robot.dof_names))
        qa[robot.i_motor] = np.clip(np.asarray(item["q"], float), lim[:, 0], lim[:, 1])
        art.set_world_poses(np.array([[XY[0], XY[1], float(item["pos"][2]) + 0.03]]), np.asarray(item["quat"], float)[None])
        art.set_velocities(np.zeros((1, 6)))
        art.set_joint_positions(qa[None])
        art.set_joint_velocities(np.zeros((1, len(robot.dof_names))))

    # ---------------------------------------------------------------- controller proxy (50 Hz, lockstep)
    st = {"ctrl": None, "pd": 1.0, "log": [], "active": False, "tidy": None}

    def link_hand_zmin():
        tf = np.asarray(pv.get_link_transforms())[0]
        return float(np.min(tf[hand_idx, 2]))

    class Proxy:
        def step(self, ls, ss, now):
            if not st["active"] or st["ctrl"] is None:
                return None
            obs = {"t": now, "q": np.array(ls.q), "dq": np.array(ls.dq), "quat": np.array(ls.quat), "gyro": np.array(ls.gyro), "accel": np.array(ls.accel)}
            c = st["ctrl"].step(obs)
            r = st["ctrl"].r
            lp = r.last_play
            tr_ = float("nan")
            kp = kd = qc = None
            cmd = None
            if c is not None:
                kp, kd, qc = c["kp"] * st["pd"], c["kd"] * st["pd"], c["q"]
                z = np.zeros(29)
                cmd = LowCmd(qc, z, z, kp, kd, None, now)
            tau = (kp * (qc - obs["q"]) - kd * obs["dq"]) if cmd is not None else np.zeros(29)
            hz = link_hand_zmin()
            pos = art.get_world_poses()[0][0]
            st["log"].append({"t": now, "ph": r.phase, "row": (lp or {}).get("row", -1), "pph": (lp or {}).get("phase", ""), "tilt": (lp or {}).get("tilt", float("nan")),
                              "z": float(pos[2]), "q": obs["q"].copy(), "qc": (qc.copy() if qc is not None else np.full(29, np.nan)), "tau": tau.copy(),
                              "tau_meas": np.array(ls.tau), "hz": hz, "quat": obs["quat"].copy(), "n": sim.n, "retries": (lp or {}).get("retries", 0),
                              "pace_retries": (lp or {}).get("pace_retries", 0), "rho": (lp or {}).get("rho", 1.0), "acc": float(np.linalg.norm(obs["accel"]))})
            return cmd

    sim.controller = Proxy()
    G_ = {"traj": traj, "layout_path": layout_path, "sha": sha}
    landed = load_landed() if args.pose == "landed" else None

    def run_trial(seed, pose, traj_=None, layout_=None, stop_t=None, hold=None, save=None, landed_item=None, no_rand=False, tidy=None):
        """One trial. stop_t: end when the plan clock (s since the runner's POLICY start) reaches it. Returns the result dict."""
        nonlocal traj
        if traj_ is not None:
            traj = traj_
        rng = np.random.default_rng(seed)
        cond = {"friction": float(rng.uniform(0.4, 1.2)), "dmass": float(rng.uniform(-1, 3)), "pd": float(rng.uniform(0.8, 1.2))}
        if no_rand:
            cond = {"friction": 0.8, "dmass": 0.0, "pd": 1.0}
        if args.conds:
            cl_ = [tuple(float(v) for v in c_.split(",")) for c_ in args.conds.split(";")]
            f_, d_, p_ = cl_[seed % len(cl_)]
            cond = {"friction": f_, "dmass": d_, "pd": p_}
        mapi.GetStaticFrictionAttr().Set(cond["friction"])
        mapi.GetDynamicFrictionAttr().Set(cond["friction"])
        mm = m0.copy()
        mm[ti] = m0[ti] + cond["dmass"]
        art.set_body_masses(mm[None])
        st["pd"] = cond["pd"]
        st.update(active=False, ctrl=None)
        st["log"] = []
        ct["on"] = False
        ct["ev"] = []
        sim.advance(0.3)          # let the previous trial's last LowCmd time out (0.1 s) BEFORE the reset, else its stiff targets yank the new start pose
        yaw = float(rng.uniform(-math.pi, math.pi))
        if pose == "landed":
            spawn_landed(landed_item)
        else:
            spawn_lying(pose, XY, yaw, rng, noise=not no_rand)
        sim.advance(args.settle)
        p0 = np.asarray(art.get_world_poses()[0][0]); q0w = np.asarray(art.get_world_poses()[1][0])
        w, x, y, z = q0w
        Rb = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                       [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        settled = {"z": round(float(p0[2]), 3), "gx_body": [round(float(v), 3) for v in (-Rb[2, 0], -Rb[2, 1], -Rb[2, 2])],
                   "q": [round(float(v), 3) for v in np.asarray(art.get_joint_positions()[0])[robot.i_motor]], "pos": [round(float(v), 3) for v in p0], "quat": [round(float(v), 4) for v in q0w]}
        tr = {"seed": seed, "cond": {k: round(v, 3) for k, v in cond.items()}, "settled": settled}
        t0 = time.time()
        rc = RunnerCtrl(f"s{seed}", layout_ or G_["layout_path"])
        st["ctrl"] = rc
        st["active"] = True
        ct["on"] = True
        tg = sim.t
        r = rc.r
        done_at = None
        verdict = None
        hold_ = args.hold if hold is None else hold
        tp = None
        while True:
            sim.advance(0.04)
            tt = sim.t - tg
            if rc.precheck:
                verdict = "precheck"
                break
            if tp is None and r.phase == "POLICY":
                tp = sim.t
            if stop_t is not None and tp is not None and sim.t - tp >= stop_t:
                verdict = "stopped"
                break
            if r.done_t is not None and done_at is None:
                done_at = sim.t
            if done_at is not None and sim.t - done_at >= hold_:
                break
            if rc.th is not None and not rc.th.is_alive() and tt > 1.0:
                verdict = "runner_exit"
                sim.advance(1.0)
                break
            if r.fault is not None and r.phase in ("DAMP",) and r.done_t is None:
                sim.advance(2.0)
                verdict = "fault"
                break
            if tt > args.getup_timeout:
                verdict = "timeout"
                break
        ct["on"] = False
        rc.finish()
        st["active"] = False
        tru = robot.truth()
        h = st["log"]
        zs = np.array([e["z"] for e in h]) if h else np.array([0.0])
        ts = np.array([e["t"] for e in h]) if h else np.array([0.0])
        end_z, end_tilt = tru["pos"][2], tru["tilt_deg"]
        w_, x_, y_, z_ = tru["quat"]
        tr_gx = -(2 * (x_ * z_ - w_ * y_))             # gravity in the pelvis x axis at the end: +1 face down, -1 on the back
        tr["gx_end"] = round(float(tr_gx), 3)
        tr["gy_end"] = round(float(-(2 * (y_ * z_ + w_ * x_))), 3)
        stood = bool(done_at is not None and end_z >= 0.6 and end_tilt <= 10.0 and verdict is None)
        gl = getattr(getattr(r, "done_det", None), "last", {}) or {}
        tr["gate_last"] = {k: (round(float(v), 3) if isinstance(v, (int, float, np.floating)) else str(v)[:40]) for k, v in gl.items()}
        tr["ready_flag"] = bool((getattr(r, "last_play", None) or {}).get("ready", False))
        tr.update(result="STOOD" if stood else "FAIL", verdict=verdict, precheck=rc.precheck, runner_phase=r.phase, fault=r.fault, exit=rc.code,
                  done_t=None if r.done_t is None else round(float(r.done_t - tg), 2), t_plan0=None if tp is None else round(tp - tg, 2),
                  end_z=round(end_z, 3), end_tilt=round(end_tilt, 1), wall_s=round(time.time() - t0, 1), sim_s=round(sim.t - tg, 1),
                  retries=int(getattr(r.player, "retries", 0)), pace_retries=int(getattr(r.player, "pace_retries", 0)),
                  events=[(round(float(te) - tg, 2), m[:140]) for te, m in r.events][-10:])
        if h:
            tau = np.array([e["tau"] for e in h])
            ratio = np.abs(tau) / EFF[None, :]
            tr["tau_peak_ratio_max"] = round(float(ratio.max()), 2)
            tr["tau_sat_frac"] = {int(j): round(float((ratio[:, j] > 0.98).mean()), 3) for j in range(29) if (ratio[:, j] > 0.98).mean() > 0.01}
            php = {}
            for e, rt in zip(h, ratio):
                k_ = e["pph"] or e["ph"]
                d_ = php.setdefault(k_, {"n": 0, "t0": e["t"], "z_max": 0.0, "tilt_max": 0.0, "ratio": np.zeros(29)})
                d_["n"] += 1
                d_["z_max"] = max(d_["z_max"], e["z"])
                d_["tilt_max"] = max(d_["tilt_max"], e["tilt"] if np.isfinite(e["tilt"]) else 0.0)
                d_["ratio"] = np.maximum(d_["ratio"], rt)
            tr["phases"] = {k_: {"t0": round(d_["t0"] - tg, 2), "s": round(d_["n"] * 0.02, 2), "z_max": round(d_["z_max"], 3), "tilt_max": round(d_["tilt_max"], 1),
                                 "worst_joint": int(np.argmax(d_["ratio"])), "worst_ratio": round(float(d_["ratio"].max()), 2)} for k_, d_ in php.items()}
            # pelvis tilt / height at plan times (for the sit-up diagnosis and the CMA score)
            if tp is not None:
                tpl = ts - tp
                late = [e["tilt"] for e in h if 2.5 <= e["t"] - tp <= 9.5 and np.isfinite(e["tilt"])]
                if late:
                    tr["tilt_max_2.5_9.5"] = round(float(max(late)), 1)
                    tr["tilt_mean_2.5_9.5"] = round(float(np.mean(late)), 1)
                gxs = []
                for e in h:
                    w_, x_, y_, z_ = e["quat"]
                    gxs.append(-(2 * (x_ * z_ - w_ * y_)))
                tr["gx_min"] = round(float(min(g_ for g_, e in zip(gxs, h) if e["t"] - tp >= 0.5)), 3) if len(gxs) else None
                for tq in (2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 11.0, 12.0):
                    k_ = int(np.searchsorted(tpl, tq))
                    if k_ < len(tpl):
                        tr[f"tilt@{tq:g}"] = round(float(h[k_]["tilt"]), 1)
                        tr[f"z@{tq:g}"] = round(float(h[k_]["z"]), 3)
        dt = 1.0 / PHYSICS_HZ
        evs = ct["ev"]
        t_p = tp if tp is not None else tg
        def summ(kind, lo=-1e9, hi=1e9):
            es = [e for e in evs if e[3] == kind and lo <= e[0] * dt - t_p < hi]
            steps = sorted({e[0] for e in es})
            pairs = {}
            for e in es:
                k_ = e[1] + "|" + e[2]
                pairs[k_] = pairs.get(k_, 0) + 1
            return {"t": round(len(steps) * dt, 3), "first": None if not steps else round(steps[0] * dt - t_p, 2), "last": None if not steps else round(steps[-1] * dt - t_p, 2),
                    "pairs": dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:6])}
        # windows relative to the plan start: pre (ramp, before the plan), early (0 .. 0.3 s), main (> 0.3 s)
        for kind, nm in (("floor", "hand_floor"), ("self", "hand_self"), ("other", "hand_other")):
            tr[nm] = summ(kind, 0.3)                                          # main window: from 0.3 s after the plan starts
            tr[nm + "_pre"] = summ(kind, -1e9, 0.3)["t"]                       # ramp + first 0.3 s
        tr["min_hand_z"] = round(float(np.min([e["hz"] for e in h])), 3) if h else None
        if save and h:
            np.savez_compressed(Path(save) / f"s{seed}_ticks.npz", t=ts - tg, z=zs, row=np.array([e["row"] for e in h]), tilt=np.array([e["tilt"] for e in h]),
                                q=np.array([e["q"] for e in h]), qc=np.array([e["qc"] for e in h]), tau=np.array([e["tau"] for e in h]),
                                tau_meas=np.array([e["tau_meas"] for e in h]), hz=np.array([e["hz"] for e in h]), quat=np.array([e["quat"] for e in h]),
                                acc=np.array([e["acc"] for e in h]), pph=np.array([e["pph"] for e in h]), ph=np.array([e["ph"] for e in h]), ev=np.array(evs, dtype=object), eff=EFF, tp=(tp or 0) - tg)
        return tr

    res = {"args": vars(args), "self_collisions": sc_on, "max_efforts": EFF.tolist(), "plan_sha": sha, "trials": []}
    if args.serve:
        serve(args.serve, run_trial, GS, G, res)
        return res
    seeds = parse_seeds(args.seeds)
    for seed in seeds:
        tr = run_trial(seed, args.pose, save=str(out) if args.save_ticks else None, landed_item=(landed[seed % len(landed)] if landed else None), no_rand=args.no_rand)
        res["trials"].append(tr)
        print("IG_TRIAL", seed, tr["result"], json.dumps({k: tr[k] for k in ("verdict", "fault", "runner_phase", "done_t", "end_z", "end_tilt", "retries", "wall_s")}),
              "hf", tr["hand_floor"]["t"], "hs", tr["hand_self"]["t"], flush=True)
        (out / "result.json").write_text(json.dumps(res, default=str))
    res["stood"] = sum(t["result"] == "STOOD" for t in res["trials"])
    res["n"] = len(res["trials"])
    return res


def serve(d, run_trial, GS, G, res):
    """Server mode: DIR/req/<id>.json = {"plan": npz path, "layout": yaml name|null, "seeds": [..], "pose": "back", "stop_t": s|null, "hold": s|null, "tidy": ...}
    -> DIR/res/<id>.json = {"id", "trials": [...]} ; DIR/stop (file) ends the server."""
    d = Path(d)
    (d / "req").mkdir(parents=True, exist_ok=True)
    (d / "res").mkdir(parents=True, exist_ok=True)
    print("IG_SERVING", d, flush=True)
    while not (d / "stop").exists():
        reqs = sorted((d / "req").glob("*.json"))
        if not reqs:
            time.sleep(0.2)
            continue
        f = reqs[0]
        try:
            req = json.loads(f.read_text())
        except Exception:  # noqa: BLE001
            time.sleep(0.1)
            continue
        try:
            os.rename(f, d / "req" / (f.name + ".taken"))
        except OSError:
            continue
        try:
            tr_, probs_, sha_ = GS.load_checked(req["plan"])
            save_ = req.get("save")
            lay = (RUNDIR / req["layout"]) if req.get("layout") else None
            out_ = []
            for sd in req["seeds"]:
                out_.append(run_trial(int(sd), req.get("pose", "back"), traj_=tr_, layout_=lay, stop_t=req.get("stop_t"), hold=req.get("hold"),
                                      landed_item=(req.get("landed") or {}).get(str(sd)), no_rand=bool(req.get("no_rand")), save=save_))
            (d / "res" / (req["id"] + ".json")).write_text(json.dumps({"id": req["id"], "problems": probs_, "trials": out_}, default=str))
        except Exception:  # noqa: BLE001
            (d / "res" / (req["id"] + ".json")).write_text(json.dumps({"id": req["id"], "error": traceback.format_exc()}))
        (d / "req" / (f.name + ".taken")).unlink(missing_ok=True)


try:
    r = main()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "result.json").write_text(json.dumps(r, default=str))
    print("IG_DONE", f"{r.get('stood')}/{r.get('n')} stood", flush=True)
except Exception:
    print("IG_TRACE", traceback.format_exc(), flush=True)
finally:
    app.close()
