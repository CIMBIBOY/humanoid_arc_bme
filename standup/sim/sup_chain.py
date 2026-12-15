"""Isaac full chain driven by the behaviour supervisor (humanoid_arc_bme/behaviour) over DDS, exactly as on the robot.

This process is ONLY physics + the world around the robot: Isaac (G1 29 DoF + Dex3, house scene, thick floor, extra arm colliders,
contact reports), rt/lowstate at 200 Hz on a private loopback DDS domain, and the motors applying the newest valid rt/lowcmd.
The supervisor is a separate process (`python -m humanoid_arc_bme.behaviour run --sim-loopback`): it spawns the real patched SONIC deploy
behind its gates, runs the get-up plan, the hand-over, the fall guard and the reflex; nothing of it runs in here.
The harness plays the operator (getup with confirm_clear on the control socket), the runtime (slow walk messages to the gateway input,
the `grab` sub-mode) and the world (a push = a horizontal velocity step of the root in --push-dir, with a ladder if the robot stays up).

Cycle k: robot lying -> operator getup -> GETUP -> HANDOVER -> SONIC (stand 3 s, walk ~1 m, idle, sub-mode grab) -> push -> FALL_REFLEX
-> SETTLE; then one more get-up at the end. SIM-ONLY: a robot that lands on its side (no plan) is turned onto its back in place
(teleport, counted), the floor slabs are 1 m thick, the push is a velocity step.

Per cycle, from a DDS tap on rt/lowcmd (writer = publication handle; the first writer is the supervisor, every other handle a SONIC
deploy) and from simulator truth: stood, pitch-gyro peak in the 3 s after SONIC's first command, guard latency (fall onset = last
instant with tilt < 12 deg before the pelvis drops below 0.5 m, to the supervisor's first command after SONIC), the silent gap at the
fire (SONIC's last command to the guard's first), landed pose, hand-floor and head-floor contacts and the head's lowest point during the reflex, writer switches (a clean cycle
has 2: supervisor -> SONIC, SONIC -> supervisor; more = two writers interleaved).

Run: standup/sim/run_instance.sh NAME IDX SEED CYCLES (sup_chain.py is its default script; env in py.sh and run_instance.sh)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEPS = Path(os.environ.get("ARC_DEPS", str(REPO / ".deps")))   # numpy<2 overlay (py.sh exports it)
if not os.environ.get("ISAAC_PYSH"):
    sys.exit("sup_chain.py: run it through standup/sim/py.sh (it sets ISAAC_PYSH, Isaac's python.sh, which runs the supervisor process)")
PYSH = Path(os.environ["ISAAC_PYSH"])

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--cycles", type=int, default=2, help="full cycles (get-up .. fall); one get-up-only cycle follows")
ap.add_argument("--zmq-out-port0", type=int, default=5900, help="port base: deploy output, control, gateway input, SONIC input")
ap.add_argument("--deploy-dir", default=os.environ.get("DEPLOY", ""))
ap.add_argument("--deploy-ld", default=os.environ.get("LDP", ""))
ap.add_argument("--push-ladder", type=float, nargs="+", default=[1.4, 1.7, 2.0, 2.4], help="m/s velocity steps (direction: --push-dir)")
ap.add_argument("--push-dir", choices=("backward", "forward", "left", "right"), default="backward",
                help="push direction in the robot's heading frame (the robot falls that way): backward -> supine, forward -> prone")
ap.add_argument("--walk-s", type=float, default=3.0)
ap.add_argument("--walk-speed", type=float, default=0.35)
ap.add_argument("--getup-timeout", type=float, default=420.0, help="wall s from the getup request to SONIC (includes the deploy load)")
ap.add_argument("--floor-thick", type=float, default=1.0)
ap.add_argument("--stream", type=int, default=0)
ap.add_argument("--max-wall", type=float, default=3600.0)
ap.add_argument("--overrun-factor", type=float, default=0.0, help="SIM ONLY on a loaded shared PC: the get-up runner's loop-overrun factor "
                "(layout 2.0: one period > 3 dt or 3 > 2 dt = fault); 0 = layout as pinned")
sys.path.insert(0, str(REPO))
from humanoid_arc_bme.isaac import recorder as REC  # noqa: E402  (stdlib only at import time)
REC.add_args(ap)                                    # --record OUT.mp4 (+ --record-cam/size/fps/fixed/distance)
args = ap.parse_args()
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
sys.path.insert(0, str(REPO))

from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("sup_chain", lidar=False)


def free(port: int) -> bool:
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # as ZMQ binds: a TIME_WAIT left by the previous run is not "in use"
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def main(out: dict) -> None:
    import numpy as np
    from humanoid_arc_bme.behaviour import plans as P
    from humanoid_arc_bme.behaviour.client import BehaviourClient
    from humanoid_arc_bme.behaviour.standup_core import SS
    from humanoid_arc_bme.isaac import scene as SC
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.onboard.runtime.groot_controller import ZmqPubTransport, build_planner_message

    run_dir = Path(args.out).parent
    P0 = args.zmq_out_port0
    ports = {"deploy_out": P0, "control": P0 + 1, "input": P0 + 2, "sonic": P0 + 3}
    busy = [p for p in ports.values() if not free(p)]
    if busy:
        raise RuntimeError(f"ports in use: {busy}")

    def setup_hook(b):
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        for p in stage.Traverse():
            if str(p.GetPath()).startswith(b.robot.prim_path) and p.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.0)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from colliders import add_extra_colliders
        add_extra_colliders(stage, b.robot.prim_path)
        for p in stage.Traverse():
            if "/Structure/Floors/" in str(p.GetPath()) and p.GetTypeName() == "Cube":
                ops = UsdGeom.Xformable(p).GetOrderedXformOps()
                m = Gf.Matrix4d(ops[0].Get())
                m[2][2], m[3][2] = float(args.floor_thick), -0.5 * float(args.floor_thick)
                ops[0].Set(m)

    bench = Bench(args.scene, str(run_dir / "bench"), realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir,
                  deploy_ld=args.deploy_ld, defer_boot=True, setup_hook=setup_hook, seed=args.seed)
    sim, robot, art = bench.sim, bench.robot, bench.robot.art
    bench.deploy.tx._sock.close(0)                     # the bench's own ZMQ sender: unused (the supervisor's gateway talks to SONIC)
    sim.decim = 1                                      # rt/lowstate at 200 Hz (the get-up runner's precheck needs >= 100/s; robot: 500)
    art.set_enabled_self_collisions(np.array([True]))
    from pxr import PhysxSchema, Sdf, UsdPhysics, UsdShade
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    mat = UsdShade.Material.Define(stage, Sdf.Path("/World/SupFloorMat"))          # friction 1.0, combine min
    mapi = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    mapi.CreateStaticFrictionAttr(1.0), mapi.CreateDynamicFrictionAttr(1.0), mapi.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr().Set("min")
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")

    rec_ref: dict = {}
    rec = None
    if args.record:                                     # third-person video on its own frame schedule of sim time (isaac/recorder.py)
        def rec_status():
            st = (rec_ref.get("S") or {}).get("st") or {}
            return [f"{st.get('state', '-')}  {st.get('sub_mode') or ''}".rstrip(), f"guard: {st.get('fall_guard', '-')}   plan: {st.get('plan') or '-'}"]
        rec = REC.attach(bench.sim, bench.robot, args.record, REC.config_from_args(args), status_cb=rec_status, clearance=bench.obstacles)
        rec.hold_cb = lambda: ((rec_ref.get("S") or {}).get("st") or {}).get("state") == "HANDOVER"   # a render stalls rt/lowstate; the hand-over refuses a >20 ms gap
        PROCS["rec"] = rec

    # ------------------------------------------------------------ contacts (hands vs floor), the rt/lowcmd tap, truth
    bn = list(art.body_names)
    HAND = {n for n in bn if "hand" in n or "wrist" in n}
    cont = {"on": False, "n": 0, "pairs": {}, "head": 0}
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    def on_contact(headers, _data):
        if not cont["on"]:
            return
        for h in headers:
            if h.type.name.endswith("LOST"):
                continue
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            c0, c1 = str(PhysicsSchemaTools.intToSdfPath(h.collider0)), str(PhysicsSchemaTools.intToSdfPath(h.collider1))
            for a, b, col in ((a0, a1, c0), (a1, a0, c1)):
                if not (a.startswith(robot.prim_path) and "/floors/" in b.lower()):
                    continue
                if a.split("/")[-1] in HAND:
                    cont["n"] += 1
                    k = a.split("/")[-1]
                    cont["pairs"][k] = cont["pairs"].get(k, 0) + 1
                if "head_link" in col:                  # the head shell is part of the torso body: told apart by its collider
                    cont["head"] += 1
    _csub = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)  # noqa: F841 (kept alive)

    from cyclonedds.qos import Policy, Qos
    from cyclonedds.sub import DataReader
    tap = DataReader(bench.link._dp, bench.link._topics["rt/lowcmd"], qos=Qos(Policy.History.KeepLast(512)))
    W = {"sup": None, "last": None, "msgs": []}        # msgs: (sim t, 'sup'|'sonic', handle)
    TR: list = []                                       # (sim t, pelvis z, tilt, gyro_y, head z min)
    # the head: its shell mesh points in the torso_link frame (fixed joint), so its lowest point follows from the torso pose alone
    from pxr import Usd, UsdGeom
    xc = UsdGeom.XformCache(0)
    torso_m = xc.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{robot.prim_path}/torso_link"))
    head_pts = []
    for d in Usd.PrimRange(stage.GetPrimAtPath(f"{robot.prim_path}/torso_link/visuals/head_link"), Usd.TraverseInstanceProxies()):
        if d.GetTypeName() == "Mesh" and d.GetAttribute("points").Get() is not None:
            m = xc.GetLocalToWorldTransform(d) * torso_m.GetInverse()           # row-vector convention: p_torso = p_mesh * m
            P_ = np.asarray(d.GetAttribute("points").Get(), float)
            head_pts.append((np.c_[P_, np.ones(len(P_))] @ np.asarray(m))[:, :3])
    head_pts = np.concatenate(head_pts)[::max(1, sum(len(x) for x in head_pts) // 20000)]
    i_torso = bn.index("torso_link")

    def head_min_z() -> float:
        T = np.asarray(art._physics_view.get_link_transforms())[0][i_torso]       # x y z qx qy qz qw
        qx, qy, qz, qw = T[3:7]
        R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                      [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                      [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
        return float(T[2] + (head_pts @ R[2]).min())
    push = {"dv": None, "t": None}

    def phys_cb(_s):
        for x in tap.take(N=512):
            if type(x).__name__ == "InvalidSample":
                continue
            h = x.sample_info.publication_handle
            W["sup"] = W["sup"] if W["sup"] is not None else h
            W["msgs"].append((sim.t, "sup" if h == W["sup"] else "sonic", h))
        if push["dv"] is not None:
            v = np.asarray(art.get_velocities())[0].copy()
            v[:3] += push["dv"]
            art.set_velocities(v[None])
            push["t"], push["dv"] = sim.t, None
    sim.every(sim.dt, phys_cb)

    def truth_cb(_s):
        t = robot.truth()
        g = 0.0 if sim.state is None else float(sim.state.gyro[1])
        TR.append((sim.t, t["pos"][2], t["tilt_deg"], g, head_min_z()))
    sim.every(0.02, truth_cb)

    # ------------------------------------------------------------ spawn lying on the back
    man, obst = bench.man, bench.obstacles
    sx, sy, _ = SC.spawn_pose(man)
    back = P.load_plan(P.BACK_PLAN)
    lim = np.asarray(art.get_dof_limits()).reshape(-1, len(robot.dof_names), 2)[0][robot.i_motor]
    rng = np.random.default_rng(args.seed)

    def qmul(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

    def spawn_back(xy, yaw):
        qa = np.zeros(len(robot.dof_names))
        qa[robot.i_motor] = np.clip(np.asarray(back.traj["q_ref"][0], float) + rng.uniform(-0.05, 0.05, 29), lim[:, 0], lim[:, 1])
        pt = -math.pi / 2
        q = qmul(np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]), np.array([math.cos(pt / 2), 0, math.sin(pt / 2), 0]))
        for z in (1.0, None):
            if z is None:
                z = 1.0 - float(np.min(np.asarray(art._physics_view.get_link_transforms())[0][:, 2])) + 0.04
            art.set_world_poses(np.array([[xy[0], xy[1], z]]), q[None])
            art.set_velocities(np.zeros((1, 6)))
            art.set_joint_positions(qa[None])
            art.set_joint_velocities(np.zeros((1, len(robot.dof_names))))
            sim.advance(0.01)

    best_h = max((i * math.pi / 8 for i in range(16)), key=lambda h: SC.free_run(obst, sx, sy, h, 0.35, max_m=4.0))
    out["walk_heading"], out["walk_free_m"] = best_h, SC.free_run(obst, sx, sy, best_h, 0.35, max_m=4.0)
    spawn_back((sx, sy), float(rng.uniform(-math.pi, math.pi)))
    sim.advance(2.0)

    # ------------------------------------------------------------ the supervisor process
    sup_dir = run_dir / "sup"
    cfg = {"iface": "lo", "run_dir": str(sup_dir), "control_endpoint": f"tcp://127.0.0.1:{ports['control']}",
           "sonic_input_endpoint": f"tcp://127.0.0.1:{ports['input']}",
           "sonic": {"deploy_dir": args.deploy_dir, "zmq_port": ports["sonic"], "ld_library_path": args.deploy_ld, "exclusive_host": False,
                     "extra_args": ["--disable-crc-check", "--zmq-out-port", str(ports["deploy_out"])]},
           "supervisor": {"auto_getup": False}, "fall_guard": {"cfg": {"tilt_step": 15}}}
    if args.overrun_factor:
        cfg["getup_layout_overrides"] = {"safety": {"overrun_factor": args.overrun_factor}}
    (run_dir / "behaviour_sim.yaml").write_text(json.dumps(cfg, indent=1))       # JSON is YAML
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(DEPS), str(REPO), *filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep))])
    env["LD_LIBRARY_PATH"] = os.environ.get("ARC_DDS_LD", "")
    slog = open(run_dir / "supervisor.log", "w")
    sup = subprocess.Popen([str(PYSH), "-m", "humanoid_arc_bme.behaviour", "run", "--config", str(run_dir / "behaviour_sim.yaml"), "--sim-loopback"],
                           cwd=str(REPO), env=env, stdout=slog, stderr=subprocess.STDOUT, start_new_session=True)
    out["supervisor_pid"] = sup.pid
    PROCS["sup"], PROCS["sonic_port"] = sup, ports["sonic"]
    (run_dir / "supervisor.pid").write_text(str(sup.pid))
    print(f"[sup_chain] supervisor pid {sup.pid}", flush=True)

    # ------------------------------------------------------------ operator / runtime side (status poller thread)
    S = {"st": None, "t": 0.0, "deploy_pids": set()}
    rec_ref["S"] = S
    reqs: queue.SimpleQueue = queue.SimpleQueue()
    stop_poll = threading.Event()

    def poller():
        c = BehaviourClient(cfg["control_endpoint"], timeout_s=1.0)
        while not stop_poll.is_set():
            try:
                op, kw, box = reqs.get(timeout=0.1)
                box["rep"] = c.request(op, **kw)
                box["done"] = True
            except queue.Empty:
                pass
            st = c.status()
            if st.get("state"):
                S["st"], S["t"] = st, time.time()
                if (st.get("sonic") or {}).get("pid"):
                    S["deploy_pids"].add(int(st["sonic"]["pid"]))
                    out["deploy_pids"] = sorted(S["deploy_pids"])
        c.close()
    threading.Thread(target=poller, daemon=True).start()

    def request(op, **kw):
        box = {"done": False}
        reqs.put((op, kw, box))
        w0 = time.time()
        while not box["done"] and time.time() - w0 < 5:
            sim.advance(0.02)
        t_rep = time.time()
        while S["t"] <= t_rep and time.time() - t_rep < 3:   # a status taken after the reply (state() is never stale afterwards)
            sim.advance(0.02)
        return box.get("rep", {"ok": False, "error": "no reply"})

    def state():
        return (S["st"] or {}).get("state")

    def wait(cond, wall_s, step=0.02):
        w0 = time.time()
        while time.time() - w0 < wall_s:
            if cond():
                return True
            if sup.poll() is not None:
                raise RuntimeError(f"supervisor exited ({sup.returncode})")
            sim.advance(step)
        return cond()

    rt = ZmqPubTransport(cfg["sonic_input_endpoint"], connect=True)
    t_wall0 = time.time()
    if not wait(lambda: state() in ("LYING", "SETTLE"), 120):
        raise RuntimeError(f"supervisor never reported LYING (state {state()})")

    cycles, n_ok = [], 0
    for k in range(args.cycles + 3):                    # up to 2 failed get-ups do not use up a cycle
        c = {"k": k, "notes": []}
        cycles.append(c)
        out["cycles"] = cycles
        if time.time() - t_wall0 > args.max_wall:
            c["notes"].append("wall budget spent")
            break
        st = S["st"]
        c["start_pose"], c["plan"] = st["pose"], st["plan"]
        if st["plan"] is None:                          # side / other: sim-only teleport onto the back (the operator would roll it)
            tr = robot.truth()
            spawn_back(tr["pos"][:2], tr["yaw"])
            c["notes"].append(f"teleported onto the back from pose {st['pose']}")
            wait(lambda: (S["st"] or {}).get("plan") is not None, 30)
        n0 = len(W["msgs"])
        t_req = sim.t
        for _ in range(10):                             # retry a refusal while the last deploy is still being terminated, and (SIM ONLY: loaded host,
            rep = request("getup", confirm_clear=True)  # the sim can fall under the runner's 100 lowstate/s precheck, wall time) a slow-sim one
            if rep.get("ok") or not any(m in str(rep.get("error")) for m in ("still runs", "lowstate rate")):
                break
            wait(lambda: False, 3.0)
        c["getup_reply"] = rep
        if not rep.get("ok"):
            c["notes"].append("getup refused")
            break
        wait(lambda: state() in ("SONIC", "SETTLE", "LYING", "FAULT", "STOPPED", "DAMP"), args.getup_timeout)   # DAMP = the get-up faulted (plan deviation)
        c["state_after_getup"] = state()
        msgs = W["msgs"][n0:]
        t_plan = next((t for t, w, _ in msgs if w == "sup"), None)
        t_son = next((t for t, w, _ in msgs if w == "sonic"), None)
        c["getup_s"] = None if (t_plan is None or t_son is None) else round(t_son - t_plan, 2)
        c["load_s"] = None if t_plan is None else round(t_plan - t_req, 1)
        if state() != "SONIC" or t_son is None:
            c["notes"].append(f"no SONIC (state {state()})")
            c["events"] = (S["st"] or {}).get("events")
            out["getup_failures"] = out.get("getup_failures", 0) + 1
            if state() == "FAULT" or out["getup_failures"] > 2:
                break
            wait(lambda: state() in ("SETTLE", "LYING", "STOPPED"), 60)
            continue
        sim.advance(3.0)
        win = [x for x in TR if t_son <= x[0] <= t_son + 3.0]
        c["swap_pitch_gyro_peak"] = round(max(abs(x[3]) for x in win), 3) if win else None
        c["stood"] = bool(TR[-1][1] > 0.6 and TR[-1][2] < 30)
        c["status_sonic"] = {kk: S["st"][kk] for kk in ("sub_mode", "fall_guard", "sonic")}
        n_ok += 1
        if n_ok > args.cycles:                           # the final get-up only
            break
        # walk ~1 m along the freest heading (deploy frame = the robot's yaw at SONIC's start), then idle and grab
        yaw0 = robot.truth()["yaw"]
        h = best_h - yaw0
        mv = (math.cos(h), math.sin(h), 0.0)
        w0, p0 = sim.t, np.asarray(robot.truth()["pos"][:2])
        while sim.t - w0 < args.walk_s and state() == "SONIC":
            rt.send(build_planner_message(1, mv, mv, args.walk_speed))
            sim.advance(0.05)
        for _ in range(30):
            rt.send(SS.planner_idle_message())
            sim.advance(0.05)
        c["walked_m"] = round(float(np.linalg.norm(np.asarray(robot.truth()["pos"][:2]) - p0)), 2)
        c["grab_reply"] = request("sub_mode", value="grab")
        sim.advance(0.5)
        c["guard_in_grab"] = (S["st"] or {}).get("fall_guard")
        c["stood_before_push"] = bool(TR[-1][1] > 0.6 and state() == "SONIC")
        n1 = len(W["msgs"])
        for dv in args.push_ladder:
            hd = robot.truth()["yaw"]
            fwd = np.array([math.cos(hd), math.sin(hd), 0.0])
            push["dv"] = dv * {"backward": -fwd, "forward": fwd, "left": np.array([-fwd[1], fwd[0], 0.0]), "right": np.array([fwd[1], -fwd[0], 0.0])}[args.push_dir]
            cont.update(n=0, pairs={}, head=0)
            sim.advance(0.04)
            c["push_dv"], c["push_t"] = dv, push["t"]
            if wait(lambda: state() not in ("SONIC",), 3.0):
                break
        c["state_after_push"] = state()
        cont["on"] = True
        wait(lambda: state() in ("SETTLE", "LYING", "FAULT", "STOPPED"), 40)
        cont["on"] = False
        st = S["st"]
        c["landed_pose"], c["next_plan"], c["state_end"] = st["pose"], st["plan"], st["state"]
        c["hand_floor_contacts"], c["hand_floor_pairs"] = cont["n"], dict(cont["pairs"])
        c["head_floor_contacts"] = cont["head"]
        c["head_min_z"] = round(min(x[4] for x in TR if x[0] >= c["push_t"]), 3)        # lowest point of the head shell from the push on
        msgs = W["msgs"][n1:]
        t_g = next((t for t, w, _ in msgs if w == "sup"), None)
        if t_g is not None:
            son_before = [t for t, w, _ in msgs if w == "sonic" and t <= t_g]
            c["fire_gap_s"] = round(t_g - son_before[-1], 4) if son_before else None
            c["sonic_msgs_after_guard"] = sum(1 for t, w, _ in msgs if w == "sonic" and t > t_g)
            tr_ = [x for x in TR if x[0] >= c["push_t"] - 0.1]
            t_low = next((x[0] for x in tr_ if x[1] < 0.5), None)
            on = [x[0] for x in tr_ if x[2] < 12 and (t_low is None or x[0] <= t_low)]
            c["fall_onset_t"] = on[-1] if on else None
            c["guard_latency_s"] = None if not on else round(t_g - on[-1], 3)
            c["guard_after_push_s"] = round(t_g - c["push_t"], 3)
        else:
            c["notes"].append("no supervisor command after the push (the guard did not fire)")
        allm = W["msgs"][n0:]
        sw = [(t, w) for (t, w, _), (_t0, w0_, _h0) in zip(allm[1:], allm[:-1]) if w != w0_]
        c["writer_switches"] = len(sw)
        c["switches"] = [(round(t, 3), w) for t, w in sw[:12]]
        c["sonic_handles"] = len({hh for _, w, hh in allm if w == "sonic"})
        c["events"] = st.get("events")
        print("[sup_chain] CYCLE", json.dumps({kk: c.get(kk) for kk in ("k", "stood", "swap_pitch_gyro_peak", "guard_latency_s", "fire_gap_s", "landed_pose",
                                                                       "hand_floor_contacts", "head_floor_contacts", "head_min_z", "writer_switches", "sonic_msgs_after_guard", "notes")}), flush=True)
        Path(args.out).write_text(json.dumps(out, default=str))
        wait(lambda: state() in ("SETTLE", "LYING"), 10)
    out["wall_s"] = round(time.time() - t_wall0, 1)
    _st = sorted(sim.step_times) or [0.0]                # the loop period seen by the supervisor: how long each physics step took (render frames included)
    _pr = sim.prof_snapshot()
    out["sim_perf"] = {"sim_t": round(sim.t, 1), "rtf_median_step": round(sim.rtf(), 3), "step_ms": {"p50": round(1e3 * _st[len(_st) // 2], 2), "p95": round(1e3 * _st[int(len(_st) * .95)], 2),
                       "p99": round(1e3 * _st[int(len(_st) * .99)], 2), "max": round(1e3 * _st[-1], 1)}, "steps_gt20ms": sum(1 for v in _st if v > 0.02),
                       "lag_max_ms": round(1e3 * _pr["lag_max"], 1), "lag_gt50ms": _pr.get("lag_gt50ms", 0), "lag_gt100ms": _pr.get("lag_gt100ms", 0)}
    out["final_state"] = state()
    # ------------------------------------------------------------ teardown: damp (stop gate + damping), then the supervisor exits
    if state() in ("SONIC", "POLICY_HOLD"):
        request("damp")
        wait(lambda: state() in ("SETTLE", "DAMP", "LYING"), 20)
        wait(lambda: state() in ("SETTLE", "LYING"), 15)
    out["supervisor_status_end"] = S["st"]
    stop_poll.set()
    os.killpg(sup.pid, signal.SIGTERM)                 # python.sh (bash) + its python: the supervisor's own session (the deploy has another)
    w0 = time.time()
    while group_alive(sup.pid) and time.time() - w0 < 15:
        sim.advance(0.05)
    out["supervisor_exit"] = sup.poll()
    out["supervisor_group_alive_after_15s"] = group_alive(sup.pid)
    rt.close()


OUT: dict = {"args": vars(args)}
PROCS: dict = {}


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def cleanup() -> None:
    """Only what this run started: the supervisor (its Popen object, never a recycled pid) and deploys it reported, re-identified by
    their command line (the deploy binary with this run's private SONIC port)."""
    if PROCS.get("rec") is not None:
        OUT["recorder"] = PROCS["rec"].close()           # finish the MP4 (idempotent)
    sup = PROCS.get("sup")
    if sup is not None:
        w0 = time.time()
        while group_alive(sup.pid) and time.time() - w0 < 5:
            time.sleep(0.1)
        if group_alive(sup.pid):
            for pf in sorted((Path(args.out).parent / "sup").glob("*/pid")):     # evidence first: all-thread stacks into <run>/stall.log
                try:
                    os.kill(int(pf.read_text()), signal.SIGUSR1)
                    OUT["supervisor_usr1"] = True
                except (OSError, ValueError):
                    pass
            time.sleep(0.5)
            os.killpg(sup.pid, signal.SIGKILL)
            OUT["supervisor_killed"] = True
        sup.poll()
    for p in OUT.get("deploy_pids") or []:
        try:
            argv = open(f"/proc/{int(p)}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if any(a.endswith(b"g1_deploy_onnx_ref") for a in argv) and str(PROCS.get("sonic_port")).encode() in argv:
            os.kill(int(p), signal.SIGKILL)
            OUT.setdefault("killed_deploys", []).append(int(p))
try:
    main(OUT)
    print("SUP_CHAIN_DONE", flush=True)
except Exception:
    OUT["trace"] = traceback.format_exc()
    print("SUP_CHAIN_TRACE", OUT["trace"], flush=True)
finally:
    Path(args.out).write_text(json.dumps(OUT, default=str))
    cleanup()
    Path(args.out).write_text(json.dumps(OUT, default=str))
    app.close()
