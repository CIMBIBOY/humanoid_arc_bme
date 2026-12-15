"""Isaac full chain driven by the behaviour supervisor (humanoid_arc_bme/behaviour) over DDS, exactly as on the robot.

This process is ONLY physics + the world around the robot: Isaac (G1 29 DoF + Dex3, house scene, thick floor, extra arm colliders,
contact reports), rt/lowstate at 200 Hz on a private loopback DDS domain, and the motors applying the newest valid rt/lowcmd.
The supervisor is a separate process (`python -m humanoid_arc_bme.behaviour run --sim-loopback`): it spawns the real patched SONIC deploy
behind its gates, runs the get-up plan, the hand-over, the fall guard and the reflex; nothing of it runs in here.
The harness plays the operator (getup with confirm_clear on the control socket), the runtime (slow walk messages to the gateway input,
the `grab` sub-mode) and the world (a push = a horizontal velocity step of the root, with a ladder if the robot stays up).

Cycle k: robot lying -> operator getup -> GETUP -> HANDOVER -> SONIC (stand 3 s, walk ~1 m, idle, sub-mode grab) -> push -> FALL_REFLEX
-> SETTLE; then one more get-up at the end. SIM-ONLY: a robot that lands on its side (no plan) is turned onto its back in place
(teleport, counted), the floor slabs are 1 m thick, the push is a velocity step.

Per cycle, from a DDS tap on rt/lowcmd (writer = publication handle; the first writer is the supervisor, every other handle a SONIC
deploy) and from simulator truth: stood, pitch-gyro peak in the 3 s after SONIC's first command, guard latency (fall onset = last
instant with tilt < 12 deg before the pelvis drops below 0.5 m, to the supervisor's first command after SONIC), the silent gap at the
fire (SONIC's last command to the guard's first), landed pose, hand-floor contacts during the reflex, writer switches (a clean cycle
has 2: supervisor -> SONIC, SONIC -> supervisor; more = two writers interleaved).

Run: standup/sim/run_instance.sh NAME IDX SEED CYCLES (sup_chain.py is its default script; env in py.sh and run_instance.sh)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if not os.environ.get("ISAAC_PYSH"):
    sys.exit("sup_chain.py: run it through standup/sim/py.sh (it sets ISAAC_PYSH, Isaac's python.sh, which runs the supervisor process)")

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--cycles", type=int, default=2, help="full cycles (get-up .. fall); one get-up-only cycle follows")
ap.add_argument("--zmq-out-port0", type=int, default=5900, help="port base: deploy output, control, gateway input, SONIC input")
ap.add_argument("--deploy-dir", default=os.environ.get("DEPLOY", ""))
ap.add_argument("--deploy-ld", default=os.environ.get("LDP", ""))
ap.add_argument("--push-ladder", type=float, nargs="+", default=[1.4, 1.7, 2.0, 2.4], help="m/s velocity steps, against the heading")
ap.add_argument("--push-modes", nargs="+", default=["back"], choices=["back", "fwd", "walkstart"],
                help="one per full cycle, repeated: back = against the heading after a walk, idle and grab (the robot falls backwards); fwd = the same "
                     "along the heading (falls forwards); walkstart = no walk before: the walk command is sent and the first ladder push comes 0.15 s "
                     "later (the guard's commanded-step flag is set), the rest of the ladder follows while it keeps walking")
ap.add_argument("--walk-s", type=float, default=3.0)
ap.add_argument("--walk-speed", type=float, default=0.35)
ap.add_argument("--getup-timeout", type=float, default=420.0, help="wall s from the getup request to SONIC (includes the deploy load)")
ap.add_argument("--floor-thick", type=float, default=1.0)
ap.add_argument("--stream", type=int, default=0)
ap.add_argument("--max-wall", type=float, default=3600.0)
ap.add_argument("--overrun-factor", type=float, default=0.0, help="SIM ONLY on a loaded shared PC: the get-up runner's loop-overrun factor "
                "(layout 2.0: one period > 3 dt or 3 > 2 dt = fault); 0 = layout as pinned")
args = ap.parse_args()
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
sys.path.insert(0, str(REPO))

from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("sup_chain", lidar=False)


def main(out: dict) -> None:
    import numpy as np
    from humanoid_arc_bme.behaviour.standup_core import SS
    from humanoid_arc_bme.isaac import scene as SC
    from humanoid_arc_bme.isaac import supervised as SV
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.onboard.runtime.groot_controller import build_planner_message

    run_dir = Path(args.out).parent
    ports = SV.Ports.from_base(args.zmq_out_port0)
    busy = ports.busy()
    if busy:
        raise RuntimeError(f"ports in use: {busy}")
    bench = Bench(args.scene, str(run_dir / "bench"), realtime=True, controller="sonic", role="physics", defer_boot=True,
                  setup_hook=SV.stage_hook(args.floor_thick), seed=args.seed, supervisor=ports)
    SV.finish_world(bench)
    sim, robot, art, link = bench.sim, bench.robot, bench.robot.art, bench.deploy.link       # link: the supervisor's control socket (status poller, requests)

    # ------------------------------------------------------------ contacts (hands vs floor), the rt/lowcmd tap, truth
    bn = list(art.body_names)
    HAND = {n for n in bn if "hand" in n or "wrist" in n}
    HEAD = {n for n in bn if n.startswith("head") or n.startswith("torso")}
    cont = {"on": False, "n": 0, "pairs": {}, "head": {}}
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    def on_contact(headers, _data):
        if not cont["on"]:
            return
        for h in headers:
            if h.type.name.endswith("LOST"):
                continue
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            for a, b in ((a0, a1), (a1, a0)):
                k = a.split("/")[-1]
                if a.startswith(robot.prim_path) and k in HAND and "/floors/" in b.lower():
                    cont["n"] += 1
                    cont["pairs"][k] = cont["pairs"].get(k, 0) + 1
                elif a.startswith(robot.prim_path) and k in HEAD and "/floors/" in b.lower():
                    cont["head"][k] = cont["head"].get(k, 0) + 1
    _csub = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)  # noqa: F841 (kept alive)

    from cyclonedds.qos import Policy, Qos
    from cyclonedds.sub import DataReader
    tap = DataReader(bench.link._dp, bench.link._topics["rt/lowcmd"], qos=Qos(Policy.History.KeepLast(512)))
    W = {"sup": None, "last": None, "msgs": []}        # msgs: (sim t, 'sup'|'sonic', handle)
    TR: list = []                                       # (sim t, z, tilt, gyro_y)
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
        TR.append((sim.t, t["pos"][2], t["tilt_deg"], g))
    sim.every(0.02, truth_cb)

    # ------------------------------------------------------------ spawn lying on the back
    sx, sy, _ = SC.spawn_pose(bench.man)
    rng = np.random.default_rng(args.seed)
    best_h = max((i * math.pi / 8 for i in range(16)), key=lambda h: SC.free_run(bench.obstacles, sx, sy, h, 0.35, max_m=4.0))
    out["walk_heading"], out["walk_free_m"] = best_h, SC.free_run(bench.obstacles, sx, sy, best_h, 0.35, max_m=4.0)
    SV.spawn_lying(bench, (sx, sy), float(rng.uniform(-math.pi, math.pi)), rng)
    sim.advance(2.0)

    # ------------------------------------------------------------ the supervisor process
    sup_dir = run_dir / "sup"
    cfg = SV.sim_config(ports, sup_dir, bench.link.domain, args.deploy_dir, args.deploy_ld, args.overrun_factor)
    sup = SV.start_supervisor(cfg, run_dir, os.environ["ISAAC_PYSH"])
    out["supervisor_pid"] = sup.pid
    PROCS["sup"], PROCS["link"], PROCS["sonic_port"] = sup, link, ports.sonic
    print(f"[sup_chain] supervisor pid {sup.pid}", flush=True)

    # ------------------------------------------------------------ operator / runtime side
    def request(op, **kw):
        box = link.submit(op, **kw)
        w0 = time.time()
        while not box["done"] and time.time() - w0 < 5:
            sim.advance(0.02)
        t_rep = time.time()
        while link.status_t <= t_rep and time.time() - t_rep < 3:   # a status taken after the reply (state() is never stale afterwards)
            sim.advance(0.02)
        return box.get("rep", {"ok": False, "error": "no reply"})

    def state():
        return link.state

    def wait(cond, wall_s, step=0.02, each=None, sim_s=None):
        """Advance until cond() (True), wall_s wall seconds or (if given) sim_s simulated seconds; `each()` runs before every step (a held walk command)."""
        w0, t0 = time.time(), sim.t
        while time.time() - w0 < wall_s and (sim_s is None or sim.t - t0 < sim_s):
            if cond():
                return True
            if sup.poll() is not None:
                raise RuntimeError(f"supervisor exited ({sup.returncode})")
            if each is not None:
                each()
            sim.advance(step)
        return cond()

    rt = bench.deploy.tx                                 # the runtime's planner messages to the gateway input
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
        st = link.status
        c["start_pose"], c["plan"] = st["pose"], st["plan"]
        if st["plan"] is None:                          # side / other: sim-only teleport onto the back (the operator would roll it)
            tr = robot.truth()
            SV.spawn_lying(bench, tr["pos"][:2], tr["yaw"], rng)
            c["notes"].append(f"teleported onto the back from pose {st['pose']}")
            wait(lambda: (link.status or {}).get("plan") is not None, 30)
        n0 = len(W["msgs"])
        t_req = sim.t
        for _ in range(10):                             # a refusal while the last deploy is still being terminated: retry
            rep = request("getup", confirm_clear=True)
            if rep.get("ok") or "still runs" not in str(rep.get("error")):
                break
            wait(lambda: False, 3.0)
        c["getup_reply"] = rep
        if not rep.get("ok"):
            c["notes"].append("getup refused")
            break
        wait(lambda: state() in ("SONIC", "SETTLE", "LYING", "FAULT", "STOPPED"), args.getup_timeout)
        c["state_after_getup"] = state()
        msgs = W["msgs"][n0:]
        t_plan = next((t for t, w, _ in msgs if w == "sup"), None)
        t_son = next((t for t, w, _ in msgs if w == "sonic"), None)
        c["getup_s"] = None if (t_plan is None or t_son is None) else round(t_son - t_plan, 2)
        c["load_s"] = None if t_plan is None else round(t_plan - t_req, 1)
        if state() != "SONIC" or t_son is None:
            c["notes"].append(f"no SONIC (state {state()})")
            c["events"] = (link.status or {}).get("events")
            out["getup_failures"] = out.get("getup_failures", 0) + 1
            if state() == "FAULT" or out["getup_failures"] > 2:
                break
            wait(lambda: state() in ("SETTLE", "LYING", "STOPPED"), 60)
            continue
        sim.advance(3.0)
        win = [x for x in TR if t_son <= x[0] <= t_son + 3.0]
        c["swap_pitch_gyro_peak"] = round(max(abs(x[3]) for x in win), 3) if win else None
        c["stood"] = bool(TR[-1][1] > 0.6 and TR[-1][2] < 30)
        c["status_sonic"] = {kk: link.status[kk] for kk in ("sub_mode", "fall_guard", "sonic")}
        n_ok += 1
        if n_ok > args.cycles:                           # the final get-up only
            break
        mode = args.push_modes[(n_ok - 1) % len(args.push_modes)]
        c["push_mode"] = mode
        # walk ~1 m along the freest heading (deploy frame = the robot's yaw at SONIC's start), then idle and grab (walkstart: only the walk command)
        yaw0 = robot.truth()["yaw"]
        h = best_h - yaw0
        mv = (math.cos(h), math.sin(h), 0.0)

        def send_walk():
            if state() == "SONIC":
                rt.send(build_planner_message(1, mv, mv, args.walk_speed))
        if mode != "walkstart":
            w0, p0 = sim.t, np.asarray(robot.truth()["pos"][:2])
            while sim.t - w0 < args.walk_s and state() == "SONIC":
                send_walk()
                sim.advance(0.05)
            for _ in range(30):
                rt.send(SS.planner_idle_message())
                sim.advance(0.05)
            c["walked_m"] = round(float(np.linalg.norm(np.asarray(robot.truth()["pos"][:2]) - p0)), 2)
            c["grab_reply"] = request("sub_mode", value="grab")
            sim.advance(0.5)
            c["guard_in_grab"] = (link.status or {}).get("fall_guard")
        c["stood_before_push"] = bool(TR[-1][1] > 0.6 and state() == "SONIC")
        n1 = len(W["msgs"])
        each = send_walk if mode == "walkstart" else None
        if mode == "walkstart":                          # the first push inside the first 0.3 s of the walk start
            send_walk()
            sim.advance(0.15)
        for dv in args.push_ladder:
            hd = robot.truth()["yaw"]
            sign = 1.0 if mode == "fwd" else -1.0         # against the heading: the robot falls backwards; fwd: forwards
            push["dv"] = sign * dv * np.array([math.cos(hd), math.sin(hd), 0.0])
            cont.update(n=0, pairs={}, head={})
            sim.advance(0.04)
            c["push_dv"], c["push_t"] = dv, push["t"]
            if wait(lambda: state() not in ("SONIC",), 60.0, each=each, sim_s=2.0):
                break
        c["state_after_push"] = state()
        if state() == "SONIC":
            c["notes"].append(f"the robot stayed up through the whole ladder (up to {args.push_ladder[-1]} m/s)")
        cont["on"] = True
        wait(lambda: state() in ("SETTLE", "LYING", "FAULT", "STOPPED"), 40)
        cont["on"] = False
        st = link.status
        c["landed_pose"], c["next_plan"], c["state_end"] = st["pose"], st["plan"], st["state"]
        c["hand_floor_contacts"], c["hand_floor_pairs"], c["head_torso_floor_contacts"] = cont["n"], dict(cont["pairs"]), dict(cont["head"])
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
            c["fire_to_ground_s"] = None if t_low is None else round(t_low - t_g, 3)      # the lead time: the fire to the pelvis below 0.5 m
        else:
            c["notes"].append("no supervisor command after the push (the guard did not fire)")
        allm = W["msgs"][n0:]
        sw = [(t, w) for (t, w, _), (_t0, w0_, _h0) in zip(allm[1:], allm[:-1]) if w != w0_]
        c["writer_switches"] = len(sw)
        c["switches"] = [(round(t, 3), w) for t, w in sw[:12]]
        c["sonic_handles"] = len({hh for _, w, hh in allm if w == "sonic"})
        c["events"] = st.get("events")
        print("[sup_chain] CYCLE", json.dumps({kk: c.get(kk) for kk in ("k", "stood", "swap_pitch_gyro_peak", "guard_latency_s", "fire_gap_s", "landed_pose",
                                                                       "push_mode", "push_dv", "guard_after_push_s", "fire_to_ground_s", "hand_floor_contacts", "head_torso_floor_contacts", "writer_switches", "sonic_msgs_after_guard", "notes")}), flush=True)
        Path(args.out).write_text(json.dumps(out, default=str))
        wait(lambda: state() in ("SETTLE", "LYING"), 10)
    out["wall_s"] = round(time.time() - t_wall0, 1)
    out["final_state"] = state()
    # ------------------------------------------------------------ teardown: damp (stop gate + damping), then the supervisor exits
    out["supervisor_status_end"] = link.status
    out["supervisor_killed"] = SV.shutdown_supervisor(sup, link, lambda: sim.advance(0.05))
    out["supervisor_exit"] = sup.poll()
    out["supervisor_summary"] = SV.supervisor_summary(sup_dir)
    out["deploy_pids"] = link.pids


OUT: dict = {"args": vars(args)}
PROCS: dict = {}


def cleanup() -> None:
    """Only what this run started: the supervisor (its Popen object, never a recycled pid) and the deploys it reported."""
    from humanoid_arc_bme.isaac import supervised as SV
    sup = PROCS.get("sup")
    if sup is not None and SV.stop_supervisor(sup):
        OUT["supervisor_killed"] = True
    if "link" in PROCS:
        OUT["deploy_pids"] = PROCS["link"].pids
        OUT["killed_deploys"] = SV.kill_deploys(PROCS["link"].pids, PROCS["sonic_port"])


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
