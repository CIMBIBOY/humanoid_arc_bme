"""One full FETCH in Isaac with the robot's whole stack (RobotSession) and the real SONIC deploy (or the stand-in), judged on simulator truth.

    python.sh scripts/isaac/fetch_sim.py --scene <scene> --deploy-dir <..> --deploy-ld <..> --out fetch.json
        [--controller sonic|standin] [--seed S] [--dist 1.6] [--bearing-deg 120] [--distractor-side left|right] [--seconds 600]

Flow (the operator's view): the robot stands at P0 (its start pose, where the operator is) -> "bring me the red mug" -> Confirm WITH accept_relaxations
(the operator's permit; sent through the command gateway, as the UI does: /api/command, then /api/confirm) -> the executor searches (turns in place
in 40 deg steps until the memory confirms the red cup), walks to the table, docks, picks (skills/pick_object.py, top grasp), steps back from the
table (phase `backoff`, a fresh LIDAR costmap with a clear rear corridor is the condition: pipeline/perception/skill_exemption.py), turns to P0,
walks back to handover_standoff_m short of P0, presents the object, and when it waits at the hand-over this script says "release" (the operator
takes the object) -> the hand opens.

Scratch objects (not in the scene): a 0.60 x 0.60 m table (top at 0.76 m, as pick_skill_sim.TABLE) 1.6 m or more away from P0, at a bearing of
120-180 deg from the start heading so the robot must TURN to see it, with a RED mug (the target) and a BLUE mug 0.25 m to its side (the distractor:
the executor must take the red one). Both mugs have the vocabulary cup's size (r 0.04, h 0.10; config/vocabulary.yaml) and the semantic label
"cup#<id>", which is what GroundTruthSemantics turns into the detector class "cup"; the COLOUR is not labelled, it comes from the RGB pixels.
Table and mugs are created parked far away (before the physics views exist) and placed after the robot has stood up (the SONIC hold release makes a
0-0.3 m start transient), relative to the robot AS IT STANDS, on a spot that is free in the scene manifest (SC.clearance).

SUCCESS (all of): the executor ended `succeeded` after the hand-over AND the release; the red mug rose >= 0.05 m above its start height (truth)
while the executor was picking / returning / handing over; it ended within --near-m of P0 and off the table; the robot never fell.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--controller", choices=("sonic", "standin"), default=os.environ.get("HUMANOID_ARC_CONTROLLER", "sonic"), help="sonic = the real gear_sonic_deploy (needs --deploy-dir); standin = isaac/standin.py (lockstep)")
ap.add_argument("--deploy-dir", default=None)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--sentence", default="bring me the red mug")
ap.add_argument("--dist", type=float, default=1.6, help="P0 to the red mug (m); tried first, then 1.6 / 1.8 / 2.0 / 2.2 until the spot is free. Default the smallest of the 1.6-2.2 range: the d435 sees the mug largest")
ap.add_argument("--bearing-deg", type=float, default=None, help="table bearing from the start heading (+ = left, the way the search turns first); default: 120, 150, 180, -120, -150 in that order, the first free one")
ap.add_argument("--distractor-side", choices=("left", "right"), default="left", help="side of the red mug the blue mug stands on, 0.25 m away (the right hand picks: left = the side of the robot's body)")
ap.add_argument("--release-delay", type=float, default=2.0, help="s the operator needs to reach for the offered object, from the executor waiting at the hand-over to the 'release' sentence")
ap.add_argument("--near-m", type=float, default=1.0, help="the mug counts as 'near the operator' when it ends within this of P0: handover_standoff_m 0.6 + the 0.3 m arm reach + 0.1 m for a bounce")
ap.add_argument("--seconds", type=float, default=600.0, help="sim seconds the whole Fetch may take (SONIC runs in real time: wall time = this)")
ap.add_argument("--cameras", default="d435", help="rig cameras to render (the stack reads only d435; fewer = shorter render stalls for the real-time deploy, as c2g_sim)")
ap.add_argument("--sensor-hz", type=float, default=None, help="camera + lidar frame rate of the one-process bench (default: Bench's 2.0 under SONIC)")
ap.add_argument("--no-facing-state", action="store_true", help="do not give the SONIC controller a facing_state_path (c2g_sim passes one: yaw0 known -> facing lead clamp + facing_resync)")
ap.add_argument("--warm-cup-only", action="store_true", help="solve only the mug's grasp pocket before the run (default: every vocabulary object, as the robot does at start-up, so no background solve runs against the real-time deploy)")
ap.add_argument("--allow-no-lidar", action="store_true", help="start the Fetch even when the preflight finds no lidar costmap (the back-off will then fail closed)")
args, _ = ap.parse_known_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)                                              # where fastapi / httpx live for Isaac's Python (the command gateway client below)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("fetch_sim", lidar=True)                                 # the back-off needs the simulated Mid-360 (RTX lidar profiles + synchronous rendering)

# --- the scratch scene. Sizes: the vocabulary cup / pick_skill_sim's mug_table case (r 0.04, h 0.10, 0.35 kg); the table of pick_skill_sim (0.60 x 0.60,
# top 0.76 m = the offline reach sweep's height for SONIC's 0.788 m pelvis; other controllers get the table lowered by the pelvis height difference).
MUG_R, MUG_H, MUG_MASS = 0.040, 0.10, 0.35
TABLE_W, TABLE_TOP_SONIC = 0.60, 0.76
EDGE_M = 0.11                      # red mug centre to the table's near edge (pick_skill_sim --edge default)
SIDE_M = 0.25                      # blue mug 0.25 m to the side of the red one (the task)
RED, BLUE = (0.85, 0.08, 0.08), (0.08, 0.12, 0.85)
PARK = (50.0, 50.0)                # where table and mugs wait until the robot stands (the same table-with-mugs layout, so the mugs rest on it)
BEARINGS_DEG = (120.0, 150.0, 180.0, -120.0, -150.0)
DISTS_M = (1.6, 1.8, 2.0, 2.2)
# Fetch stages the lift counts in: the mug is in (or being lifted by) the hand
HELD_STAGES = ("picking", "returning", "handing over")


def main() -> dict:
    import dataclasses

    import numpy as np

    from humanoid_arc_bme.isaac import scene as SC
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.onboard.command.vocabulary import load_vocabulary
    from humanoid_arc_bme.onboard.skills.pick_object import STANCE_M, warm_pockets
    from humanoid_arc_bme.onboard.task.executor import grasp_spec

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sonic = args.controller == "sonic"
    rep = REPORT                                                        # module level: the exception handler below still writes what was gathered
    rep.update({"args": vars(args), "controller": args.controller, "status": "starting", "success": False})

    def save() -> None:
        out.write_text(json.dumps(rep, indent=1, default=str))

    # --- the robot solves its grasp pockets at start-up, never inside a control tick: do it before the deploy boots (the solve stalled a real-time loop
    # for seconds). The executor's own start-up warm-up then only finds the answers in the cache.
    t_w = time.perf_counter()
    voc = load_vocabulary()
    warm_pockets([grasp_spec(k, (0.0, 0.0, 0.0)) for k in (("cup",) if args.warm_cup_only else tuple(voc.objects))]).join()
    rep["pocket_warm_s"] = round(time.perf_counter() - t_w, 1)
    print("WARM pockets", rep["pocket_warm_s"], "s", flush=True)

    side = 1.0 if args.distractor_side == "left" else -1.0               # + = the left of the table's facing

    def layout(mug_xy, f, l_):
        """Red mug, blue mug and table centre from the red mug's xy, the unit vector f from P0 toward the table and its left l_. The table's near
        edge is EDGE_M from the red mug along f; its centre is shifted to the blue mug's side so that both mugs stand on it."""
        mug_xy, f, l_ = np.asarray(mug_xy, float), np.asarray(f, float), np.asarray(l_, float)
        table_xy = mug_xy + f * (TABLE_W / 2 - EDGE_M) + l_ * (side * SIDE_M / 2)
        return {"red": mug_xy, "blue": mug_xy + l_ * (side * SIDE_M), "table": table_xy}

    state: dict = {}                                                      # table height etc. known once the bench exists

    def label(body, text):
        """Semantic label as isaac/scene.load_scene authors it for the scene's objects (Isaac 5.0 labels by schema name; its helper fails here)."""
        from pxr import Sdf
        body.prim.AddAppliedSchema("SemanticsLabelsAPI:class")
        body.prim.CreateAttribute("semantics:labels:class", Sdf.ValueTypeNames.TokenArray).Set([text])

    def hook(b):
        from isaacsim.core.api.objects import DynamicCylinder

        from humanoid_arc_bme.isaac.bodies import TensorBody, kinematic_table
        top = TABLE_TOP_SONIC + (b.mounts.pelvis_height("sim") - 0.788)  # SONIC's 0.788 m pelvis -> 0.76 m; a lower-standing controller -> a lower table
        state["table_top"] = top
        lay = layout(np.array(PARK) - np.array([TABLE_W / 2 - EDGE_M, 0.0]), (1.0, 0.0), (0.0, 1.0))      # parked: facing +x
        state["table"] = kinematic_table("/World/FetchTable", (*lay["table"], top / 2), (TABLE_W, TABLE_W, top), (0.55, 0.4, 0.3))
        label(state["table"], "table#fetch_table")
        for key, col in (("red", RED), ("blue", BLUE)):
            state[key] = TensorBody(DynamicCylinder(f"/World/FetchMug{key.capitalize()}", position=np.array([*lay[key], top + MUG_H / 2 + 0.002]), radius=MUG_R, height=MUG_H,
                                                    mass=MUG_MASS, color=np.array(col)))
            label(state[key], f"cup#fetch_mug_{key}")

    # --- the bench: scene, G1, sensors (d435 + simulated Mid-360), the robot's stack. defer_boot: the deploy is started by the first reset() (which
    # always boots a fresh one), so nothing slow sits between a boot and the stepping.
    run_dir = out.with_suffix("").as_posix() + "_runlog"
    Path(run_dir + "_facing_state.json").unlink(missing_ok=True)         # a facing state left by an earlier run would be a heading frame of another deploy
    bench = Bench(args.scene, run_dir, seed=args.seed, controller=args.controller, deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld, realtime=sonic, defer_boot=sonic,
                  setup_hook=hook, cameras=tuple(args.cameras.split(",")) if args.cameras else None, sensor_hz=args.sensor_hz,
                  ctrl_extra=({"facing_state_path": run_dir + "_facing_state.json"} if sonic and not args.no_facing_state else None))
    ses, sim = bench.ses, bench.sim
    ex = ses.stack.executor
    rep["scene"] = bench.man["scene_id"]
    rep["executor_cfg"] = {k: getattr(ex.cfg, k) for k in ("pick_skill", "pick_grasp_style", "fetch_backoff_m", "fetch_backoff_mps", "fetch_backoff_timeout_s", "search_step_deg",
                                                             "search_total_deg", "search_dwell_s", "handover_standoff_m", "min_walk_mps")}
    # lidar: config/autonomy.yaml says lidar.enabled false, but isaac/session.py merges mounts.autonomy_overrides("sim_sonic"|"sim") over it, which sets
    # enabled true with the rig's Mid-360 mount; the session builds the lidar source from the rig whenever the rig has one. No config copy needed.
    rep["lidar"] = {"session_cfg_enabled": bool(ses.cfg["lidar"].get("enabled")), "rig_has_lidar": ses.rig.lidar is not None, "frame_rate_hz": bench.mounts.raw["lidar"]["rate_hz"],
                    "mount": None if ses.rig.lidar is None else ses.rig.lidar["mount"], "HAB_SIM_AUTONOMY_YAML": os.environ.get("HAB_SIM_AUTONOMY_YAML")}
    print("BENCH built: executor", rep["executor_cfg"], "lidar", rep["lidar"], flush=True)

    # --- stand up at P0 (the scene's spawn pose), arm, wait out the start transient
    r0 = bench.reset()
    rep["reset"] = r0
    if not r0["armed"] or r0["fallen"]:
        rep.update(status="reset_failed", reason=str(r0))
        return rep
    ses.run(2.0)
    tr = bench.truth()
    p0 = (float(tr["pos"][0]), float(tr["pos"][1]))
    yaw0 = float(tr["yaw"])
    rep["p0"] = {"xy": [round(v, 3) for v in p0], "yaw_deg": round(math.degrees(yaw0), 1), "start_transient_m": bench.last_start["transient_m"]}

    # --- the spot: free floor in the scene manifest, behind the robot's heading so that it has to turn
    top = state["table_top"]
    stance_ahead, stance_right = STANCE_M["top"]                         # the executor docks the object's centre this far ahead / to the right of the pelvis

    def spot(bearing_deg, dist):
        a = yaw0 + math.radians(bearing_deg)
        f, l_ = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        lay = layout(np.array(p0) + f * dist, f, l_)
        pelvis = lay["red"] - f * stance_ahead + l_ * stance_right      # where the docked pelvis stands (the mug is to its RIGHT)
        corners = [lay["table"] + f * sx * TABLE_W / 2 + l_ * sy * TABLE_W / 2 for sx in (-1, 1) for sy in (-1, 1)]
        d_corner = min(SC.clearance(bench.obstacles, *c) for c in corners)
        d_stance = SC.clearance(bench.obstacles, *pelvis)
        to_stance = float(np.linalg.norm(pelvis - np.array(p0)))
        yaw_s = math.atan2(*(pelvis - np.array(p0))[::-1])
        run_free = SC.free_run(bench.obstacles, p0[0], p0[1], yaw_s, 0.30, max_m=to_stance + 0.05)    # robot radius 0.30: the walk from P0 to the dock
        d_rear = min(SC.clearance(bench.obstacles, *(pelvis - f * s)) for s in np.arange(0.1, 1.41, 0.1))   # the back-off's rear corridor (1.4 m = fetch_backoff_m + 1.0)
        ok = d_corner >= 0.35 and d_stance >= 0.50 and run_free >= to_stance and d_rear >= 0.40
        return ok, {"bearing_deg": bearing_deg, "dist_m": dist, "table_corner_clearance_m": round(d_corner, 2), "dock_clearance_m": round(d_stance, 2),
                    "walk_free_m": round(run_free, 2), "walk_needed_m": round(to_stance, 2), "rear_corridor_clearance_m": round(d_rear, 2)}, (f, l_, lay, a)

    bearings = (args.bearing_deg,) if args.bearing_deg is not None else BEARINGS_DEG
    dists = tuple(dict.fromkeys((args.dist, *DISTS_M)))
    tried, chosen = [], None
    for bdeg in bearings:
        for d in dists:
            ok, info, geo = spot(bdeg, d)
            tried.append({**info, "free": bool(ok)})
            if ok:
                chosen = (info, geo)
                break
        if chosen:
            break
    if chosen is None:                                                     # no free spot in the manifest: a fixed one, said so in the report
        bdeg, d = bearings[0] if args.bearing_deg is not None else 150.0, dists[0]
        ok, info, geo = spot(bdeg, d)
        chosen = (info, geo)
        rep["spot_fallback"] = (f"no spot with free corners (>= 0.35 m), dock (>= 0.50 m), walk and rear corridor (>= 0.40 m) among bearings {bearings} x distances {dists}: "
                                f"the fixed bearing {bdeg} deg at {d} m is used as is, its clearances are in spot")
    info, (f, l_, lay, a_tab) = chosen
    rep["spot"] = {**info, "table_top_m": round(top, 3), "table_centre": lay["table"].round(3).tolist(), "red_mug_xy": lay["red"].round(3).tolist(), "blue_mug_xy": lay["blue"].round(3).tolist(),
                   "distractor_side": args.distractor_side, "tried": tried}

    # --- place table and mugs (table first, mugs 2 mm above it, then let them settle and check that they rest)
    q = np.array([math.cos(a_tab / 2), 0.0, 0.0, math.sin(a_tab / 2)])
    state["table"].set_world_pose(np.array([*lay["table"], top / 2]), q)
    for key in ("red", "blue"):
        state[key].set_world_pose(np.array([*lay[key], top + MUG_H / 2 + 0.002]), np.array([1.0, 0.0, 0.0, 0.0]))
        state[key].set_linear_velocity(np.zeros(3))
    ses.run(1.5)
    rest_z = top + MUG_H / 2
    for key in ("red", "blue"):
        z = float(state[key].get_world_pose()[0][2])
        if abs(z - rest_z) > 0.02:
            rep.update(status="placement_failed", reason=f"the {key} mug rests at z {z:.3f}, expected {rest_z:.3f}: it did not land on the table")
            return rep
    mug0 = {k: np.asarray(state[k].get_world_pose()[0], float) for k in ("red", "blue")}
    table_c = np.array([*lay["table"], top / 2])
    save()

    # --- preflight: the back-off needs a lidar costmap (see skill_exemption.py); find out now, not 5 minutes into the run
    ses.run(1.5)
    runner = ses.stack.runner
    lf = ses.rig.lidar_frame()
    pre = {"lidar_frame": lf is not None, "lidar_points": None if lf is None else int(len(getattr(lf, "points", ()))), "costmap_healthy": bool(runner.costmap.healthy(sim.t)),
           "runner_lidar_result": getattr(runner, "_lidar_res", None) is not None, "armed": bool(ses.rt.sup.armed), "fallen": bench.truth()["fallen"]}
    rep["preflight"] = pre
    print("PREFLIGHT", pre, flush=True)
    if pre["fallen"] or not pre["armed"]:
        rep.update(status="preflight_failed", reason=f"robot not standing armed before the command: {pre}")
        return rep
    if not (pre["lidar_frame"] and pre["costmap_healthy"]) and not args.allow_no_lidar:
        rep.update(status="preflight_failed", reason=f"no lidar costmap (the back-off would fail closed): {pre}; --allow-no-lidar starts anyway")
        return rep

    # --- the command: through the gateway like the UI (the Confirm carries the relaxations text and accept_relaxations); direct only if fastapi is missing
    tr = bench.truth()
    p0_cmd = (float(tr["pos"][0]), float(tr["pos"][1]), float(tr["yaw"]))
    rep["p0"]["at_command"] = [round(v, 3) for v in p0_cmd]
    t_cmd = sim.t
    cmd_rec: dict = {"sentence": args.sentence}
    try:
        from fastapi.testclient import TestClient

        from humanoid_arc_bme.onboard.runtime.command_gateway import StackCommandService, create_app
        client, hdr = TestClient(create_app(StackCommandService(ses.stack, lambda: ses.loop.latest, ses.loop.lock), "sim-token", clock=lambda: sim.t)), {"Authorization": "Bearer sim-token"}
    except Exception as exc:  # noqa: BLE001 - the gateway client is a convenience; the permit itself is the same dataclass field
        client, hdr = None, None
        cmd_rec["gateway"] = f"unavailable ({type(exc).__name__}: {exc}): Fetch(relax=True) submitted directly through stack.command"
    if client is not None:
        j = client.post("/api/command", json={"text": args.sentence}, headers=hdr).json()
        cmd_rec.update({"accepted": j.get("accepted"), "needs_confirm": j.get("needs_confirm"), "command": j.get("command"), "relaxations": j.get("relaxations"), "reason": j.get("reason")})
        if not j.get("accepted") or not j.get("needs_confirm"):
            rep.update(status="command_refused", command=cmd_rec, reason=f"the sentence was not accepted for confirmation: {j}")
            return rep
        c = client.post("/api/confirm", json={"id": j["id"], "accept_relaxations": True}, headers=hdr).json()
        cmd_rec["confirm"] = c.get("status")
        st0 = c.get("status") or {}
    else:
        from humanoid_arc_bme.onboard.command.types import Fetch
        with ses.loop.lock:
            cmd = ses.stack.parse(args.sentence)
            if not isinstance(cmd, Fetch):
                rep.update(status="command_refused", command=cmd_rec, reason=f"'{args.sentence}' parsed to {cmd!r}, not a Fetch")
                return rep
            f0 = ses.loop.hub.frame(ses.loop.clock(), ses.loop.rt.state)
            st_ = ses.stack.command(dataclasses.replace(cmd, relax=True), f0)
        st0 = {"state": st_.state, "phase": st_.phase, "message": st_.message}
        cmd_rec.update({"accepted": True, "command": repr(cmd), "confirm": st0, "relaxations": ["(direct submit: no gateway text)"]})
    rep["command"] = cmd_rec
    print("COMMAND", cmd_rec, flush=True)
    if st0.get("state") != "running":
        rep.update(status="not_started", reason=f"the executor did not start the Fetch: {st0}")
        return rep

    # --- the run: one callback per stack tick (20 Hz) records the stages, the mug and the robot, and says "release" at the hand-over
    stages, internal = [], []
    seq: collections.deque = collections.deque(maxlen=20)             # last 20 executor status changes (state, stage, internal phase, message, runner reasons)
    reasons_n: collections.Counter = collections.Counter()
    reasons_last: collections.deque = collections.deque(maxlen=20)
    mug_path, backoff_diag = [], []
    lift_by_stage: dict = collections.defaultdict(float)
    track = {"tilt_max": 0.0, "fell": False, "last_stage": None, "last_int": None, "last_msg": None, "t_handover": None, "release": None, "t_mug": -9.0, "t_bo": -9.0,
             "z_at_release": None, "lift_ever_m": 0.0, "last_reasons": None, "t_save": sim.t}

    still_trace: list = []                                          # base_still inputs at 2 Hz: why a dwell / settle does (not) start

    def tick(s) -> bool:
        t, st = sim.t, ex.status
        if int(round(t * 20)) % 10 == 0 and len(still_trace) < 400:
            hub_speed = getattr(ses.loop.hub, "_speed", None)
            still_trace.append({"t": round(t - t_cmd, 2), "hub_speed": None if hub_speed is None else round(hub_speed, 4),
                                "quiet_since": getattr(ex, "_quiet_since", None), "base_still": bool(ex.base_still), "phase": getattr(ex, "_phase", None)})
            rep["still_trace"] = still_trace
        tr_ = bench.truth()
        track["tilt_max"] = max(track["tilt_max"], tr_["tilt_deg"])
        track["fell"] = track["fell"] or tr_["fallen"]
        iph = getattr(ex, "_phase", None)
        xy = [round(tr_["pos"][0], 3), round(tr_["pos"][1], 3)]
        if st.phase != track["last_stage"]:
            stages.append({"t": round(t - t_cmd, 2), "stage": st.phase, "internal": iph, "message": st.message, "xy": xy, "yaw_deg": round(math.degrees(tr_["yaw"]), 1)})
            print("FETCH_STAGE t=%.1f stage=%s internal=%s xy=%s: %s" % (t - t_cmd, st.phase, iph, xy, st.message), flush=True)
            track["last_stage"] = st.phase
        if iph != track["last_int"]:
            internal.append({"t": round(t - t_cmd, 2), "phase": iph, "xy": xy})
            track["last_int"] = iph
        rs = tuple(s.stack.reasons)
        for r_ in rs:
            reasons_n[r_] += 1
        if rs != track["last_reasons"]:
            reasons_last.append({"t": round(t - t_cmd, 2), "stage": st.phase, "internal": iph, "safety": s.stack.safety, "reasons": list(rs)})
            track["last_reasons"] = rs
        key = (st.state, st.phase, iph, st.message)
        if key != track["last_msg"]:
            seq.append({"t": round(t - t_cmd, 2), "state": st.state, "stage": st.phase, "internal": iph, "message": st.message, "safety": s.stack.safety, "reasons": list(rs),
                        "xy": xy, "fail_code": ex.fail_code})
            track["last_msg"] = key
        pr = np.asarray(state["red"].get_world_pose()[0], float)
        lift = float(pr[2] - mug0["red"][2])
        track["lift_ever_m"] = max(track["lift_ever_m"], lift)
        if st.phase in HELD_STAGES:
            lift_by_stage[st.phase] = max(lift_by_stage[st.phase], lift)
        if t - track["t_mug"] >= 0.5:                                  # the mug's truth trajectory, every 0.5 s
            mug_path.append([round(t - t_cmd, 1), *pr.round(3).tolist(), st.phase])
            track["t_mug"] = t
        if iph == "backoff" and t - track["t_bo"] >= 0.25:             # why the step back works or does not: the runner's rear gate
            rn = ses.stack.runner
            backoff_diag.append({"t": round(t - t_cmd, 2), "why": getattr(ex, "why", None), "xy": xy, "safety": s.stack.safety, "reasons": list(rs),
                                 "rear_ok": getattr(rn, "_rear_ok", None), "rear_d": None if getattr(rn, "_rear_d", None) is None or math.isinf(rn._rear_d) else round(float(rn._rear_d), 3),
                                 "costmap_healthy": bool(rn.costmap.healthy(t)), "cmd": [round(float(v), 3) for v in s.rt.last_cmd]})
            track["t_bo"] = t
        # the operator takes the object a moment after the robot holds it out
        if iph == "handover" and track["release"] is None:
            track["t_handover"] = t if track["t_handover"] is None else track["t_handover"]
            if t - track["t_handover"] >= args.release_delay:
                rst = s.say("release")
                if rst is None:                                        # no fresh sensor frame this tick: say it again next tick
                    return False
                track["release"] = {"t": round(t - t_cmd, 2), "state": rst.state, "message": rst.message,
                                    "robot_to_p0_m": round(math.dist(tr_["pos"][:2], p0_cmd[:2]), 3)}
                track["z_at_release"] = float(pr[2] - mug0["red"][2])
                print("RELEASE sent", track["release"], flush=True)
        if t - track["t_save"] >= 20.0:                                # checkpoint: a killed run keeps its stages and the last messages
            track["t_save"] = t
            rep.update(status="running", stages=stages, last_status_messages=list(seq), last_runner_reasons=list(reasons_last), progress_sim_s=round(t - t_cmd, 1))
            save()
        return st.state in ("succeeded", "failed") or track["fell"]

    ses.run(args.seconds, until=tick)
    timed_out = ex.status.state == "running" and not track["fell"]
    if timed_out:
        ses.stack.stop("fetch_sim: time limit")
    fin = ex.status
    ses.run(3.0)                                                          # the released mug comes to rest
    tr = bench.truth()
    track["fell"] = track["fell"] or tr["fallen"]
    pr_end = np.asarray(state["red"].get_world_pose()[0], float)
    pb_end = np.asarray(state["blue"].get_world_pose()[0], float)
    held_lift = max((lift_by_stage.get(k, 0.0) for k in HELD_STAGES), default=0.0)
    d_p0 = float(math.dist(pr_end[:2], p0_cmd[:2]))
    d_table = float(math.dist(pr_end[:2], table_c[:2]))
    internal_seen = [i["phase"] for i in internal]
    released = track["release"] is not None and "release" in internal_seen
    checks = {"executor_succeeded": fin.state == "succeeded", "reached_handover": "handover" in internal_seen, "released": bool(released),
              "lifted_5cm": bool(held_lift >= 0.05), "near_operator": bool(d_p0 <= args.near_m), "off_table": bool(d_table > TABLE_W), "no_fall": not track["fell"]}
    rep.update({
        "status": "timeout" if timed_out else ("fell" if track["fell"] else fin.state), "success": bool(all(checks.values())), "checks": checks,
        "duration_s": round(sim.t - t_cmd, 1), "stages": stages, "internal_phases": internal,
        "final": {"state": fin.state, "phase": fin.phase, "message": fin.message, "command": fin.command, "fail_code": ex.fail_code},
        "release": track["release"], "relaxations_text": cmd_rec.get("relaxations"),
        "mug": {"start": mug0["red"].round(3).tolist(), "end": pr_end.round(3).tolist(), "max_lift_m": round(track["lift_ever_m"], 3), "lift_held_stages_m": round(held_lift, 3),
                "lift_by_stage_m": {k: round(v, 3) for k, v in lift_by_stage.items()}, "lift_at_release_m": None if track["z_at_release"] is None else round(track["z_at_release"], 3),
                "end_to_p0_m": round(d_p0, 3), "end_to_table_centre_m": round(d_table, 3), "end_z_above_start_m": round(float(pr_end[2] - mug0["red"][2]), 3),
                "trajectory_t_xyz_stage": mug_path},
        "distractor": {"start": mug0["blue"].round(3).tolist(), "end": pb_end.round(3).tolist(), "moved_m": round(float(np.linalg.norm(pb_end - mug0["blue"])), 3)},
        "robot": {"fell": track["fell"], "max_tilt_deg": round(track["tilt_max"], 1), "end_xy": [round(tr["pos"][0], 3), round(tr["pos"][1], 3)],
                  "end_to_p0_m": round(math.dist(tr["pos"][:2], p0_cmd[:2]), 3)},
        "memory_end": [{"label": e.label, "color": e.color, "xyz": [round(v, 2) for v in e.xyz], "hits": e.hits, "window": sum(e.window)} for e in list(ex.memory.entries)[:10]],
        "backoff_diag": backoff_diag[:60], "runner_reasons_count": dict(reasons_n),
        "autonomy_error": ses.loop.last_error, "executor_error": getattr(ex, "last_error", None), "runtime_fault": ses.rt.fault})
    if not rep["success"]:                                                # on failure: what the executor said last and what the runner stopped for
        rep["last_status_messages"], rep["last_runner_reasons"] = list(seq), list(reasons_last)
    rep["sim_s"], rep["wall_s"] = round(sim.t, 1), round(time.perf_counter() - T_WALL0, 1)
    try:
        bench.deploy.close()                                              # the SONIC child this script started (a no-op for the stand-in)
    except Exception:  # noqa: BLE001
        pass
    return rep


T_WALL0 = time.perf_counter()
REPORT: dict = {}
FAILED = False
try:
    REP = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(REP, indent=1, default=str))
    brief = {k: REP.get(k) for k in ("status", "success", "checks", "final", "duration_s", "reason")}
    brief.update({"mug": {k: v for k, v in (REP.get("mug") or {}).items() if k != "trajectory_t_xyz_stage"}, "robot": REP.get("robot"),
                  "stages": [(s["t"], s["stage"]) for s in REP.get("stages", [])], "relaxations": REP.get("relaxations_text"), "spot": {k: v for k, v in (REP.get("spot") or {}).items() if k != "tried"}})
    print("FETCH_DONE", json.dumps(brief, default=str), flush=True)
except Exception:
    print("FETCH_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
    try:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        REPORT.update({"status": "exception", "success": False, "trace": traceback.format_exc()})
        Path(args.out).write_text(json.dumps(REPORT, indent=1, default=str))
    except Exception:  # noqa: BLE001
        pass
finally:
    app.close()
if FAILED:
    sys.exit(1)
