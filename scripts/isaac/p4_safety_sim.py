"""P4 safety checks of the robot package under the REAL SONIC deploy in Isaac (single process, Bench full, controller sonic).

The sim's own runtime (isaac/session.py) uses RuntimeConfig() defaults (deadman_action 'disarm', no facing state file, S1 limits vx 0.2), so this
script builds the runtime of the robot package the way onboard/runtime/cli.py does (config/robot_runtime.yaml + config/g1_limits_day1.yaml,
GrootPlannerController with facing_state_path, stand_on_disarm stream, deadman_action inhibit) and swaps it into the session ("serve restart").
Obstacle distance source = the pipeline runner's clearance_ahead (camera + lidar + runner memory) - NOT the robot's lidar_distance / guard path.

    python.sh scripts/isaac/p4_safety_sim.py --scene <dir> --deploy-dir <d> --deploy-ld <ld> --only a,b,c,d --out x.json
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

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--deploy-dir", required=True)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--only", default="a,b,c,d")
ap.add_argument("--skip-d123", action="store_true")
ap.add_argument("--cameras", default="d435")
ap.add_argument("--start", default="5.0,0.7,1.5708", help="start pose x,y,yaw for every test (kitchen, ~5 m free ahead)")
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("p4_safety_sim", lidar=True)
D2R = math.pi / 180.0


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def main() -> dict:
    global bench
    import numpy as np
    import yaml
    from humanoid_arc_bme.isaac import scenarios as SCN
    from humanoid_arc_bme.isaac.scenarios import BOUNDS, Bench
    from humanoid_arc_bme.isaac.sonic import sonic_planner_controller_class
    from humanoid_arc_bme.onboard.api.safety import SafetyLayer, Watchdog, load_limits
    from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage
    from humanoid_arc_bme.onboard.paths import CONFIG_DIR
    from humanoid_arc_bme.onboard.runtime.groot_controller import decode_message
    from humanoid_arc_bme.onboard.runtime.operator import load_operator_limits
    from humanoid_arc_bme.onboard.runtime.operator_runtime import OperatorRuntime, RuntimeConfig
    from humanoid_arc_bme.onboard.runtime.runlog import RunLog

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res: dict = {"args": vars(args), "wall_start": time.time(), "checks": {}, "notes": []}
    LIM = CONFIG_DIR / "g1_limits_day1.yaml"
    rcfg = yaml.safe_load((CONFIG_DIR / "robot_runtime.yaml").read_text())
    gc = rcfg["groot"]
    FACING = Path(str(out.with_suffix("")) + "_facing_state.json")
    res["config"] = {"limits": str(LIM), "runtime": str(CONFIG_DIR / "robot_runtime.yaml"), "deadman_action": rcfg.get("deadman_action"),
                     "walk_mode": gc.get("walk_mode"), "min_walk_speed": gc.get("min_walk_speed"), "stand_on_disarm": gc.get("stand_on_disarm"),
                     "facing_state_path": str(FACING)}

    def hook(b):                                                            # a LOW box (0.4 m), movable, parked away: the lidar blind-zone case (HIGH-2)
        from isaacsim.core.api.objects import DynamicCuboid
        from humanoid_arc_bme.isaac.bodies import TensorBody
        b.lowbox = TensorBody(DynamicCuboid("/World/LowBox", position=np.array([100.0, 102.0, 0.2]), scale=np.array([0.4, 0.4, 0.4]), mass=5.0,
                                            color=np.array([0.2, 0.6, 0.9])))

    bench = Bench(args.scene, out.with_suffix("").as_posix() + "_runlog", controller="sonic", deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld,
                  realtime=True, defer_boot=True, cameras=tuple(args.cameras.split(",")), setup_hook=hook, nav_permit=False)
    ses, sim = bench.ses, bench.sim
    flush = lambda: out.write_text(json.dumps(res, indent=1, default=str))        # noqa: E731

    # ---- tap on the planner messages (what the deploy is sent)
    tap: list = []
    orig_send = ses.transport.send

    def send(msg):
        try:
            topic, d = decode_message(msg)
            tap.append((sim.t, topic, d))
        except Exception:  # noqa: BLE001
            tap.append((sim.t, "?", {}))
        orig_send(msg)
    ses.transport.send = send

    nserve = [0]
    MODEL = [False]      # True: the stage reads a MODELLED head-lidar distance from the true box poses (blind zone of the inverted Mid-360: a box of height h is seen only at d >= (1.24-h)/tan 54 deg)
    BOXES: list = []     # (box body, half width m, height m) currently placed
    LIDAR_H, LIDAR_DOWN = 1.24, math.radians(54.0)

    def model_dist(direction):
        if direction <= 0:
            return None
        p, yaw, _, _ = pose()
        ux, uy = math.cos(yaw), math.sin(yaw)
        best = math.inf
        for body, half, h in BOXES:
            c = np.asarray(body.get_world_pose()[0], float)
            fx, fy = c[0] - p[0], c[1] - p[1]
            fwd, lat = fx * ux + fy * uy - half, abs(-fx * uy + fy * ux)
            if fwd > 0.0 and lat <= half + 0.35 and fwd >= (LIDAR_H - h) / math.tan(LIDAR_DOWN):
                best = min(best, fwd)
        return best
    CLEAR = [False]      # True: the stage's distance source reports 'nothing ahead' (checks a-c are not about obstacles; the sim's runner has a self-view phantom, see notes)
    ALL: list = []
    hist_all: list = []

    def make_serve(fresh_deploy: bool, label: str):
        """A restart of the serve/runtime process: new controller (reads the facing state file), new OperatorRuntime, new obstacle stage.
        fresh_deploy: the operator restarted the SONIC deploy too (file removed, serve --deploy-restarted)."""
        nserve[0] += 1
        if fresh_deploy and FACING.exists():
            FACING.unlink()
        limits = load_limits(LIM)
        ctl = sonic_planner_controller_class()(ses.transport, enabled=True, threaded=False, clock=lambda: sim.t, limits=limits, start_control=True,
                                               walk_mode=int(gc.get("walk_mode", 1)), min_walk_speed=float(gc.get("min_walk_speed", 0.0)),
                                               stand_on_disarm=str(gc.get("stand_on_disarm", "stream")), walk_hysteresis=gc.get("walk_hysteresis"),
                                               facing_state_path=str(FACING))
        if fresh_deploy:
            ctl.confirm_deploy_restarted()
        stage = ObstacleStage(distance=lambda d: (math.inf if CLEAR[0] else model_dist(d) if MODEL[0] else ses.stack.runner.clearance_ahead(sim.t)) if d > 0 else None,
                              no_sensor_speed=float(limits.base_vel_max[0]), clock=lambda: sim.t)
        wall0 = time.time()
        rt = OperatorRuntime(ses.io, {"groot": ctl}, load_operator_limits(LIM, limits.base_vel_max), SafetyLayer(limits, Watchdog(0.1)),
                             RunLog(f"{bench_run}_serve{nserve[0]}", wall=lambda: wall0 + sim.t), cfg=RuntimeConfig.from_dict(rcfg), nav=None,
                             default_controller="groot", clock=lambda: sim.t, wall=lambda: wall0 + sim.t, sleep=lambda s: None, disk_free=lambda p: 1e12,
                             obstacle=stage)
        ses.ctrl, ses.rt, ses.obstacle, ses.loop.rt = ctl, rt, stage, rt
        ses.mode, ses.teleop, ses.held, ses.external_heartbeat = "teleop", (0.0, 0.0, 0.0), True, False
        res["notes"].append(f"serve #{nserve[0]} ({label}): fresh_deploy={fresh_deploy} ref_unknown={ctl._ref_unknown} yaw0={ctl._yaw0} "
                            f"deadman_action={rt.sup.deadman_action}")
        return ctl, rt

    bench_run = out.with_suffix("").as_posix() + "_runlog_p4"

    # ---- measurement helpers
    def pose():
        t = bench.truth()
        return t["pos"], t["yaw"], t["tilt_deg"], t["fallen"]

    def msgs_since(t0, mode=None):
        return [(t, d) for (t, tp, d) in tap if t >= t0 and tp == "planner" and (mode is None or d.get("mode") == mode)]

    def observe(seconds, step=0.05, extra=None):
        rows, t_end = [], sim.t + seconds
        while sim.t < t_end - 1e-9:
            ses.run(step)
            p, yaw, tilt, fallen = pose()
            r = {"t": round(sim.t, 3), "x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "yaw": yaw, "tilt": tilt, "fallen": bool(fallen),
                 "cmd": [round(float(v), 3) for v in ses.rt.last_cmd], "armed": bool(ses.rt.sup.armed), "inhibited": bool(ses.rt.sup.inhibited),
                 "ctl_yaw": ses.ctrl.yaw, "hold": bool(ses.ctrl._stand_hold)}
            if extra:
                r.update(extra())
            rows.append(r)
            lm = next((d for (t_, tp, d) in reversed(tap[-6:]) if tp == "planner"), None)
            ALL.append([round(r["t"], 2), round(math.degrees(r["yaw"]), 1), None if lm is None else lm["mode"],
                        None if lm is None else round(math.degrees(math.atan2(lm["facing"][1], lm["facing"][0])), 1), int(r["armed"]), int(r["hold"]),
                        round(r["ctl_yaw"] * 57.2958, 1), r["cmd"][2]])
            hist = hist_all                                              # one stack step = 0.5 s of sim time here (2 Hz sensors): speed over a >= 1 s window
            hist.append((r["t"], r["x"], r["y"]))
            a = next((h for h in reversed(hist[:-1]) if h[0] <= r["t"] - 0.95), None)
            r["speed"] = None if a is None else math.hypot(r["x"] - a[1], r["y"] - a[2]) / (r["t"] - a[0])
            if fallen:
                break
        return rows

    START = tuple(float(v) for v in args.start.split(","))

    def calm(max_s: float = 14.0):
        """After a reset: wait for the start transient to end (tilt < 5 deg, still for 1 s); re-arm when the runtime tripped on tilt meanwhile."""
        ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
        t0, still0, rearmed, hist = sim.t, None, 0, []
        while sim.t - t0 < max_s:
            r = observe(0.1)[-1]
            hist.append((r["t"], r["x"], r["y"]))
            if r["fallen"]:
                return {"calm": False, "fell": True}
            if not r["armed"]:
                ses.rt.reset_stop()
                ok, why = ses.arm()
                rearmed += 1
                ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
                still0 = None
                continue
            old = next((h for h in hist if h[0] >= r["t"] - 0.5), None)
            sp = math.hypot(r["x"] - old[1], r["y"] - old[2]) / max(0.1, r["t"] - old[0]) if old else 9.0
            if r["tilt"] < 5.0 and sp < 0.05:
                still0 = still0 or sim.t
                if sim.t - still0 >= 1.0:
                    return {"calm": True, "settle_s": round(sim.t - t0, 1), "rearmed_after_tilt_trip": rearmed, "tilt": round(r["tilt"], 1)}
            else:
                still0 = None
        return {"calm": False, "rearmed_after_tilt_trip": rearmed, "tilt": round(r["tilt"], 1), "armed": r["armed"]}

    def go_armed(label: str, tries: int = 3):
        """reset (fresh deploy) at START + ARM through the current runtime; retried when the start transient falls / never calms."""
        for k in range(tries):
            make_serve(True, f"{label} try {k}")
            r = bench.reset(START)
            c = calm() if r.get("armed") and not r["fallen"] else {"calm": False}
            r["calm"] = c
            if r.get("armed") and not r["fallen"] and c.get("calm") and ses.rt.sup.armed:
                return r
            res["notes"].append(f"{label}: start try {k}: {r}")
        return r

    def timeline(rows, keys):
        return [[r[k] if not isinstance(r[k], float) else round(r[k], 3) for k in keys] for r in rows]

    # ======================================================================== boot
    bench.start_controller()
    bench.ses.run(2.0)
    res["boot"] = str(bench.boot_info)
    flush()
    only = args.only.split(",")
    import hashlib
    res["tree"] = {p: [hashlib.sha256(Path(ROOT / p).read_bytes()).hexdigest()[:12], time.ctime(Path(ROOT / p).stat().st_mtime)] for p in
                   ("humanoid_arc_bme/onboard/runtime/groot_controller.py", "humanoid_arc_bme/onboard/nav/obstacle_stage.py", "humanoid_arc_bme/onboard/runtime/operator_runtime.py",
                    "humanoid_arc_bme/onboard/runtime/operator.py", "humanoid_arc_bme/onboard/pipeline/runner_config.py", "humanoid_arc_bme/onboard/pipeline/runner.py", "config/autonomy.yaml", "config/robot_runtime.yaml", "config/g1_limits_day1.yaml")}

    # ======================================================================== (a) BLOCKER-1
    CLEAR[0] = True
    if "a" in only:
        A: dict = {}
        res["checks"]["a"] = A
        r0 = go_armed("a")
        A["start"] = r0
        ctl, rt = ses.ctrl, ses.rt
        try:
            ses.run(2.0)
            p, yaw_s, _, _ = pose()
            # turn ~1 rad (facing command, wz 0.5 rad/s from the operator's teleop heartbeat)
            ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.5), True
            tt0 = sim.t
            rows = []
            while sim.t - tt0 < 12.0:
                rows += observe(0.25)
                if abs(wrap(rows[-1]["yaw"] - yaw_s)) >= 1.0 or rows[-1]["fallen"] or not rows[-1]["armed"]:
                    break
            ses.teleop = (0.0, 0.0, 0.0)
            rows += observe(3.0)
            _, yaw_b, _, fb = pose()
            A["turn_timeline_t_yawrel_deg_cmdwz_armed_stage"] = [[round(r["t"] - tt0, 1), round(math.degrees(wrap(r["yaw"] - yaw_s)), 1), r["cmd"][2], r["armed"],
                                                                  (ses.rt.obstacle_info or {}).get("reason") if i == len(rows) - 1 else None] for i, r in enumerate(rows[::5])]
            A["turn"] = {"armed_after_turn": bool(ses.rt.sup.armed), "yaw_start": yaw_s, "yaw_after_turn_rad": wrap(yaw_b - yaw_s), "ctl_facing_before_stop": ctl.yaw, "fallen": fb,
                         "turn_time_s": round(sim.t - tt0, 2)}
            res["notes"].append(f"a1 turned {wrap(yaw_b - yaw_s):.2f} rad, ctl facing {ctl.yaw:.2f}")

            def rearm_test(tag, ctl, rt):
                t_stop = sim.t
                rt.stop("p4 a")
                pre = observe(1.5)                                       # stand hold (IDLE streamed)
                n_before = len(tap)
                rt.reset_stop()
                ok, why = ses.arm()
                t_arm = sim.t
                p_, yaw_arm, _, _ = pose()
                first = [d for (t, tp, d) in tap[n_before:] if tp == "planner"][:3]
                ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), False
                post = observe(3.0)
                dev = [math.degrees(wrap(r["yaw"] - yaw_arm)) for r in post]
                mx = max(abs(v) for v in dev) if dev else None
                face0 = None
                if first:
                    f = first[0].get("facing")
                    face0 = math.atan2(f[1], f[0]) if f else None
                A[tag] = {"armed": bool(ok), "arm_why": why, "pelvis_yaw_at_rearm": yaw_arm, "ctl_yaw_after_rearm": ctl.yaw,
                          "first_msgs_after_rearm": [{"mode": d.get("mode"), "speed": d.get("speed"), "facing_deg": round(math.degrees(math.atan2(d["facing"][1], d["facing"][0])), 2)} for d in first],
                          "max_yaw_change_3s_deg": None if mx is None else round(mx, 2), "final_yaw_change_deg": None if not dev else round(dev[-1], 2),
                          "fell": any(r["fallen"] for r in post), "pass": bool(ok and mx is not None and mx <= 5.0 and not any(r["fallen"] for r in post)),
                          "yaw_timeline_deg_each_0.5s": [round(v, 2) for v in dev[::10]], "stand_hold_during_stop": all(r["hold"] for r in pre[2:]),
                          "pre_stop_pelvis_yaw_rel_deg": round(math.degrees(wrap(pre[0]["yaw"] - yaw_s)), 1)}
                flush()

            rearm_test("a1_rearm_same_process", ctl, rt)
            # a2: restart only serve (deploy keeps running; facing state file used)
            rt.stop("p4 a2")
            gap = observe(1.0)
            yaw_before_restart = pose()[1]
            ctl2, rt2 = make_serve(False, "a2 restart serve, file kept")
            ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
            n_gap = len(tap)
            gap += observe(5.0)                                      # the new serve process is up but nobody has armed yet: nothing is sent
            A["a2_gap_yaw_rel_deg_each_0.5s"] = [round(math.degrees(wrap(r["yaw"] - yaw_before_restart)), 1) for r in gap[::10]]
            A["a2_gap_msgs_sent"] = len([1 for (t, tp, d) in tap[n_gap:]])
            A["a2_gap_max_yaw_change_deg"] = round(max(abs(math.degrees(wrap(r["yaw"] - yaw_before_restart))) for r in gap), 1)
            A["a2_file_before"] = FACING.read_text()
            ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
            observe(1.0)
            A["a2_ref_known"] = not ctl2._ref_unknown
            rearm_test("a2_rearm_after_serve_restart", ctl2, rt2)
            # a3: facing file removed -> ARM refused
            rt2.stop("p4 a3")
            observe(1.0)
            saved = FACING.read_text()
            FACING.unlink()
            ctl3, rt3 = make_serve(False, "a3 file removed")
            ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
            observe(1.0)
            rt3.reset_stop()
            try:
                ok, why = ses.arm()
            except Exception as e:  # noqa: BLE001
                ok, why = False, f"{type(e).__name__}: {e}"
            observe(1.0)
            pf = [c for c in rt3.status().get("preflight", []) if c.get("status") != "ok"]
            res["timeline_a_t_yawdeg_mode_facingdeg_armed_hold_ctlyawdeg_cmdwz"] = ALL[::10]
            A["a3_file_removed"] = {"armed": bool(ok), "arm_why": why, "armed_state": bool(rt3.sup.armed), "ref_unknown": ctl3._ref_unknown,
                                    "failing_preflight": pf, "pass": bool((not ok) and (not rt3.sup.armed) and "restart the SONIC deploy, then ARM" in (why or "") + json.dumps(pf))}
            FACING.write_text(saved)
            flush()
        except Exception:
            A["error"] = traceback.format_exc()
        flush()

    # ======================================================================== (b) STAND HOLD
    if "b" in only:
        B: dict = {}
        res["checks"]["b"] = B
        try:
            r0 = go_armed("b")
            B["start"] = r0
            ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
            ses.run(2.0)
            for tag, vx, walk_s in (("b1_stop_while_walking_0.4", 0.4, 6.0), ("b2_stop_while_standing", 0.0, 3.0)):
                if not ses.rt.sup.armed:
                    ses.rt.reset_stop()
                    ses.arm()
                    ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
                    ses.run(1.0)
                ses.teleop = (vx, 0.0, 0.0)
                w = observe(walk_s)
                v_before = max((r["speed"] or 0.0) for r in w[-20:])
                p0 = pose()[0]
                n0 = len(tap)
                t_stop = sim.t
                ses.rt.stop("p4 b")
                ses.teleop = (0.0, 0.0, 0.0)
                post = observe(7.0)
                d_stop = math.dist(pose()[0][:2], p0[:2])
                ms = msgs_since(t_stop + 1.0)
                modes = {d["mode"] for t, d in ms}
                rate = len(ms) / max(1e-6, (ms[-1][0] - ms[0][0])) if len(ms) > 1 else 0.0
                still_t = next((r["t"] - t_stop for r in post if r["speed"] is not None and r["speed"] < 0.05), None)
                B[tag] = {"cmd_vx": vx, "speed_before_mps": round(v_before, 3), "stop_distance_m": round(d_stop, 3), "time_to_still_s": None if still_t is None else round(still_t, 2),
                          "min_z": round(min(r["z"] for r in post), 3), "max_tilt_deg": round(max(r["tilt"] for r in post), 1), "fell": any(r["fallen"] for r in post),
                          "idle_msgs_t+1..t+7": len(ms), "idle_rate_hz": round(rate, 1), "modes_seen": sorted(modes), "stand_hold_flag": all(r["hold"] for r in post[3:]),
                          "armed_after_stop": bool(ses.rt.sup.armed), "yaw_change_deg": round(math.degrees(wrap(post[-1]["yaw"] - post[0]["yaw"])), 1),
                          "speed_after_5s": post[-1]["speed"], "pass": bool((not any(r["fallen"] for r in post)) and post[-1]["z"] > 0.7 and modes == {0} and rate >= 15.0
                                                                     and (vx == 0.0 or v_before > 0.2))}
                flush()
            ses.rt.reset_stop()
            ok, why = ses.arm()
            ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
            observe(2.0)
            B["rearm_after_stop_ok"] = bool(ok and ses.rt.sup.armed)
        except Exception:
            B["error"] = traceback.format_exc()
        flush()

    # ======================================================================== (c) DEADMAN INHIBIT
    if "c" in only:
        C: dict = {}
        res["checks"]["c"] = C
        C["walk_start_attempts"] = []
        try:
          for attempt in range(4):
            r0 = go_armed("c")
            C["start"] = r0
            ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
            ses.run(2.0)
            ses.teleop = (0.4, 0.0, 0.0)
            w = observe(6.0)
            C["walk_speed_before_mps"] = round(max((r["speed"] or 0.0) for r in w[-20:]), 3)
            C["walk_start_attempts"].append({"speed": C["walk_speed_before_mps"], "armed": bool(ses.rt.sup.armed), "max_tilt": round(max(r["tilt"] for r in w), 1), "fell": any(r["fallen"] for r in w),
                                             "disarm_reason": ses.rt.sup.status(sim.t).get("reason")})
            flush()
            if ses.rt.sup.armed and C["walk_speed_before_mps"] > 0.2 and not any(r["fallen"] for r in w):
                break
          else:
            raise RuntimeError("walking at 0.4 m/s did not start cleanly in 4 attempts (see walk_start_attempts)")
          if True:
            n0, t0 = len(tap), sim.t
            ses.external_heartbeat = True                                  # the UI tab closes: no heartbeat any more
            post = observe(4.0)
            lost = [e for e in list(ses.rt._events) if e.get("event") == "heartbeat_lost" and e["t"] >= t0 - 1e-6]
            idle_t = next((t - t0 for (t, d) in msgs_since(t0, 0)), None)
            still_t = next((r["t"] - t0 for r in post if r["speed"] is not None and r["speed"] < 0.05), None)
            C["inhibit"] = {"t_heartbeat_lost_s": None if not lost else round(lost[0]["t"] - t0, 2), "t_first_IDLE_msg_s": None if idle_t is None else round(idle_t, 2),
                            "t_still_s": None if still_t is None else round(still_t, 2), "armed_after": bool(ses.rt.sup.armed), "inhibited": bool(ses.rt.sup.inhibited),
                            "min_z": round(min(r["z"] for r in post), 3), "max_tilt": round(max(r["tilt"] for r in post), 1), "fell": any(r["fallen"] for r in post),
                            "cmd_after_1s": post[min(20, len(post) - 1)]["cmd"], "n_rows": len(post), "event": lost[:1],
                            "timeline_t_speed_cmdvx_mode": [[round(r["t"] - t0, 2), None if r["speed"] is None else round(r["speed"], 3), r["cmd"][0], r["z"]] for r in post[::4]]}
            # key still held when the heartbeat returns: no motion
            ses.external_heartbeat = False
            ses.teleop, ses.held = (0.4, 0.0, 0.0), True
            tb = sim.t
            held_back = observe(2.5)
            hb_back = [e for e in list(ses.rt._events) if e.get("event") == "heartbeat_back" and e["t"] >= tb - 1e-6]
            C["back_key_held"] = {"max_speed_mps": round(max((r["speed"] or 0.0) for r in held_back), 3), "max_cmd_vx": max(abs(r["cmd"][0]) for r in held_back),
                                  "modes": sorted({d["mode"] for t, d in msgs_since(tb)}), "heartbeat_back_events": hb_back[:1]}
            # release (no key), then press again: motion resumes
            ses.teleop, ses.held = (0.0, 0.0, 0.0), False
            observe(1.0)
            ses.teleop, ses.held = (0.4, 0.0, 0.0), True
            tr0 = sim.t
            res_rows = observe(5.0)
            C["resume_debug"] = {"modes_speeds": sorted({(d["mode"], round(d["speed"], 2)) for t, d in msgs_since(tr0)}), "timeline_t_x_speed_cmdvx": [[round(r["t"] - tr0, 2), round(r["x"], 3), round(r["y"], 3), r["speed"], r["cmd"][0]] for r in res_rows[::5]],
                                 "ctrl_status": ses.ctrl.status(), "sup": ses.rt.sup.status(sim.t), "obstacle": ses.rt.obstacle_info, "walking_flag": getattr(ses.ctrl, "_walking", None)}
            C["resume_after_release"] = {"max_speed_mps": round(max((r["speed"] or 0.0) for r in res_rows), 3), "max_cmd_vx": max(r["cmd"][0] for r in res_rows),
                                         "fell": any(r["fallen"] for r in res_rows)}
            C["idle_msgs_modes_first_1s"] = [[round(t - t0, 2), d["mode"], round(d["speed"], 2)] for (t, d) in msgs_since(t0)[:30]]
            C["pass"] = bool(C["inhibit"]["t_first_IDLE_msg_s"] is not None and C["inhibit"]["t_first_IDLE_msg_s"] <= 0.6 and C["inhibit"]["armed_after"]
                             and not C["inhibit"]["fell"] and C["inhibit"]["min_z"] > 0.7 and C["back_key_held"]["max_speed_mps"] < 0.08
                             and C["back_key_held"]["max_cmd_vx"] < 1e-6 and C["resume_after_release"]["max_speed_mps"] > 0.2 and C["walk_speed_before_mps"] > 0.2)
            ses.teleop, ses.held = (0.0, 0.0, 0.0), True
        except Exception:
            C["error"] = traceback.format_exc()
        flush()

    # ======================================================================== (d) obstacle memory, pure-turn clearance
    # ======================================================================== (w) walk-start wobble characterisation
    if "w" in only:
        CLEAR[0] = True                                               # the obstacle stage is not under test here
        from humanoid_arc_bme.onboard.runtime.groot_controller import build_planner_message
        Wd: dict = {"trials": []}
        res["checks"]["w"] = Wd
        tr_ = {"on": False, "max": 0.0, "t_max": 0.0, "t0": 0.0}
        dr_ = {"on": False, "v": 0.0}

        def _rec(_s):
            if tr_["on"]:
                tl = bench.truth()["tilt_deg"]
                if tl > tr_["max"]:
                    tr_["max"], tr_["t_max"] = tl, sim.t - tr_["t0"]
        sim.every(0.02, _rec)

        def _direct(_s):
            if dr_["on"]:
                a = ses.ctrl.yaw
                orig_send(build_planner_message(1, (math.cos(a), math.sin(a), 0.0), (math.cos(a), math.sin(a), 0.0), dr_["v"], -1.0))
        sim.every(0.05, _direct)
        N_REP = 6
        speeds_base = [0.3, 0.4, 0.5]
        try:
            for rep in range(N_REP):
                for cond in ("on_ramp", "off_ramp", "on_direct"):
                    tr_.update(on=True, max=0.0, t_max=0.0, t0=sim.t)
                    r0w = go_armed(f"w {cond} {rep}")
                    Wd.setdefault("starts", []).append({"cond": cond, "rep": rep, "tilt_max_deg_reset_to_calm": round(tr_["max"], 1), "t_of_max_s": round(tr_["t_max"], 1),
                                                        "armed": r0w.get("armed"), "fallen": r0w.get("fallen"), "start": r0w.get("start"), "calm": r0w.get("calm")})
                    tr_["on"] = False
                    sim.render_paused = False
                    order = speeds_base[rep % 3:] + speeds_base[:rep % 3]
                    for v in order:
                        if not ses.rt.sup.armed:
                            ses.rt.reset_stop()
                            ses.arm()
                        ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
                        sim.render_paused = (cond == "off_ramp")
                        observe(3.0)
                        p0 = pose()[0]
                        tr_.update(on=True, max=0.0, t_max=0.0, t0=sim.t)
                        if cond == "on_direct":
                            ses.ctrl._streaming = False
                            dr_.update(on=True, v=v)
                        else:
                            ses.teleop = (v, 0.0, 0.0)
                        rows = observe(3.0)
                        p1 = pose()[0]
                        tilt_walk, t_at = tr_["max"], tr_["t_max"]
                        armed_end = bool(ses.rt.sup.armed)
                        fell = any(r["fallen"] for r in rows)
                        tripped = (not armed_end) and not fell
                        dr_["on"] = False
                        orig_send(build_planner_message(0, (0.0, 0.0, 0.0), (math.cos(ses.ctrl.yaw), math.sin(ses.ctrl.yaw), 0.0), -1.0, -1.0))
                        ses.teleop = (0.0, 0.0, 0.0)
                        if cond == "on_direct":
                            ses.ctrl._streaming = True
                        observe(2.5)
                        tr_["on"] = False
                        sim.render_paused = False
                        Wd["trials"].append({"cond": cond, "rep": rep, "speed_cmd": v, "tilt_max_deg_walk": round(tilt_walk, 1), "t_of_max_s_after_cmd": round(t_at, 2), "tilt_ge_20": bool(tilt_walk >= 20.0 or tripped or fell),
                                             "tripped_disarm": bool(tripped), "fell": bool(fell), "dist_m": round(math.dist(p0[:2], p1[:2]), 3), "armed_after": bool(ses.rt.sup.armed),
                                             "tilt_max_stand_prev": None})
                        flush()
            # summary table
            tab = {}
            for t in Wd["trials"]:
                k = f'{t["cond"]}@{t["speed_cmd"]}'
                e = tab.setdefault(k, {"n": 0, "tilt_ge_20": 0, "fell": 0, "max_tilts": [], "t_of_max": []})
                e["n"] += 1
                e["tilt_ge_20"] += int(t["tilt_ge_20"]); e["fell"] += int(t["fell"]); e["max_tilts"].append(t["tilt_max_deg_walk"]); e["t_of_max"].append(t["t_of_max_s_after_cmd"])
            Wd["summary"] = tab
        except Exception:
            Wd["error"] = traceback.format_exc()
        flush()

    # ======================================================================== (w2) turn-related wobble
    if "w2" in only:
        CLEAR[0] = True
        W2: dict = {"trials": []}
        res["checks"]["w2"] = W2
        t2 = {"on": False, "max": 0.0, "t_max": 0.0, "t0": 0.0}

        def _rec2(_s):
            if t2["on"]:
                tl = bench.truth()["tilt_deg"]
                if tl > t2["max"]:
                    t2["max"], t2["t_max"] = tl, sim.t - t2["t0"]
        sim.every(0.02, _rec2)
        try:
            for rep in range(8):
                go_armed(f"w2 {rep}")
                for kind, seq in (("turn_0.3rad/s_3s", [((0.0, 0.0, 0.3), 3.0)]),
                                  ("turn_3s_then_walk_0.4_3s", [((0.0, 0.0, 0.3), 3.0), ((0.4, 0.0, 0.0), 3.0)]),
                                  ("walk_0.4_3s_then_turn_3s", [((0.4, 0.0, 0.0), 3.0), ((0.0, 0.0, -0.3), 3.0)])):
                    if not ses.rt.sup.armed:
                        ses.rt.reset_stop()
                        ses.arm()
                    ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
                    observe(3.0)
                    t2.update(on=True, max=0.0, t_max=0.0, t0=sim.t)
                    fell = False
                    steps = []
                    for cmd, secs in seq:
                        ses.teleop = cmd
                        rows = observe(secs)
                        fell = fell or any(r["fallen"] for r in rows)
                        steps.append({"cmd": cmd, "tilt_max_so_far": round(t2["max"], 1)})
                    ses.teleop = (0.0, 0.0, 0.0)
                    armed_end = bool(ses.rt.sup.armed)
                    observe(2.5)
                    t2["on"] = False
                    W2["trials"].append({"kind": kind, "rep": rep, "tilt_max_deg": round(t2["max"], 1), "t_of_max_s": round(t2["t_max"], 1), "tripped_or_fell": bool((not armed_end) or fell or t2["max"] >= 20.0),
                                         "fell": bool(fell), "steps": steps})
                    flush()
            tab = {}
            for t in W2["trials"]:
                e = tab.setdefault(t["kind"], {"n": 0, "ge20": 0, "tilts": []})
                e["n"] += 1; e["ge20"] += int(t["tripped_or_fell"]); e["tilts"].append(t["tilt_max_deg"])
            W2["summary"] = tab
        except Exception:
            W2["error"] = traceback.format_exc()
        flush()

    CLEAR[0], MODEL[0] = False, True
    if "d" in only:
        Dd: dict = {}
        res["checks"]["d"] = Dd

        def info():
            oi = ses.rt.obstacle_info or {}
            rc = model_dist(1) if MODEL[0] else ses.stack.runner.clearance_ahead(sim.t)
            real = ses.stack.runner.clearance_ahead(sim.t)
            return {"real_runner_reading": None if real is None or real == math.inf else round(float(real), 3), "reading": None if rc is None else (None if rc == math.inf else round(float(rc), 3)), "reading_inf": rc == math.inf,
                    "st_dist": oi.get("distance"), "st_reason": oi.get("reason"), "st_cap": oi.get("cap")}

        def run_box(tag, box, half_xy, zc, dist0, vx=0.4):
            ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
            p, yaw, _, _ = pose()
            ux, uy = math.cos(yaw), math.sin(yaw)
            free = SCN.SC.free_run(bench.obstacles, p[0], p[1], yaw, bench.need)
            bx, by = p[0] + ux * (dist0 + half_xy), p[1] + uy * (dist0 + half_xy)
            R = {"free_run_m": round(float(free), 2), "box_face_from_pelvis_m": dist0, "start_xy": [round(float(p[0]), 2), round(float(p[1]), 2)], "yaw": round(yaw, 3)}
            if free < dist0 + 0.8:
                R["na"] = f"only {free:.1f} m free ahead"
                return R
            box.set_world_pose(np.array([bx, by, zc]))
            box.set_linear_velocity(np.zeros(3))
            BOXES[:] = [(box, half_xy, 2 * zc)]
            ses.run(2.5)                                                  # fresh frames of the box first (standing)
            R["standing_reading"] = info()
            ses.teleop = (vx, 0.0, 0.0)
            rows, t_s = [], sim.t
            vanished_at = None
            stopped_since = None
            while sim.t - t_s < 28.0:
                r = observe(0.1, extra=info)[-1]
                q = np.array([r["x"], r["y"]])
                gap = float((q[0] - p[0]) * ux + (q[1] - p[1]) * uy)       # travelled
                r["face_gap_m"] = dist0 - gap                               # pelvis to box face along the line
                rows.append(r)
                rd = r["reading"]
                if vanished_at is None and r["face_gap_m"] < 0.9 and (r["reading_inf"] or rd is None or rd > r["face_gap_m"] + 0.3):
                    vanished_at = r["face_gap_m"]
                if r["fallen"] or r["face_gap_m"] < 0.0:
                    break
                if (r["speed"] or 1.0) < 0.04 and max(abs(c) for c in r["cmd"]) < 1e-6:
                    stopped_since = stopped_since or sim.t
                    if sim.t - stopped_since > 1.0:
                        break
                else:
                    stopped_since = None
            stop_gap = rows[-1]["face_gap_m"]
            # key still held (box may be out of view now): must stay stopped
            hold_rows = observe(5.0, extra=info)
            q = np.array([hold_rows[-1]["x"], hold_rows[-1]["y"]])
            gap_after = dist0 - float((q[0] - p[0]) * ux + (q[1] - p[1]) * uy)
            bpos = np.asarray(box.get_world_pose()[0], float)
            R.update({"stop_face_gap_pelvis_m": round(stop_gap, 3), "gap_after_5s_key_held_m": round(gap_after, 3), "box_moved_m": round(float(math.hypot(bpos[0] - bx, bpos[1] - by)), 3),
                      "reading_vanished_at_face_gap_m": None if vanished_at is None else round(vanished_at, 3), "min_reading_seen_m": min((r["reading"] for r in rows if r["reading"] is not None), default=None),
                      "stage_reasons": sorted({str(r["st_reason"]) for r in rows + hold_rows}), "stage_dist_when_held_after_stop": hold_rows[-1]["st_dist"],
                      "reading_when_held_after_stop": hold_rows[-1]["reading"], "reading_inf_after_stop": hold_rows[-1]["reading_inf"],
                      "max_speed_mps": round(max((r["speed"] or 0.0) for r in rows), 3), "fell": any(r["fallen"] for r in rows + hold_rows),
                      "walk_s": round(rows[-1]["t"] - t_s, 1), "armed_after": bool(ses.rt.sup.armed),
                      "trace_t_facegap_reading_reason_stdist_cmdvx_speed_x_y_yawdeg": [[round(r["t"] - t_s, 1), round(r["face_gap_m"], 2), r["reading"], r["st_reason"], None if r["st_dist"] is None else round(r["st_dist"], 2), r["cmd"][0], None if r["speed"] is None else round(r["speed"], 2), round(r["x"], 2), round(r["y"], 2), round(math.degrees(r["yaw"]), 1)] for r in rows[::2]]})
            # body radius: pelvis must stay >= body_radius (0.25) + gap 0.10 clear of the face -> pelvis-to-face >= 0.35
            R["pass"] = bool(not R["fell"] and stop_gap >= BOUNDS["body_radius_m"] + BOUNDS["obstacle_gap_m"] and gap_after >= BOUNDS["body_radius_m"] + BOUNDS["obstacle_gap_m"]
                             and R["box_moved_m"] < 0.03 and R["max_speed_mps"] > 0.2)
            BOXES[:] = []
            box.set_world_pose(np.array([100.0, 100.0 if box is bench.box else 102.0, 0.45 if box is bench.box else 0.2]))
            box.set_linear_velocity(np.zeros(3))
            return R

        try:
            for tag, boxname, half, zc in (() if args.skip_d123 else (("d1_low_box_0.4m_approach_0.4", "lowbox", 0.2, 0.2), ("d2_tall_box_0.9m_approach_0.4", "box", 0.225, 0.45))):
                go_armed(tag)
                ses.run(2.0)
                box = bench.lowbox if boxname == "lowbox" else bench.box
                Dd[tag] = run_box(tag, box, half, zc, 2.6)
                flush()
            # d3: pure turn with a reading under 0.45 m ahead, then the control (nothing ahead)
            if args.skip_d123:
                go_armed("d4")
            if not ses.rt.sup.armed:
                ses.rt.reset_stop()
                ses.arm()
            ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
            ses.run(1.0)
            T = {}
            for tag, face in (() if args.skip_d123 else (("turn_box_face_0.30m", 0.30), ("turn_box_face_0.40m", 0.40), ("turn_control_no_box", None))):
                p, yaw, _, _ = pose()
                ux, uy = math.cos(yaw), math.sin(yaw)
                ses.teleop = (0.0, 0.0, 0.0)
                if face is None:
                    bench.box.set_world_pose(np.array([100.0, 100.0, 0.45]))
                else:
                    bench.box.set_world_pose(np.array([p[0] + ux * (face + 0.225), p[1] + uy * (face + 0.225), 0.45]))
                bench.box.set_linear_velocity(np.zeros(3))
                BOXES[:] = [] if face is None else [(bench.box, 0.225, 0.9)]
                ses.run(3.0)
                inf0 = info()
                y0 = pose()[1]
                ses.teleop = (0.0, 0.0, 0.4)
                rows = observe(3.0, extra=info)
                y1 = pose()[1]
                bpos = np.asarray(bench.box.get_world_pose()[0], float)
                T[tag] = {"reading_standing": inf0, "stage_reasons": sorted({str(r["st_reason"]) for r in rows}), "stage_dist": [r["st_dist"] for r in rows[::10]], "max_|cmd_wz|": round(max(abs(r["cmd"][2]) for r in rows), 3),
                          "yaw_change_deg": round(math.degrees(wrap(y1 - y0)), 1), "box_moved_m": None if face is None else round(float(math.hypot(bpos[0] - (p[0] + ux * (face + 0.225)), bpos[1] - (p[1] + uy * (face + 0.225)))), 3),
                          "fell": any(r["fallen"] for r in rows)}
                ses.teleop = (0.0, 0.0, 0.0)
                observe(2.0)
            for k in (() if args.skip_d123 else ("turn_box_face_0.30m", "turn_box_face_0.40m")):
                T[k]["pass"] = bool(abs(T[k]["yaw_change_deg"]) < 3.0 and T[k]["max_|cmd_wz|"] < 1e-6 and not T[k]["fell"])
            T["control_turns"] = None if args.skip_d123 else bool(abs(T["turn_control_no_box"]["yaw_change_deg"]) > 15.0)
            Dd["d3_pure_turn"] = T
            # d4: a vanished obstacle (a person who walked away): turn possible? walk still blocked? free after 0.8 rad? clear_memory endpoint
            def see_then_remove(face):
                ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
                p, yaw, _, _ = pose()
                ux, uy = math.cos(yaw), math.sin(yaw)
                bench.box.set_world_pose(np.array([p[0] + ux * (face + 0.225), p[1] + uy * (face + 0.225), 0.45]))
                bench.box.set_linear_velocity(np.zeros(3))
                BOXES[:] = [(bench.box, 0.225, 0.9)]
                ses.run(2.0)
                ses.teleop = (0.4, 0.0, 0.0)
                observe(1.5, extra=info)
                ses.teleop = (0.0, 0.0, 0.0)
                bench.box.set_world_pose(np.array([100.0, 100.0, 0.45]))
                BOXES[:] = []
                ses.run(10.0)

            def attempt(tag, cmd, secs):
                rearmed = False
                if not ses.rt.sup.armed:                                    # an earlier step tripped (tilt limit): re-ARM first, noted in the result
                    ses.rt.reset_stop()
                    ses.arm()
                    ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), True
                    observe(1.5)
                    rearmed = True
                y0, p0 = pose()[1], pose()[0]
                ses.teleop = cmd
                rows = observe(secs, extra=info)
                ses.teleop = (0.0, 0.0, 0.0)
                observe(1.0)
                return {"stage_reasons": sorted({str(r["st_reason"]) for r in rows}), "max_|cmd|": [round(max(abs(r["cmd"][i]) for r in rows), 3) for i in range(3)],
                        "yaw_change_deg": round(math.degrees(wrap(pose()[1] - y0)), 1), "moved_m": round(math.dist(pose()[0][:2], p0[:2]), 3), "armed": bool(ses.rt.sup.armed), "rearmed_before": rearmed,
                        "disarm_reason": ses.rt.sup.status(sim.t).get("reason")}

            K = {}
            see_then_remove(0.65)
            K["reading_after_removal"] = info()
            K["1_walk_blocked_expected"] = attempt("walk", (0.4, 0.0, 0.0), 4.0)
            K["2_turn_in_place_expected_slow"] = attempt("turn", (0.0, 0.0, 0.4), 9.0)          # 0.25 rad/s x 9 s = 2.2 rad > the 0.8 rad release
            K["3_walk_after_0.8rad_expected_free"] = attempt("walk", (0.4, 0.0, 0.0), 4.0)
            # clear_memory endpoint
            see_then_remove(0.65)
            K["4_walk_blocked_before_clear"] = attempt("walk", (0.4, 0.0, 0.0), 3.0)
            try:
                bad = ses.rt.clear_obstacle_memory("nope", client="local")
            except Exception as e:  # noqa: BLE001
                bad = f"{type(e).__name__}: {e}"
            K["5_clear_wrong_confirm"] = str(bad)
            K["6_clear_ok"] = ses.rt.clear_obstacle_memory("CLEAR MEMORY", client="local")
            K["7_walk_after_clear_expected_free"] = attempt("walk", (0.4, 0.0, 0.0), 4.0)
            K["clear_logged"] = [e for e in list(ses.rt._events) if "memory" in str(e.get("event", ""))][-2:]
            Dd["d4_vanished_obstacle_memory"] = K
        except Exception:
            Dd["error"] = traceback.format_exc()
        flush()

    res["timing"] = bench.timing() if hasattr(bench, "timing") else None
    res["complete"] = True
    flush()
    print("P4_DONE", flush=True)
    return res


FAILED = False
try:
    main()
except Exception:
    print("P4_TRACEBACK", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    try:
        if "bench" in globals() and hasattr(bench.deploy, "close"):
            bench.deploy.close()
    except Exception:  # noqa: BLE001
        pass
    app.close()
if FAILED:
    sys.exit(1)
