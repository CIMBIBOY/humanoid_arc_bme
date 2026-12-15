"""The footprint guard (lidar + the head depth camera + own-body mask + memory) with the SIMULATOR's own camera and lidar, in Isaac.

    footprint_sim.py --scene S --deploy-dir D --deploy-ld L --out result.json [--phases A,B,C]

The simulated depth image shows the robot's real legs and arms (rendered), so this tests what a calculated image cannot: whether the own-body
mask hides them. Phases (robot standing unless said):
  A  empty floor, arms in several poses: every flagged cell must be a real wall or object, none on the robot or the floor.
  B  a box 10 / 15 / 20 cm high put in front at several distances: the reading against the true distance from the pelvis.
  C  walk toward a low box at 0.35 m/s with the robot's obstacle stage: where it stops; then turn on the spot (as the operator would), walk on:
     did it turn, did it touch the box.
The guard and the stage are the robot's code (onboard/nav), the stage configured as the robot's cli does (defaults, ramp mode).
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
for a in ("--scene", "--deploy-dir", "--deploy-ld", "--out"):
    ap.add_argument(a, required=True)
ap.add_argument("--phases", default="A,B,C")
ap.add_argument("--sync-joints", action="store_true", help="the guard gets the joint angles of the time of its (older) sensor frame, as with fresh frames; without: the current ones")
ap.add_argument("--two-process", action="store_true", help="physics + deploy in their own process (sim_physics.py), this one draws the sensors at the configured 10 Hz; the box is then fixed: --box x,y,w,d,h")
ap.add_argument("--box", default="7.55,1.2,0.3,0.3,0.1", help="two-process only: the box (centre x, y, width, depth, height)")
ap.add_argument("--floor-plane", action="store_true", help="FootprintConfig.floor_plane: fit the floor as a plane (height + small tilt)")
ap.add_argument("--robot-tree", default="", help="unused (the guard comes from this repo; identical to the robot branch's file)")
args = ap.parse_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("footprint_sim", lidar=True)

import numpy as np  # noqa: E402

START = (4.4, 1.2, 0.0)
PHASES = [p for p in args.phases.split(",") if p]
# 17 upper-body joints: waist yaw/roll/pitch, left arm (shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw), right arm (same)
ARM_POSES = {
    "arms_down": [0] * 17,
    "arms_forward": [0, 0, 0, -1.4, 0, 0, 0.3, 0, 0, 0, -1.4, 0, 0, 0.3, 0, 0, 0],
    "arms_up": [0, 0, 0, -2.5, 0, 0, 0.2, 0, 0, 0, -2.5, 0, 0, 0.2, 0, 0, 0],
    "arms_out": [0, 0, 0, 0, 1.5, 0, 0.3, 0, 0, 0, 0, -1.5, 0, 0.3, 0, 0, 0],
    "hands_low_in_front": [0, 0, 0, -0.7, 0.1, 0, 1.6, 0, 0, 0, -0.7, -0.1, 0, 1.6, 0, 0, 0],
    "waist_turned_arms_forward": [0.4, 0, 0, -1.4, 0, 0, 0.3, 0, 0, 0, -1.4, 0, 0, 0.3, 0, 0, 0],
}


class Src:
    def __init__(self, fn):
        self.latest = fn


def main() -> None:
    from humanoid_arc_bme.isaac import scene as SC
    from humanoid_arc_bme.isaac import session as SS
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.onboard.nav.footprint_guard import DepthPoints, FootprintConfig, FootprintGuard
    from humanoid_arc_bme.onboard.sensors.hub import roll_pitch

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    base = out.with_suffix("").as_posix()
    res: dict = {"args": vars(args)}

    def save():
        out.write_text(json.dumps(res, indent=1, default=str))

    def hook(b):
        from isaacsim.core.api.objects import FixedCuboid
        if args.two_process:
            b.nav_boxes = [FixedCuboid("/World/TestBox0", position=np.array([BOX[0], BOX[1], BOX[4] / 2.0]), scale=np.array(BOX[2:5]), color=np.array([0.8, 0.3, 0.2]))]
            return
        b.nav_boxes = [FixedCuboid("/World/NavBox0", position=np.array([100.0, 120.0, 0.5]), scale=np.array([0.3, 0.3, 0.15]), color=np.array([0.8, 0.3, 0.2]))]

    physics = None
    BOX = tuple(float(v) for v in args.box.split(","))
    link_file = base + "_link.json"
    if args.two_process:
        import atexit
        import subprocess
        Path(link_file).unlink(missing_ok=True)
        plog = open(base + "_physics.log", "w")
        physics = subprocess.Popen([sys.executable, str(Path(__file__).with_name("sim_physics.py")), "--scene", args.scene, "--deploy-dir", args.deploy_dir,
                                    "--deploy-ld", args.deploy_ld, "--link-file", link_file, "--add-obstacles", args.box,
                                    "--run-dir", base + "_physics"], stdout=plog, stderr=subprocess.STDOUT)

        def _stop_physics():
            if physics.poll() is None:
                physics.terminate()
                try:
                    physics.wait(20)
                except subprocess.TimeoutExpired:
                    physics.kill()
        atexit.register(_stop_physics)
        t0 = time.time()
        while "SIM_PHYSICS_READY" not in Path(plog.name).read_text(errors="replace"):          # one Isaac process loads at a time (as c2g_sim does)
            if physics.poll() is not None or time.time() - t0 > 400.0:
                raise RuntimeError("the physics process did not become ready; see " + plog.name)
            time.sleep(1.0)
        print("FP_PHYSICS_READY", round(time.time() - t0, 1), flush=True)

    SS.DEFAULT_LIMITS = Path(__file__).resolve().parents[2] / "config" / "g1_limits_today.yaml"   # the run profile (was a private copy of the robot tree)
    bench = Bench(args.scene, base + "_runlog", controller="sonic", deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld, realtime=True,
                  defer_boot=True, setup_hook=hook, cameras=("d435",), role="render" if physics else "full", link_file=link_file if physics else None, ctrl_extra={"facing_state_path": base + "_facing.json"})
    ses, rig, sim = bench.ses, bench.rig, bench.sim
    bench.start_controller()

    # --- the guard, built from the simulator's sensors as footprint_wiring builds it from the robot's
    depth = DepthPoints(Src(lambda: (None, rig.depth("d435"))), stride=4, start=False)
    clock = lambda: sim.t  # noqa: E731

    def state():
        return getattr(ses.rt, "state", None)

    hist: list = []                                  # (t, joints, attitude) at 50 Hz

    def record(_s):
        st = state()
        if st is not None:
            hist.append((sim.t, dict(zip(st.joint_names, st.joint_pos)), roll_pitch(st.imu.quat)))
            del hist[:-100]

    sim.every(0.02, record)

    def frame_time():
        stamps = [f.stamp for f in (rig.lidar_frame(), rig.depth("d435")) if f is not None]
        return min(stamps) if stamps else None

    def at_frame(i):
        if not args.sync_joints or not hist:
            return None
        ft = frame_time()
        return None if ft is None else min(hist, key=lambda h: abs(h[0] - ft))[i]

    def joints_fn():
        got = at_frame(1)
        if got is not None:
            return got
        st = state()
        return None if st is None else dict(zip(st.joint_names, st.joint_pos))

    def attitude_fn():
        got = at_frame(2)
        if got is not None:
            return got
        st = state()
        return None if st is None else roll_pitch(st.imu.quat)

    def pose_fn():
        est = ses.localizer.estimate(clock())
        return None if est is None or not est.healthy else (est.pose.position[0], est.pose.position[1], est.pose.yaw())

    guard = FootprintGuard(Src(rig.lidar_frame), depth=depth, joints_fn=joints_fn, attitude_fn=attitude_fn, pose_fn=pose_fn,
                           cfg=FootprintConfig(floor_plane=args.floor_plane) if args.two_process else FootprintConfig(max_age_s=1.0, pose_jump_m=0.6, floor_plane=args.floor_plane), clock=clock)   # sim lidar: one frame per 0.5 s, so the pose moves further between updates than at 10 Hz    # the simulated lidar delivers a frame every 0.5 s (the real one 10 Hz)

    class Dist:
        """The stage's distance source: refresh the depth frame, update, read (all on simulation time)."""
        heading_aware = False

        def __call__(self, direction, heading=0.0):
            depth.capture()
            return guard(direction)

    ses.rt.obstacle.distance = Dist()
    stage = ses.rt.obstacle
    print("STAGE", {k: getattr(stage, k) for k in ("mode", "a_stop", "d_margin", "turn_clearance_m", "turn_wz_max", "hard_floor_m")}, flush=True)

    log: list = []

    def sample(_s):
        st = stage.last
        tr = bench.truth()
        snap = guard.snapshot()
        log.append({"t": round(sim.t, 2), "x": float(tr["pos"][0]), "y": float(tr["pos"][1]), "yaw": float(tr["yaw"]), "fwd": snap[1], "rear": snap[2],
                    "fresh": snap[0] is not None, "frame_age": None if frame_time() is None else round(sim.t - frame_time(), 2), "ginfo": guard.info.get("reason"), "floor": guard.info.get("floor_z"), "reason": None if st is None else st.reason, "cmd": None if st is None else [round(float(v), 3) for v in st.cmd],
                    "dist": None if st is None else st.distance, "last_cmd": [round(float(v), 3) for v in ses.rt.last_cmd], "info": guard.info.get("reason")})

    sim.every(0.1, sample)

    def place(h, near_x, w=0.3, d=0.3, y=None):
        if args.two_process:
            return                                                   # the box is fixed (--box)
        c = bench.nav_boxes[0]
        c.set_local_scale(np.array([w, d, h]))
        c.set_world_pose(np.array([near_x + w / 2, START[1] if y is None else y, h / 2]))

    def hide():
        if args.two_process:
            return
        bench.nav_boxes[0].set_world_pose(np.array([100.0, 120.0, 0.5]))

    def stand(seconds=8.0):
        hide()
        for attempt in range(4):
            ses.external_heartbeat = True
            sim.render_paused = False
            bench.reset(START)
            ses.external_heartbeat = False
            ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), False
            ses.run(4.0)
            ok, why = ses.arm()
            ses.run(seconds)
            tr = bench.truth()
            if ok and ses.rt.sup.armed and not tr["fallen"] and math.dist(tr["pos"][:2], START[:2]) < 0.6:
                stage._mem.clear(); stage._cand.clear()
                guard.clear_memory()                               # the reset teleported the robot: the guard latches "pose jumped" (the operator clears it)
                ses.run(3.0)
                return True, why
            print("FP_START_RETRY", attempt, ok, why, bool(tr["fallen"]), flush=True)
        return False, "could not start standing"

    def window(t0, t1):
        return [r for r in log if t0 <= r["t"] <= t1]

    def truth_clear(px, py):
        return SC.clearance(bench.obstacles, px, py)

    # ------------------------------------------------------------------ A: own body and floor
    if "A" in PHASES:
        res["A"] = {}
        ok, why = stand(6.0)
        res["A"]["armed"] = bool(ok and ses.rt.sup.armed)
        for name, pose in ARM_POSES.items():
            ses.ctrl.set_upper_body(pose, [0.0] * 7, [0.0] * 7)
            ses.run(5.0)                                            # the arm moves (rate limited), the guard sees it
            t0 = sim.t
            ses.run(5.0)
            rows = window(t0, sim.t)
            v = guard.view3d(max_points=2000)
            tr = bench.truth()
            c, s = math.cos(tr["yaw"]), math.sin(tr["yaw"])
            cells = np.asarray(v["cells"], float).reshape(-1, 3) / 100.0
            bad = []
            for cx, cy, cz in cells:                                # a flagged cell far from every real wall or object is on the robot or the floor
                wx, wy = tr["pos"][0] + c * cx - s * cy, tr["pos"][1] + s * cx + c * cy
                if truth_clear(wx, wy) > 0.2:
                    bad.append([round(float(cx), 2), round(float(cy), 2), round(float(cz), 2)])
            fw = [r["fwd"] for r in rows if r["fwd"] is not None]
            res["A"][name] = {"samples": len(rows), "no_reading": sum(1 for r in rows if not r["fresh"]),
                              "fwd_min": None if not fw else min(fw), "cells": int(len(cells)), "false_cells": len(bad), "false_cells_body_xyz_m": bad[:15],
                              "own_points_masked": v.get("ignored_near_count"), "reasons": sorted({str(r["info"]) for r in rows})[:4],
                              "tilt_deg": round(float(tr["tilt_deg"]), 1), "fallen": bool(tr["fallen"])}
            print("A", name, json.dumps(res["A"][name]), flush=True)
            save()
        ses.ctrl.release_upper_body()

    # ------------------------------------------------------------------ B: low box seen at what distance
    if "B" in PHASES:
        res["B"] = []
        ok, why = stand(6.0)
        for h in (0.10, 0.15, 0.20):
            for near in (2.5, 2.0, 1.5, 1.0, 0.8, 0.6, 0.45):
                tr = bench.truth()
                place(h, tr["pos"][0] + near)
                guard.clear_memory()
                t0 = sim.t
                ses.run(3.0)
                rows = [r for r in window(t0 + 1.5, sim.t)]
                fw = [r["fwd"] for r in rows if r["fwd"] is not None]
                rec = {"h": h, "true_near_face_m": round(near, 2), "reading_median": None if not fw else round(float(np.median(fw)), 3),
                       "reading_inf_share": round(sum(1 for f in fw if f == math.inf) / max(1, len(fw)), 2), "no_reading": sum(1 for r in rows if not r["fresh"])}
                res["B"].append(rec)
                print("B", json.dumps(rec), flush=True)
                save()
        hide()

    # ------------------------------------------------------------------ C: walk up to a low box, turn, go on
    if "C" in PHASES:
        res["C"] = []
        for h in ((BOX[4],) if args.two_process else (0.10, 0.20)):
            ok, why = stand(6.0)
            tr = bench.truth()
            near_x = BOX[0] - BOX[2] / 2 if args.two_process else float(tr["pos"][0]) + 3.0
            place(h, near_x)
            ses.run(1.5)
            ses.held = True
            t_start = sim.t
            ses.teleop = (0.35, 0.0, 0.0)
            ses.run(30.0, until=lambda s: (stage.last is not None and stage.last.reason in ("blocked", "stopdist", "turn_only") and
                                           math.hypot(*ses.rt.last_cmd[:2]) < 0.05 and sim.t - t_start > 3.0) or bench.truth()["fallen"])
            ses.run(2.0)                                           # it stops
            tr = bench.truth()
            stop = {"pelvis_x": float(tr["pos"][0]), "pelvis_y": float(tr["pos"][1]), "yaw": float(tr["yaw"])}
            row = log[-1]
            stop.update({"reason": row["reason"], "reading": row["dist"], "fwd": row["fwd"], "last_cmd": row["last_cmd"]})
            v = guard.view3d(max_points=500)
            cw = np.asarray(v["cells"], float).reshape(-1, 3) / 100.0
            stop["cells_body_m_nearest_20"] = sorted(([round(float(a), 2), round(float(b), 2), round(float(c), 2)] for a, b, c in cw), key=lambda q: math.hypot(q[0], q[1]))[:20]
            stop["fwd_hits_cm"] = v["fwd"]["hits"][:10]
            stop["ignored_near_count"] = v.get("ignored_near_count")
            att = attitude_fn()
            stop["tilt_deg_truth"] = round(float(tr["tilt_deg"]), 2)
            stop["attitude_used_deg"] = None if att is None else [round(math.degrees(float(a)), 2) for a in att]
            zs = [q[2] for q in (cw.tolist())]
            stop["cells_z_below_0.15"] = sum(1 for z in zs if z < 0.15)
            stop["cells_z_hist_cm"] = {str(k): sum(1 for z in zs if k <= z * 100 < k + 3) for k in range(0, 30, 3)}
            w = [r for r in log if r["t"] >= sim.t - 6.0 and r["fwd"] is not None]
            stop["fwd_last6s"] = [[r["t"], round(r["x"], 2), None if r["fwd"] == math.inf else round(r["fwd"], 2), round(float(math.hypot(*r["last_cmd"][:2])), 2)] for r in w][::3][:25]
            stop["scene_clearance_here_m"] = round(float(truth_clear(float(tr["pos"][0]), float(tr["pos"][1]))), 2)
            rec = {"h": h, "box_near_face_x": round(near_x, 2), "stop": stop}
            # the operator turns on the spot (left), then walks on at the turned heading
            yaw0 = float(tr["yaw"])
            t1 = sim.t
            ses.teleop = (0.0, 0.0, 0.4)
            ses.run(25.0, until=lambda s: abs(math.degrees(math.remainder(float(bench.truth()["yaw"]) - yaw0, 2 * math.pi))) >= 100.0)
            rows = window(t1, sim.t)
            tr = bench.truth()
            rec["turn"] = {"yaw_change_deg": round(math.degrees(math.remainder(float(tr["yaw"]) - yaw0, 2 * math.pi)), 1),
                           "reasons": sorted({str(r["reason"]) for r in rows}), "max_wz_passed": round(max((abs(r["last_cmd"][2]) for r in rows), default=0.0), 3)}
            t2 = sim.t
            ses.teleop = (0.35, 0.0, 0.0)
            ses.run(7.0)
            rows = window(t2, sim.t)
            tr = bench.truth()
            rec["after_turn_walk"] = {"moved_m": round(math.hypot(float(tr["pos"][0]) - stop["pelvis_x"], float(tr["pos"][1]) - stop["pelvis_y"]), 2),
                                      "reasons": sorted({str(r["reason"]) for r in rows}), "fallen": bool(tr["fallen"])}
            allrows = window(t_start, sim.t)
            by = START[1]
            rec["closest_pelvis_to_box_m"] = round(min(math.hypot(max(near_x - r["x"], 0.0, r["x"] - (near_x + 0.3)), max(abs(r["y"] - by) - 0.15, 0.0)) for r in allrows), 3)
            rec["stop_distance_pelvis_to_box_face_m"] = round(near_x - stop["pelvis_x"], 3)
            res["C"].append(rec)
            res.setdefault("C_traces", {})[str(h)] = [[r["t"], round(r["x"], 3), round(r["y"], 3), round(r["yaw"], 3), r["reason"], r["dist"], r["fwd"], r["ginfo"], r["frame_age"], r["floor"]] for r in allrows][::2]
            print("C", json.dumps(rec, default=str), flush=True)
            ses.teleop, ses.held = (0.0, 0.0, 0.0), False
            hide()
            save()
    res["guard_reasons_seen"] = sorted({str(r["info"]) for r in log})[:10]
    save()
    print("FOOTPRINT_DONE", flush=True)


FAILED = False
try:
    main()
except Exception:
    print("FOOTPRINT_TRACEBACK", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
