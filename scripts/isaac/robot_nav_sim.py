"""SONIC walking in Isaac, steered by the ROBOT tree's click-to-go (robot_nav_server.py), around boxes that are in no map.

    robot_nav_sim.py --scene S --deploy-dir D --deploy-ld L --robot-tree T --routes box1,door --n 3 --out result.json

The robot's navigation and obstacle stage decide the velocity command; the simulator's runtime only passes it to SONIC (its own obstacle
stage is replaced by a pass-through, so the stack under test is the robot's). Pose = truth + noise. Lidar = simulated Mid-360 at 2 Hz.
Per trial: outcome, time, closest approach of the pelvis to a box or wall, and a trace (<out>_trace.jsonl) for plots.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
for a in ("--scene", "--deploy-dir", "--deploy-ld", "--robot-tree", "--out"):
    ap.add_argument(a, required=True)
ap.add_argument("--routes", default="box1")
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--limit-s", type=float, default=90.0)
ap.add_argument("--ghost-lidar", action="store_true", help="render NO sensors (no 80 ms physics freezes); lidar points calculated from walls and boxes at 10 Hz")
ap.add_argument("--goal-speed", default="", help="G1_GOAL_SPEED for the navigation process")
args = ap.parse_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("robot_nav_sim", lidar=True)

import numpy as np  # noqa: E402

# name: start (x, y, yaw), goal (x, y), boxes (x, y, w, d, h) present from the start, drop = a 0.45 m box put on the route while walking
ROUTES = {
    "box1": ((4.4, 1.2, 0.0), (7.0, 1.5), [(6.0, 1.35, 0.3, 0.3, 1.0)], False),                       # the old c8 box test
    "drop": ((4.4, 1.2, 0.0), (7.0, 3.5), [], True),
    "boxes": ((4.4, 1.0, math.pi / 2), (7.0, 4.8), [(5.2, 2.2, 0.4, 0.4, 0.9), (6.6, 3.3, 0.4, 0.4, 0.9)], False),
    "door": ((6.5, 1.5, math.pi / 2), (1.5, 4.0), [(5.2, 3.6, 0.4, 0.4, 0.9), (2.2, 4.9, 0.4, 0.4, 0.9)], False),   # through the 0.86 m door
}
NAMES = [r for r in args.routes.split(",") if r]
MAX_BOXES = max(len(ROUTES[r][2]) for r in NAMES)


class NavProcess:
    def __init__(self, tree, log):
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "LD_PRELOAD")}
        env.update({"PYTHONPATH": tree, "OMP_NUM_THREADS": "1"})
        if args.goal_speed:
            env["G1_GOAL_SPEED"] = args.goal_speed
        self.p = subprocess.Popen(["/usr/bin/python3", str(Path(__file__).with_name("robot_nav_server.py"))], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=open(log, "w"), env=env)

    def call(self, m: dict) -> dict:
        b = pickle.dumps(m)
        self.p.stdin.write(struct.pack("<I", len(b)) + b)
        self.p.stdin.flush()
        head = self.p.stdout.read(4)
        if len(head) < 4:
            raise RuntimeError("the navigation process died; see its log")
        return pickle.loads(self.p.stdout.read(struct.unpack("<I", head)[0]))


class PassStage:
    """In place of the simulator's obstacle stage: the robot's own stage already ran in the navigation process."""
    has_sensor, enabled, mode, distance = True, True, "pass", None

    def apply(self, cmd):
        from humanoid_arc_bme.onboard.nav.obstacle_stage import StageResult
        return StageResult(tuple(float(v) for v in cmd), 1.0, "clear", None, 0.0, 0)

    def __getattr__(self, name):
        return lambda *a, **k: {}


ANGLES = np.linspace(-math.pi, math.pi, 720, endpoint=False)


def rect_segments(cx, cy, hx, hy, yaw, height):
    c, s_ = math.cos(yaw), math.sin(yaw)
    q = [(cx + c * a - s_ * b, cy + s_ * a + c * b) for a, b in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
    return [(*q[i], *q[(i + 1) % 4], height) for i in range(4)]


def ghost_scan(segs, x, y, rng):
    """World-frame points: first hit per azimuth at three heights (like scripts/sim2d_click_to_go.py) and floor returns 0.8-7 m."""
    sg = np.asarray(segs, float)
    a, e = sg[:, :2] - (x, y), sg[:, 2:4] - sg[:, :2]
    dx, dy = np.cos(ANGLES)[:, None], np.sin(ANGLES)[:, None]
    den = dx * e[:, 1] - dy * e[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / den
        u = (a[:, 0] * dy - a[:, 1] * dx) / den
    hit = (np.abs(den) > 1e-9) & (t > 0.05) & (u >= 0) & (u <= 1)
    pts, first = [], None
    for h in (0.3, 0.6, 0.9):
        r = np.where(hit & (sg[:, 4] >= h), t, np.inf).min(axis=1)
        first = r if first is None else first
        ok = r < 12
        d = r[ok] + rng.normal(0, 0.01, ok.sum())
        pts.append(np.c_[x + d * np.cos(ANGLES[ok]), y + d * np.sin(ANGLES[ok]), np.full(ok.sum(), h)])
    rr, k = rng.uniform(0.8, 7.0, 2500), rng.integers(0, len(ANGLES), 2500)
    ok = rr < first[k]
    pts.append(np.c_[x + rr[ok] * np.cos(ANGLES[k][ok]), y + rr[ok] * np.sin(ANGLES[k][ok]), rng.normal(0, 0.01, ok.sum())])
    return np.vstack(pts).astype(np.float32)


def main() -> None:
    from humanoid_arc_bme.isaac import scene as SC
    from humanoid_arc_bme.isaac.scenarios import Bench

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    base = out.with_suffix("").as_posix()

    def hook(b):
        from isaacsim.core.api.objects import FixedCuboid
        # pre-made unit cubes, moved and scaled per route
        b.nav_boxes = [FixedCuboid(f"/World/NavBox{i}", position=np.array([100.0 + 2 * i, 120.0, 0.5]), scale=np.array([0.4, 0.4, 0.9]),
                                   color=np.array([0.8, 0.3, 0.2])) for i in range(MAX_BOXES)]

    # the limits the robot walks with (0.5 m/s, 0.5 rad/s); the simulator's default file allows only 0.2 / 0.3
    from humanoid_arc_bme.isaac import session as SS
    SS.DEFAULT_LIMITS = Path(args.robot_tree) / "config" / "g1_limits_today.yaml"
    bench = Bench(args.scene, base + "_runlog", controller="sonic", deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld, realtime=True,
                  defer_boot=True, setup_hook=hook, cameras=("d435",), ctrl_extra={"facing_state_path": base + "_facing.json"})
    ses = bench.ses
    ses.rt.obstacle = PassStage()
    print("MESSAGE_HOLD", ses.ctrl.hold.enabled, flush=True)
    nav = NavProcess(args.robot_tree, base + "_nav.log")
    nav.call({"op": "reset"})                                    # imports done before the deploy starts (it gives up on a 0.5 s stall)
    trace = open(base + "_trace.jsonl", "w")
    bench.start_controller()
    rows, seen_stamp = [], [None]
    current, ghost_rng = [None], np.random.default_rng(0)

    def message(op, **extra):
        tr = bench.truth()
        m = {"op": op, "t": float(bench.sim.t), "pose": (float(tr["pos"][0]), float(tr["pos"][1]), float(tr["yaw"])), **extra}
        if args.ghost_lidar:
            if seen_stamp[0] is None or abs(bench.sim.t - seen_stamp[0]) >= 0.1 - 1e-9:
                seen_stamp[0] = float(bench.sim.t)
                run = current[0]
                segs = [q for ob in bench.obstacles for q in rect_segments(*ob, 1.5)]
                segs += [q for bx, by, bw, bd, bh in (run["live"] if run else []) for q in rect_segments(bx, by, bw / 2, bd / 2, 0.0, bh)]
                m["points"] = ghost_scan(segs, m["pose"][0], m["pose"][1], ghost_rng)
            return nav.call(m), tr
        raw, sp = bench.rig.lidar_raw(), bench.rig.lidar_scan_pose()
        if raw is not None and sp is not None and raw[2] != seen_stamp[0]:
            seen_stamp[0] = raw[2]
            m["points"] = (raw[0] @ np.asarray(sp[1]).T + np.asarray(sp[0])).astype(np.float32)
        return nav.call(m), tr

    def clearance(p, boxes):
        d = SC.clearance(bench.obstacles, p[0], p[1])
        for x, y, w, h, _ in boxes:
            d = min(d, math.hypot(max(abs(p[0] - x) - w / 2, 0.0), max(abs(p[1] - y) - h / 2, 0.0)))
        return float(d)

    def place(cubes_i, x, y, w, d, h):
        c = bench.nav_boxes[cubes_i]
        c.set_local_scale(np.array([w, d, h]))
        c.set_world_pose(np.array([x, y, h / 2]))

    def control(_sim):
        """20 Hz of SIMULATED time, inside the physics stepping (one outer step covers a whole 0.5 s lidar frame)."""
        run = current[0]
        if run is None or run["outcome"] is not None or run["error"]:
            return
        try:
            if run["phase"] == "map":
                message("map")
                return
            r, tr = message("step")
            run["reply"] = r
            ses.teleop = tuple(r["cmd"])
            p = tr["pos"]
            if run["last"] is not None:
                run["walked"] += math.hypot(p[0] - run["last"][0], p[1] - run["last"][1])
            run["last"] = (float(p[0]), float(p[1]))
            c = clearance(p, run["live"])
            run["low"] = min(run["low"], c)
            trace.write(json.dumps({"route": run["name"], "trial": run["trial"], "t": round(bench.sim.t - run["t0"], 2), "x": round(float(p[0]), 3),
                                    "y": round(float(p[1]), 3), "yaw": round(float(tr["yaw"]), 3), "tilt": round(float(tr["tilt_deg"]), 1),
                                    "cmd": [round(v, 3) for v in r["cmd"]], "guard": r["guard"], "state": r["state"], "stopped": r["stopped"],
                                    "replans": r["replans"], "clear": round(c, 3), "boxes": run["live"], "goal": run["goal"], "path": r["path"],
                                    "armed": bool(ses.rt.sup.armed), "sent": [round(float(v), 3) for v in ses.rt.last_cmd]}) + "\n")
            if tr["fallen"]:
                run["outcome"] = "fell"
            elif not ses.rt.sup.armed:
                run["outcome"] = f"disarmed: fault={ses.rt.fault} hb={ses.heartbeat_errors[-1:]}"
            elif r["state"] == "SUCCEEDED" and not r["partial"]:
                run["outcome"] = "reached"
            elif r["stopped"] and not r["stopped"].startswith("waiting"):
                run["outcome"] = "stopped: " + r["stopped"]
            if run["outcome"] is not None:
                ses.teleop = (0.0, 0.0, 0.0)
        except Exception:  # noqa: BLE001 - reported by the main loop
            run["error"] = traceback.format_exc()

    bench.sim.every(0.05, control)

    for name in NAMES:
        start, goal, boxes, drop = ROUTES[name]
        for trial in range(args.n):
            for i in range(MAX_BOXES):
                bench.nav_boxes[i].set_world_pose(np.array([100.0 + 2 * i, 120.0, 0.5]))
            live = list(boxes)
            for i, b in enumerate(boxes):
                place(i, *b)
            for attempt in range(4):
                # no heartbeat during the reset, so its own ARM is refused: arming 1.6 s after the deploy starts drops the robot (c2g_sim)
                ses.external_heartbeat = True
                bench.sim.render_paused = False
                bench.reset(start)
                bench.sim.render_paused = bool(args.ghost_lidar)
                ses.external_heartbeat = False
                ses.mode, ses.teleop, ses.held = "teleop", (0.0, 0.0, 0.0), False
                ses.run(6.0)
                armed, why = ses.arm()
                ses.run(8.0)
                tr = bench.truth()
                ok = bool(armed and ses.rt.sup.armed and not tr["fallen"] and math.dist(tr["pos"][:2], start[:2]) < 0.6)
                if ok:
                    break
                print("NAV_START_RETRY", name, trial, attempt, armed, why, bool(tr["fallen"]), flush=True)
            nav.call({"op": "reset"})
            rec = {"route": name, "trial": trial, "start_attempts": attempt + 1}
            if not ok:
                rec["outcome"] = f"bad start: armed={bool(ses.rt.sup.armed)} fallen={bool(tr['fallen'])} {why}"
                rows.append(rec)
                print("NAV_TRIAL", json.dumps(rec), flush=True)
                continue
            run = {"phase": "map", "reply": None, "outcome": None, "low": math.inf, "walked": 0.0, "last": None, "live": live, "goal": goal,
                   "name": name, "trial": trial, "t0": bench.sim.t, "error": None}
            current[0] = run
            ses.run(3.0)                                         # stand and map
            ses.held = True
            reply, tr = message("goal", goal=goal)
            if not reply["ok"]:
                current[0] = None
                rec["outcome"] = "refused: " + reply["reason"]
                rows.append(rec)
                print("NAV_TRIAL", json.dumps(rec), flush=True)
                continue
            print("NAV_START", name, trial, round(bench.sim.t, 1), flush=True)
            run.update(phase="go", t0=bench.sim.t)
            dropped, wall0 = False, time.time()
            while run["outcome"] is None and run["error"] is None and bench.sim.t - run["t0"] < args.limit_s:
                ses.run(0.25)
                r, p = run["reply"], bench.truth()["pos"]
                if drop and not dropped and r and r["path"] and math.hypot(p[0] - start[0], p[1] - start[1]) > 0.8:
                    path = np.asarray(r["path"], float)
                    dense = np.vstack([a + (b - a) * np.linspace(0, 1, 50)[:, None] for a, b in zip(path[:-1], path[1:])])
                    far = [q for q in dense if 1.3 < math.hypot(q[0] - p[0], q[1] - p[1]) < 1.8 and math.dist(q, goal) > 0.9]
                    if far:
                        bench.box.set_world_pose(np.array([far[0][0], far[0][1], 0.45]))
                        live.append((float(far[0][0]), float(far[0][1]), 0.45, 0.45, 0.9))
                        dropped = True
            current[0] = None
            if run["error"]:
                raise RuntimeError(run["error"])
            r = run["reply"]
            outcome, low, walked, t0 = run["outcome"] or "timeout", run["low"], run["walked"], run["t0"]
            tr = bench.truth()
            rec.update(outcome=outcome, sim_s=round(bench.sim.t - t0, 1), wall_s=round(time.time() - wall0, 1), walked_m=round(walked, 2),
                       closest_m=round(low, 3), end_to_goal_m=round(math.dist(tr["pos"][:2], goal), 2), replans=r["replans"] if r else 0, dropped=dropped)
            ses.teleop, ses.held = (0.0, 0.0, 0.0), False
            ses.run(1.0)
            bench.box.set_world_pose(np.array([100.0, 100.0, 0.45]))
            rows.append(rec)
            trace.flush()
            print("NAV_TRIAL", json.dumps(rec), flush=True)
            out.write_text(json.dumps({"args": vars(args), "trials": rows}, indent=1, default=str))
    out.write_text(json.dumps({"args": vars(args), "trials": rows}, indent=1, default=str))
    print("MESSAGE_CHANGES", ses.ctrl.hold.changes, "of", ses.ctrl.hold.calls, flush=True)
    print("NAV_DONE", flush=True)


FAILED = False
try:
    main()
except Exception:
    print("NAV_TRACEBACK", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
