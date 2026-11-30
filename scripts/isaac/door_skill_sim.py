"""Run the ONBOARD door skill (onboard/skills/door.py, DoorSkill) in Isaac under the real SONIC deploy (physics only), per the robot-code
engineer's request (requests_for_sim.md). Thin driver: everything the skill sees is robot-style (pose = truth + noise as the stand-in localizer,
measured joints, IMU roll/pitch); the truth is used only for scoring.

    python.sh scripts/isaac/door_skill_sim.py --scene <scene> --deploy-dir <..> --deploy-ld <..> --grasp grasp_0 --out r.json
        [--handle-json H.json] [--vary --seed S] [--start-dist 1.1] [--base-gate tangent|normal] [--arm-lead-push 0.05]
        [--rear-box 0.6]      # a 45 cm box this far behind the start pose, on the pull path: does anything stop the robot?
        [--front-box 0.5]     # an unknown box between the start pose and the door: does anything stop the robot?

Per 50 ms tick: DoorObservation(stamp, (x, y, yaw), joints, roll, pitch) -> skill.step -> step.arm via ctrl.set_upper_body (None ->
release_upper_body) and step.base via ctrl.step, as door_plan.py does. Limits: config/g1_limits.yaml with base_vel_max (0.5, 0.5, 0.5);
allow_reverse=True for pull (the request). The task (door width 0.994, backset 0.148, handle height 1.0 + dz, hinge side right for grasp_0 /
left for grasp_1, mode pull/push) is what an operator would measure at THIS door: given here, not read from the physics.
Scored: true door angle (max, and at the end), held-through angle (strict grasp as door_plan), the skill's estimated angle vs truth (max |error|),
status/reason/phase log, min distance pelvis -> latch jamb post, tilt, falls, box contact.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--door", default="obj_001")
ap.add_argument("--grasp", default="grasp_0")
ap.add_argument("--handle-json", default="")
ap.add_argument("--deploy-dir", required=True)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--vary", action="store_true")
ap.add_argument("--start-dist", type=float, default=1.1, help="start pose: this far from the handle along the door normal, facing the door")
ap.add_argument("--start-lateral", type=float, default=0.0)
ap.add_argument("--base-gate", choices=("tangent", "normal"), default=None)
ap.add_argument("--arm-lead-push", type=float, default=None)
ap.add_argument("--rear-box", type=float, default=0.0)
ap.add_argument("--front-box", type=float, default=0.0)
ap.add_argument("--seconds", type=float, default=150.0)
ap.add_argument("--record", default="")
ap.add_argument("--pose-noise-m", type=float, default=0.005, help="white noise on the pose given to the skill (localizer stand-in), m; yaw noise = 0.6 x this in rad")
ap.add_argument("--controller", choices=("sonic", "standin", "wbc"), default=os.environ.get("HUMANOID_ARC_CONTROLLER", "sonic"), help="standin = isaac/standin.py (AGILE legs, arm targets straight to the motors, lockstep); wbc = isaac/wbc.py (NVIDIA Decoupled WBC, lockstep); default env HUMANOID_ARC_CONTROLLER or sonic")
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("door_skill_sim", lidar=False)


def main() -> dict:
    from types import SimpleNamespace

    import numpy as np

    from humanoid_arc_bme.isaac import g1_model
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.isaac.sonic import sonic_planner_controller_class
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS
    from humanoid_arc_bme.onboard.geometry import quat_to_matrix
    from humanoid_arc_bme.onboard.manipulation import grasp_search as GS
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
    from humanoid_arc_bme.onboard.skills.door import DoorObservation, DoorSkill, load_door_skill_config
    from humanoid_arc_bme.onboard.skills.door_task import DoorTask
    import door_vary as DV

    rng = np.random.default_rng(args.seed)
    var = DV.sample_variation(rng) if args.vary else {"mass_scale": 1.0, "friction_scale": 1.0, "damping_scale": 1.0, "handle_dz": 0.0}
    res = {"args": vars(args), "variation": var, "log": [], "phases": []}
    applied = {}

    def hook(b):
        import omni.usd
        o_ = b._door_objects()[args.door]
        applied.update(DV.apply_door_variation(omni.usd.get_context().get_stage(), f"/World/Scene{o_['prim_path'][len('/World'):]}/asset", var))

    bench = Bench(args.scene, "/tmp/door_skill_run", realtime=True, controller=args.controller, role="physics", deploy_dir=args.deploy_dir,
                  deploy_ld=args.deploy_ld, defer_boot=True, setup_hook=hook)
    res["variation"]["applied_usd"] = applied
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    art = robot.art
    obj = bench._door_objects()[args.door]
    aff = next(a for a in obj["affordances"] if a["name"] == args.grasp)
    zone = next(z for z in obj["approach_zones"] if z["affordance"] == args.grasp)
    truth_bar = np.array(aff["pose_world"][:3], float) + np.array([0.0, 0.0, var["handle_dz"]])
    normal = -np.array([math.cos(float(zone["facing_yaw"])), math.sin(float(zone["facing_yaw"])), 0.0])
    if args.handle_json:
        h = json.loads(Path(args.handle_json).read_text())
        handle = SimpleNamespace(center=np.array(h["center"], float), axis=np.array(h.get("axis", (0, 0, 1)), float), plane_normal=np.array(h["normal"], float),
                                 standoff_m=float(h.get("standoff_m", 0.04)), kind=h.get("kind", "bar"), orientation=h.get("orientation", "vertical"),
                                 length_m=float(h.get("length_m", 0.12)))
        res["handle_source"] = f"detector {args.handle_json}"
    else:
        handle = SimpleNamespace(center=truth_bar.copy(), axis=np.array([0.0, 0.0, 1.0]), plane_normal=normal.copy(), standoff_m=0.041, kind="bar",
                                 orientation="vertical", length_m=0.12)
        res["handle_source"] = "scene affordance (SIM TRUTH)"
    push = args.grasp == "grasp_1"
    task = DoorTask(mode="push" if push else "pull", hinge_side="left" if push else "right", door_width_m=0.994, handle_backset_m=0.148,
                    handle_height_m=1.0 + var["handle_dz"], name="house3_obj_001")
    cfg = load_door_skill_config(ROOT / "config" / "door_skill.yaml")
    over = {"allow_reverse": not push}
    if args.base_gate:
        over["base_gate"] = args.base_gate
    if args.arm_lead_push is not None:
        over["arm_lead_rad_push"] = args.arm_lead_push
    cfg = dataclasses.replace(cfg, **over)
    limits = load_limits(DEFAULT_LIMITS)
    dlim = dataclasses.replace(limits, base_vel_max=(0.5, 0.5, 0.5))
    skill = DoorSkill(task, cfg, dlim)
    res["config"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(cfg).items()}

    # start pose: in front of the handle, facing the door
    face = -normal
    start = truth_bar[:2] + normal[:2] * args.start_dist + np.array([-face[1], face[0]]) * args.start_lateral
    yaw0 = math.atan2(face[1], face[0])
    bench.apply_door(args.door, 0.0)
    art.set_world_poses(np.array([[start[0], start[1], g1_model.ROOT_HEIGHT]]), np.array([[math.cos(yaw0 / 2), 0, 0, math.sin(yaw0 / 2)]]))
    art.set_velocities(np.zeros((1, 6)))
    box_xy = None
    if args.rear_box > 0:
        box_xy = start + normal[:2] * args.rear_box                        # behind the robot (the pull path backs up along +normal)
    elif args.front_box > 0:
        box_xy = start - normal[:2] * args.front_box
    if box_xy is not None:
        bench.box.set_world_pose(np.array([box_xy[0], box_xy[1], 0.45]))
        bench.box.set_linear_velocity(np.zeros(3))
    res["start"] = [float(start[0]), float(start[1]), yaw0]
    res["box_xy"] = None if box_xy is None else box_xy.tolist()
    res["boot"] = deploy.boot() if hasattr(deploy, "boot") else "stand-in (no boot)"
    names = MOTOR_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS

    def measured():
        q = art.get_joint_positions()[0]
        pos = np.concatenate([q[robot.i_motor], q[robot.i_hand[0]], q[robot.i_hand[1]]])
        return SimpleNamespace(joint_names=names, joint_pos=tuple(map(float, pos)))

    class Tx:
        def send(self, msg):
            deploy.on_message(msg, sim.t)

        def close(self):
            pass

    from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController
    ctrl = (sonic_planner_controller_class() if args.controller == "sonic" else GrootPlannerController)(Tx(), enabled=True, threaded=False, clock=lambda: sim.t, limits=limits, start_control=True,
        **({} if args.controller == "sonic" else {"upper_body_order": "ours"}))   # stand-in / WBC take STACK order (robot-code 13:57: class default is now "sonic")
    dt = 0.05
    rec = []
    if args.record:
        sim.every(0.05, lambda _s: rec.append(np.concatenate([[sim.t], np.asarray(art.get_world_poses()[0][0], float), np.asarray(art.get_world_poses()[1][0], float),
                                                             np.asarray(art.get_joint_positions()[0], float), [float(np.asarray(bench._doors[args.door].get_joint_positions())[0][0])]])))
    ctrl.on_arm(sim.t, None)
    for _ in range(round(4.0 / dt)):
        ctrl.step(sim.t, dt, measured(), (0.0, 0.0, 0.0))
        sim.advance(dt)

    if args.controller in ("standin", "wbc"):                             # the stand-in / WBC stand lower than SONIC: use the MEASURED pelvis height
        cfg = dataclasses.replace(cfg, pelvis_height_m=float(robot.truth()["pos"][2]))
        skill = DoorSkill(task, cfg, dlim)
        res["pelvis_height_used"] = cfg.pelvis_height_m

    def obs():
        tr = robot.truth()
        w, x, y, z = tr["quat"]
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        n = rng.normal(0.0, args.pose_noise_m, 2)
        m = measured()
        return DoorObservation(sim.t, (tr["pos"][0] + n[0], tr["pos"][1] + n[1], tr["yaw"] + float(rng.normal(0.0, 0.6 * args.pose_noise_m))), dict(zip(m.joint_names, m.joint_pos)), roll, pitch)

    hinge_true = np.array([1.798, 2.43])
    widx = list(art.body_names).index("right_wrist_yaw_link")

    def door_true():
        return float(np.asarray(bench._doors[args.door].get_joint_positions())[0][0])

    def strict_held(th):
        c_, s_ = math.cos(th), math.sin(th)
        bar = np.append(hinge_true + np.array([[c_, -s_], [s_, c_]]) @ (truth_bar[:2] - hinge_true), truth_bar[2])
        trs = np.asarray(art._physics_view.get_link_transforms())[0]
        rw = quat_to_matrix((trs[widx][6], trs[widx][3], trs[widx][4], trs[widx][5]))
        off = rw.T @ (bar - trs[widx][:3]) - GS.POCKET_IN_WRIST
        ax = rw.T @ np.array([0.0, 0.0, 1.0])
        al = float(off @ ax)
        strict_held.last = (round(100 * float(np.linalg.norm(off - al * ax)), 2), round(100 * al, 2))   # (across, along) cm, truth
        return float(np.linalg.norm(off - al * ax)) < 0.02 and abs(al) < 0.045

    import time as _time
    st = skill.start(sim.t, obs(), handle)
    wall0, sim0 = _time.perf_counter(), sim.t
    drift_log = []                                                       # per tick: wall-clock minus sim-time drift (s) and the skill.step cost (ms)
    t_end = sim.t + args.seconds
    door_max, held_through, broken, est_err_max, jamb_min, tilt_max, fell = 0.0, 0.0, False, 0.0, math.inf, 0.0, False
    last_phase = None
    walk_trace = []
    bar_offsets = []
    box_moved = 0.0
    p_box0 = None if box_xy is None else np.asarray(bench.box.get_world_pose()[0], float)
    min_box_gap = math.inf
    while sim.t < t_end and st.status == "running":
        o = obs()
        _a = _time.perf_counter()
        st = skill.step(sim.t, o)
        step_ms = (_time.perf_counter() - _a) * 1e3
        drift = (_time.perf_counter() - wall0) - (sim.t - sim0)
        if st.phase in ("plan", "walk"):
            drift_log.append({"t": round(sim.t, 2), "phase": st.phase, "drift_s": round(drift, 4), "step_ms": round(step_ms, 2)})
        if st.arm is not None:
            ctrl.set_upper_body(list(st.arm.body), list(st.arm.left), list(st.arm.right))
        else:
            ctrl.release_upper_body()
        ctrl.step(sim.t, dt, measured(), tuple(float(v) for v in st.base))
        sim.advance(dt)
        th = door_true()
        door_max = max(door_max, th)
        if st.phase in ("open", "close", "release") or th > math.radians(2):
            hs = strict_held(th)
            if math.degrees(th) >= 21.0 and int(round(sim.t / dt)) % 5 == 0:     # R21(4): bar-to-pocket offsets once the door is past 21 deg
                bar_offsets.append({"t": round(sim.t, 2), "phase": st.phase, "door_deg": round(math.degrees(th), 1), "across_cm": strict_held.last[0], "along_cm": strict_held.last[1], "strict": hs})
            if hs and not broken and st.phase == "open":
                held_through = max(held_through, math.degrees(th))
            elif not hs and math.degrees(th) > 2.0 and st.phase == "open":
                broken = True
        try:
            est = skill.estimate_angle(o)
            est_deg = math.degrees(float(est[0])) if isinstance(est, tuple) else math.degrees(float(est))
            if st.phase == "open":
                est_err_max = max(est_err_max, abs(est_deg - math.degrees(th)))
        except Exception:  # noqa: BLE001
            est_deg = None
        tr = robot.truth()
        tilt_max = max(tilt_max, tr["tilt_deg"])
        fell = fell or tr["fallen"]
        p = tr["pos"]
        lx = (0.76, 0.80) if True else None
        jamb_min = min(jamb_min, math.hypot(max(lx[0] - p[0], 0.0, p[0] - lx[1]), max(2.43 - p[1], 0.0, p[1] - 2.57)))
        if box_xy is not None:
            bp = np.asarray(bench.box.get_world_pose()[0], float)
            box_moved = max(box_moved, float(np.linalg.norm(bp[:2] - p_box0[:2])))
            min_box_gap = min(min_box_gap, math.dist(p[:2], bp[:2]) - 0.225 - 0.25)
        if st.phase == "walk" and len(walk_trace) < 80:                 # dense trace of the walk start (every 50 ms tick)
            walk_trace.append({"t": round(sim.t, 2), "base": [round(float(v), 3) for v in st.base], "tilt": round(tr["tilt_deg"], 1), "drift_s": round(drift, 4), "step_ms": round(step_ms, 2),
                               "ramp": (st.info or {}).get("ramp"), "xy": [round(p[0], 3), round(p[1], 3)]})
        if st.phase != last_phase:
            res["phases"].append({"t": round(sim.t, 2), "phase": st.phase, "reason": st.reason})
            last_phase = st.phase
        if int(round(sim.t / dt)) % 10 == 0:
            res["log"].append({"t": round(sim.t, 2), "phase": st.phase, "door_deg": round(math.degrees(th), 1), "est_deg": None if est_deg is None else round(est_deg, 1),
                               "base": [round(float(v), 2) for v in st.base], "xy": [round(p[0], 3), round(p[1], 3)], "tilt": round(tr["tilt_deg"], 1)})
    res.update({"status": st.status, "reason": st.reason, "final_phase": st.phase, "skill_log": skill.log[-30:], "skill_events": [e for e in skill.log if any(k in e for k in ("close_fingers", "retry", "abort", "failed", "succeeded"))], "bar_offsets_after21": bar_offsets, "door_max_deg": round(math.degrees(door_max), 1),
                "final_door_deg": round(math.degrees(door_true()), 1), "held_through_deg": round(held_through, 1), "est_err_max_deg": round(est_err_max, 1),
                "latch_jamb_min_m": round(jamb_min, 3), "max_tilt_deg": round(tilt_max, 1), "fell": fell, "box_moved_m": round(box_moved, 3),
                "box_min_gap_m": None if box_xy is None else round(min_box_gap, 3), "walk_trace": walk_trace,
                "drift": {ph: {"n": len(L), "step_ms_max": max(x["step_ms"] for x in L), "step_ms_median": sorted(x["step_ms"] for x in L)[len(L) // 2],
                               "drift_s_first": L[0]["drift_s"], "drift_s_last": L[-1]["drift_s"], "drift_s_max": max(x["drift_s"] for x in L)}
                          for ph in ("plan", "walk") if (L := [x for x in drift_log if x["phase"] == ph])}})
    res["success_80_strict"] = bool(held_through >= 80.0 and not fell)
    if args.record:
        np.save(args.record, np.array(rec))
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("DOOR_SKILL_DONE", json.dumps({k: v for k, v in r.items() if k not in ("log", "skill_log", "config", "args", "phases")}, default=str), flush=True)
except Exception:
    print("DOOR_SKILL_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
