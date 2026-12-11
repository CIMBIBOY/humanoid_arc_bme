"""Run the ONBOARD pick-and-place skill (onboard/skills/pick_object.py, PickObjectSkill) in Isaac under the real SONIC deploy (physics only).

    python.sh scripts/isaac/pick_skill_sim.py --scene <scene> --deploy-dir <..> --deploy-ld <..> --case <CASES key>
        [--seed S] [--dist 0.40] --out r.json

The scene (house3) has no pickable objects, so this script adds SCRATCH objects in room r0 in front of the spawn pose before the physics starts:
CASES below (kind, size, mass): cylinders (cup, mug, bottle, can; the vocabulary's sizes) and boxes on a fixed 0.60 x 0.60 x 0.72 m table, or
on the floor (*_floor). Default stance: --grasp-style top -> the old demo's (0.42 m ahead, 0.18 m right); side -> the reach_sweep dock pose.
The robot stands (teleported, root held until `start` as in every bench) facing the object, pelvis --dist m from the object's near face along the
approach (+-2 cm / +-3 deg random from --seed). The skill gets the object's TRUE pose and size as ObjectSpec (no detector: a stand-in for perception).
Per 50 ms tick: DoorObservation (pose = truth + 5 mm / 3 mrad noise, measured joints, IMU roll/pitch) -> skill.step -> step.arm via
ctrl.set_upper_body (None -> release_upper_body); the base is always 0 (the skill does not walk).
STRICT success: skill status 'succeeded' AND the object was lifted >= 0.05 m above its start height during 'lift'/'place' (truth) AND it ends within
0.05 m (xy) of the place point (place_offset applied, here 0.10 m to the robot's left) resting (z within 0.02 m of its start height) AND no fall.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

# case: (kind, size, mass kg). cylinder size = (radius, height); box size = (length along the robot facing, width, height).
CASES = {
    "cup_table": ("cylinder", (0.035, 0.10), 0.30),
    "mug_table": ("cylinder", (0.040, 0.10), 0.35),      # config/vocabulary.yaml mug
    "bottle_table": ("cylinder", (0.033, 0.20), 0.50),   # vocabulary bottle (half full)
    "can_table": ("cylinder", (0.033, 0.12), 0.35),      # vocabulary can
    "box_table": ("box", (0.20, 0.25, 0.15), 0.50),
    "box_floor": ("box", (0.20, 0.25, 0.15), 0.50),
    "smallbox_table": ("box", (0.05, 0.05, 0.10), 0.10), # the old scripted demo's 5 x 5 x 10 cm box (robot-code 2026-11-26)
    "glasses_table": ("box", (0.14, 0.05, 0.03), 0.03),
    "glasses_floor": ("box", (0.14, 0.05, 0.03), 0.03),
}
ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--case", required=True, choices=tuple(CASES))
ap.add_argument("--grasp-style", choices=("side", "top"), default="side", help="PickConfig.grasp_style (robot-code 2026-11-26): top = the old scripted pick-and-place strategy")
ap.add_argument("--deploy-dir", required=True)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--dist", type=float, default=None, help="pelvis to the object's centre along the facing (m); default per case from the offline reach sweep: cup 0.275, box 0.30, floor 0.30")
ap.add_argument("--lateral", type=float, default=None, help="object offset to the robot's left (m, - = right); default cup/glasses -0.35 (right hand; the robot-side reach_sweep dock pose 0.275 ahead / 0.35 right), else 0")
ap.add_argument("--edge", type=float, default=0.11, help="object centre to the table's near edge (m)")
ap.add_argument("--seconds", type=float, default=90.0)
ap.add_argument("--pose-noise-m", type=float, default=0.005, help="white noise on the pose given to the skill (localizer stand-in), m; yaw noise = 0.6 x this in rad")
ap.add_argument("--controller", choices=("sonic", "standin", "wbc"), default=os.environ.get("HUMANOID_ARC_CONTROLLER", "sonic"), help="standin = isaac/standin.py (AGILE legs, arm targets straight to the motors, lockstep); wbc = isaac/wbc.py (NVIDIA Decoupled WBC, lockstep); default env HUMANOID_ARC_CONTROLLER or sonic")
ap.add_argument("--top-pocket", type=float, nargs=3, default=None, help="fixed top-grasp pocket (wrist frame, m); default: solved from the measured hand")
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("pick_skill_sim", lidar=False)

HOME = (1.262, 0.988)            # house3 spawn (room r0); the robot faces +y (yaw 90 deg), 1.5 m free ahead
TABLE = {"size": (0.60, 0.60, 0.76)}             # 0.76 m: the offline reach sweep (PickObjectSkill.start on SONIC default joints, yaw +-3 deg, +-2 cm) finds the cup reachable only at 0.275 m ahead, 0.25 m right, top 0.76 m


def main() -> dict:
    import dataclasses
    from types import SimpleNamespace

    import numpy as np

    from humanoid_arc_bme.isaac import g1_model
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.isaac.sonic import sonic_planner_controller_class
    from humanoid_arc_bme.onboard.geometry import quat_to_matrix
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
    from humanoid_arc_bme.onboard.skills.door import DoorObservation
    from humanoid_arc_bme.onboard.skills.pick_object import ObjectSpec, PickConfig, PickObjectSkill, warm_pockets

    rng = np.random.default_rng(args.seed)
    yaw = math.pi / 2 + math.radians(float(rng.uniform(-3, 3)))
    face = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-face[1], face[0]])
    pelvis_xy = np.array(HOME) + rng.uniform(-0.02, 0.02, 2)
    on_table = args.case.endswith("_table")
    if args.grasp_style == "top":           # the old demo's stance: object 0.42 m ahead, 0.18 m to the right (the top grasp's reach)
        dist0, lat0 = 0.42, -0.18
    else:                                   # the side grasp: the robot-side reach_sweep dock pose
        dist0, lat0 = (0.275, -0.35) if CASES[args.case][0] == "cylinder" or args.case == "glasses_table" else (0.30, 0.0)
    dist = args.dist if args.dist is not None else dist0
    lat = args.lateral if args.lateral is not None else lat0
    obj_xy = pelvis_xy + face * dist + left * lat
    kind, size, mass = CASES[args.case]
    h = size[1] if kind == "cylinder" else size[2]
    base_z = TABLE["size"][2] if on_table else 0.0
    obj_c = np.array([obj_xy[0], obj_xy[1], base_z + h / 2 + 0.002])
    table_c = np.array([*(obj_xy + face * (TABLE["size"][1] / 2 - args.edge) - left * lat), TABLE["size"][2] / 2])
    res = {"args": vars(args), "case": args.case, "dist": dist, "lateral": lat, "object": {"kind": kind, "size": size, "center": obj_c.tolist()}, "log": [], "phases": []}
    made = {}

    # WBC agent: under WBC the table 0.165 m ahead of the pelvis at the start made the release transient step back 0.5-0.85 m (wbc_diag1/5/6 vs
    # diag4 without it); both are re-placed relative to the settled robot after the start anyway, so park them far away until then (WBC only)
    park = np.array([50.0, 50.0, 0.0]) if args.controller == "wbc" else np.zeros(3)
    def hook(b):
        from isaacsim.core.api.objects import DynamicCuboid, DynamicCylinder
        from humanoid_arc_bme.isaac.bodies import TensorBody, kinematic_table
        if on_table:
            made["table"] = kinematic_table("/World/ScratchTable", table_c + park, TABLE["size"], (0.55, 0.4, 0.3))
        q = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        if kind == "cylinder":
            made["obj"] = TensorBody(DynamicCylinder("/World/ScratchObj", position=obj_c + park, radius=size[0], height=size[1], mass=mass, color=np.array([0.9, 0.9, 0.95])))
        else:
            # ObjectSpec box: size_m = (length along yaw = the robot facing, width across, height) = local x, y, z of the cube
            made["obj"] = TensorBody(DynamicCuboid("/World/ScratchObj", position=obj_c + park, orientation=q, scale=np.array([size[0], size[1], size[2]]),
                                        mass=mass, color=np.array([0.8, 0.6, 0.2])))

    # the robot solves its grasp pockets at start-up (pick_object.warm_pockets), never inside a control tick: do it here before SONIC boots
    # (a solve inside a tick stalled the realtime loop for seconds while the deploy kept running)
    warm_pockets([ObjectSpec(kind, (0.0, 0.0, 0.0), radius_m=size[0] if kind == "cylinder" else 0.0, height_m=size[1] if kind == "cylinder" else 0.0,
                             size_m=tuple(map(float, size)) if kind == "box" else (0.0, 0.0, 0.0))]).join()
    run_dir = str(Path(args.out).with_suffix("")) + ".run"                # per run: parallel runs must not share the deploy log
    bench = Bench(args.scene, run_dir, realtime=True, controller=args.controller, role="physics", deploy_dir=args.deploy_dir,
                  deploy_ld=args.deploy_ld, defer_boot=True, setup_hook=hook)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    art = robot.art
    art.set_world_poses(np.array([[pelvis_xy[0], pelvis_xy[1], g1_model.ROOT_HEIGHT]]), np.array([[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]]))
    art.set_velocities(np.zeros((1, 6)))
    res["boot"] = deploy.boot() if hasattr(deploy, "boot") else "stand-in (no boot)"
    limits = load_limits(DEFAULT_LIMITS)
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
    ctrl.on_arm(sim.t, None)
    for _ in range(round(4.0 / dt)):
        ctrl.step(sim.t, dt, measured(), (0.0, 0.0, 0.0))
        sim.advance(dt)

    # the hold release makes a start transient (0-0.3 m, sometimes more): put the table and the object where they were meant to be RELATIVE TO THE
    # ROBOT AS IT NOW STANDS (truth pose after the settle), as an operator would place the robot in front of the object
    tr0 = robot.truth()
    yaw_now = float(tr0["yaw"])
    face = np.array([math.cos(yaw_now), math.sin(yaw_now)])
    left = np.array([-face[1], face[0]])
    pxy = np.array(tr0["pos"][:2])
    obj_xy = pxy + face * dist + left * lat
    obj_c = np.array([obj_xy[0], obj_xy[1], base_z + h / 2 + 0.002])
    table_c = np.array([*(obj_xy + face * (TABLE["size"][1] / 2 - args.edge) - left * lat), TABLE["size"][2] / 2])
    qy = np.array([math.cos(yaw_now / 2), 0.0, 0.0, math.sin(yaw_now / 2)])
    if "table" in made:
        made["table"].set_world_pose(table_c, qy)
    # free-fall check of the object-pose read (isaac/bodies.py): drop it 0.25 m onto the table; the read must change, or every score below is void
    made["obj"].set_world_pose(obj_c + np.array([0.0, 0.0, 0.25]), qy if kind == "box" else None)
    made["obj"].set_linear_velocity(np.zeros(3))
    z_hi = float(made["obj"].get_world_pose()[0][2])
    for _ in range(round(0.15 / dt)):
        ctrl.step(sim.t, dt, measured(), (0.0, 0.0, 0.0))
        sim.advance(dt)
    z_fall = float(made["obj"].get_world_pose()[0][2])
    res["pose_read_check"] = {"z_set": round(z_hi, 3), "z_after_0.15s": round(z_fall, 3), "ok": bool(z_hi - z_fall > 0.05)}
    assert res["pose_read_check"]["ok"], f"object pose read does not follow physics: {res['pose_read_check']}"
    made["obj"].set_world_pose(obj_c, qy if kind == "box" else None)
    made["obj"].set_linear_velocity(np.zeros(3))
    yaw = yaw_now
    res["placement_trace"] = []
    for k_ in range(round(1.0 / dt)):
        ctrl.step(sim.t, dt, measured(), (0.0, 0.0, 0.0))
        sim.advance(dt)
        if k_ % 4 == 0:
            res["placement_trace"].append({"t": round(sim.t, 2), "obj": np.asarray(made["obj"].get_world_pose()[0]).round(3).tolist(),
                                           "table": None if "table" not in made else np.asarray(made["table"].get_world_pose()[0]).round(3).tolist(), "table_target": table_c.round(3).tolist()})
    res["start_shift_m"] = round(float(np.linalg.norm(pxy - pelvis_xy)), 3)
    res["object"]["center"] = obj_c.tolist()

    def obs():
        tr = robot.truth()
        w, x, y, z = tr["quat"]
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        n = rng.normal(0.0, args.pose_noise_m, 2)
        m = measured()
        return DoorObservation(sim.t, (tr["pos"][0] + n[0], tr["pos"][1] + n[1], tr["yaw"] + float(rng.normal(0.0, 0.6 * args.pose_noise_m))), dict(zip(m.joint_names, m.joint_pos)), roll, pitch)

    place_off = (float(left[0] * 0.10), float(left[1] * 0.10), 0.0)
    cfg = dataclasses.replace(PickConfig(), place_offset=place_off, grasp_style=args.grasp_style, plan_in_thread=True,   # as the robot (executor)
                              waist_pitch_tracked=args.controller != "sonic",          # SONIC holds the waist pitch itself
                              top_pocket=None if args.top_pocket is None else tuple(args.top_pocket))
    if args.controller in ("standin", "wbc"):                             # the stand-in / WBC stand lower than SONIC: use the MEASURED pelvis height
        cfg = dataclasses.replace(cfg, pelvis_height_m=float(robot.truth()["pos"][2]))
    res["pelvis_height_used"] = cfg.pelvis_height_m
    box_yaw = yaw if kind == "box" else 0.0
    spec = ObjectSpec(kind, tuple(map(float, obj_c)), radius_m=size[0] if kind == "cylinder" else 0.0, height_m=size[1] if kind == "cylinder" else 0.0,
                      size_m=tuple(map(float, size)) if kind == "box" else (0.0, 0.0, 0.0), yaw_rad=box_yaw)
    skill = PickObjectSkill(spec, cfg, limits)

    def obj_pos():
        return np.asarray(made["obj"].get_world_pose()[0], float)

    p_obj0 = obj_pos()
    res["object_start_truth"] = p_obj0.round(3).tolist()
    st = skill.start(sim.t, obs())
    lift_max, tilt_max, fell, last_phase = -9.0, 0.0, False, None
    waist_trace = []
    close_truth = []
    t_end = sim.t + args.seconds
    while sim.t < t_end and st.status == "running":
        st = skill.step(sim.t, obs())
        if st.arm is not None:
            ctrl.set_upper_body(list(st.arm.body), list(st.arm.left), list(st.arm.right))
        else:
            ctrl.release_upper_body()
        ctrl.step(sim.t, dt, measured(), (0.0, 0.0, 0.0))
        sim.advance(dt)
        po = obj_pos()
        if st.phase in ("lift", "place"):
            lift_max = max(lift_max, float(po[2] - p_obj0[2]))
        tr = robot.truth()
        tilt_max = max(tilt_max, tr["tilt_deg"])
        fell = fell or tr["fallen"]
        if st.phase != last_phase:
            res["phases"].append({"t": round(sim.t, 2), "phase": st.phase, "reason": st.reason})
            last_phase = st.phase
        if st.phase == "close" and len(close_truth) < 40 and int(round(sim.t / dt)) % 2 == 0:   # R21(2): TRUE hand links vs the object during the close
            trs = np.asarray(art._physics_view.get_link_transforms())[0]
            bn = list(art.body_names)
            c_, s_ = math.cos(-tr["yaw"]), math.sin(-tr["yaw"])
            def rel(pw):                                                  # world -> robot-heading frame (x forward, y left), relative to the object
                dxy = np.asarray(pw[:2], float) - po[:2]
                return [round(float(c_ * dxy[0] - s_ * dxy[1]), 3), round(float(s_ * dxy[0] + c_ * dxy[1]), 3), round(float(pw[2] - po[2]), 3)]
            try:
                links = [n for n in bn if n.startswith("right_hand") or n == "right_wrist_yaw_link"]
                wi = bn.index("right_wrist_yaw_link")
                Rw = quat_to_matrix((trs[wi][6], trs[wi][3], trs[wi][4], trs[wi][5]))
                obj_in_wrist = (Rw.T @ (po - trs[wi][:3])).round(4).tolist()      # object centre in the wrist frame (compare with the skill's pocket)
                close_truth.append({"t": round(sim.t, 2), "obj_in_wrist": obj_in_wrist, **{n: rel(trs[bn.index(n)][:3]) for n in links}})
            except Exception as e:  # noqa: BLE001 - diagnostics only
                close_truth.append({"t": round(sim.t, 2), "error": repr(e)})
        if st.phase in ("ready", "pregrasp", "approach", "close") and int(round(sim.t / dt)) % 5 == 0:   # R21(3): waist lean vs pelvis tilt
            mj = measured()
            jd = dict(zip(mj.joint_names, mj.joint_pos))
            waist_trace.append({"t": round(sim.t, 2), "phase": st.phase, "tilt": round(tr["tilt_deg"], 2),
                                **{k: round(float(jd.get(k + "_joint", float("nan"))), 3) for k in ("waist_yaw", "waist_roll", "waist_pitch")},
                                "cmd_waist": None if st.arm is None else [round(float(v), 3) for v in st.arm.body[:3]]})   # commanded (yaw, roll, pitch)
        if int(round(sim.t / dt)) % 10 == 0:
            res["log"].append({"t": round(sim.t, 2), "phase": st.phase, "obj": po.round(3).tolist(), "tilt": round(tr["tilt_deg"], 1), "info": {k: v for k, v in (st.info or {}).items() if isinstance(v, (int, float, str))}})
    for _ in range(round(1.5 / dt)):                                     # let the object settle
        ctrl.step(sim.t, dt, measured(), (0.0, 0.0, 0.0))
        sim.advance(dt)
    p_end = obj_pos()
    target = p_obj0[:2] + np.array(place_off[:2])
    place_err = float(np.linalg.norm(p_end[:2] - target))
    resting = abs(float(p_end[2] - p_obj0[2])) < 0.02
    res.update({"status": st.status, "reason": st.reason, "final_phase": st.phase, "skill_log": skill.log[-20:], "skill_events": [e for e in skill.log if "close_fingers" in e or "retry" in e or "abort" in e or "failed" in e], "waist_trace": waist_trace, "close_truth_rel_object": close_truth, "lift_max_m": round(lift_max, 3),
                "object_end_truth": p_end.round(3).tolist(), "place_error_m": round(place_err, 3), "resting": resting, "max_tilt_deg": round(tilt_max, 1),
                "fell": fell, "object_moved_m": round(float(np.linalg.norm(p_end - p_obj0)), 3)})
    res["success_strict"] = bool(st.status == "succeeded" and lift_max >= 0.05 and place_err <= 0.05 and resting and not fell)
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("PICK_DONE", json.dumps({k: v for k, v in r.items() if k not in ("log", "skill_log", "args", "phases")}, default=str), flush=True)
except Exception:
    print("PICK_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
