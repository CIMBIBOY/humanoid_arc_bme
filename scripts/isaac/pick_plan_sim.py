"""[pick_plan_sim.py = pick_skill_sim.py + trial modes; setup code copied, loop and metrics new. NOT RUN YET]

Run the ONBOARD pick-and-place skill (onboard/skills/pick_object.py, PickObjectSkill) in Isaac under the real SONIC deploy (physics only).

    python.sh scripts/isaac/pick_skill_sim.py --scene <scene> --deploy-dir <..> --deploy-ld <..> --case cup_table|box_table|box_floor|glasses_floor
        [--seed S] [--dist 0.40] --out r.json

The scene (house3) has no pickable objects, so this script adds SCRATCH objects in room r0 in front of the spawn pose before the physics starts:
  cup_table      a 0.30 kg cylinder r 0.035 m h 0.10 m on a fixed 0.60 x 0.60 x 0.72 m table
  box_table      a 0.50 kg box 0.20 x 0.25 x 0.15 m (width 0.25 across the robot) on the same table (two-hand squeeze)
  box_floor      the same box on the floor
  glasses_floor  a 0.03 kg thin box 0.14 x 0.05 x 0.03 m on the floor (glasses-sized; the skill supports cylinders and 0.15-0.40 m wide boxes only)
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

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--case", required=True, choices=("cup_table", "box_table", "box_floor", "glasses_floor", "glasses_table", "smallbox_table"))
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
ap.add_argument("--mode", choices=("sweep", "pickplace", "carry"), required=True, help="sweep = audit step 1 (fixed base, lift held --hold-s), pickplace = step 2 (strict), carry = step 3 (--carry-s standing carry, then place)")
ap.add_argument("--fixed-base", action="store_true", help="hold the pelvis at its pose after the settle (zero root velocity every tick): physics of the grasp only, step 1 default in the launcher")
ap.add_argument("--hold-s", type=float, default=5.0, help="sweep: the object must stay lifted this long (s) after the lift")
ap.add_argument("--carry-s", type=float, default=20.0, help="carry: standing carry duration (s) before the place")
ap.add_argument("--no-place", action="store_true", help="carry / sweep: do not place at the end (release is not exercised)")
ap.add_argument("--pocket-dx-per-r", type=float, default=None, help="PickConfig.cyl_pocket_dx_per_r (default: the config value)")
ap.add_argument("--pocket-ky", type=float, default=None, help="PickConfig.cyl_pocket_ky (default: the config value)")
ap.add_argument("--pocket-dx-add-m", type=float, default=0.0, help="extra palm-to-object offset ALONG the fingers (m): audit step 1 'cup palm +4 cm' = 0.04; added as dx_add / radius to dx_per_r")
ap.add_argument("--pocket-label", default="", help="free text copied to the result (which pocket of the sweep this is)")
ap.add_argument("--carry-overdrive", type=float, default=None, help="PickConfig.carry_overdrive (hand command cap above the measured closure during the carry, 1.0 = off)")
ap.add_argument("--hold-overdrive", type=float, default=None, help="PickConfig.hold_overdrive (cap after STOP / failure while holding)")
ap.add_argument("--stop-at", default=None, help="inject an operator STOP when this skill phase is entered (audit step 5, e.g. carry): the trial then records the stand-hold")
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("pick_plan_sim", lidar=False)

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
    from humanoid_arc_bme.onboard.skills.pick_object import ObjectSpec, PickConfig, PickObjectSkill

    rng = np.random.default_rng(args.seed)
    yaw = math.pi / 2 + math.radians(float(rng.uniform(-3, 3)))
    face = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-face[1], face[0]])
    pelvis_xy = np.array(HOME) + rng.uniform(-0.02, 0.02, 2)
    on_table = args.case.endswith("_table")
    dist = args.dist if args.dist is not None else (0.275 if args.case in ("cup_table", "glasses_table") else 0.30)
    lat = args.lateral if args.lateral is not None else (-0.35 if args.case in ("cup_table", "glasses_table") else 0.0)
    obj_xy = pelvis_xy + face * dist + left * lat
    if args.case == "cup_table":
        kind, size = "cylinder", (0.035, 0.10)
    elif args.case in ("box_table", "box_floor"):
        kind, size = "box", (0.20, 0.25, 0.15)
    elif args.case == "smallbox_table":                                   # the old scripted demo's 5 x 5 x 10 cm box (robot-code 2026-11-26)
        kind, size = "box", (0.05, 0.05, 0.10)
    else:
        kind, size = "box", (0.14, 0.05, 0.03)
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
            made["obj"] = TensorBody(DynamicCylinder("/World/ScratchObj", position=obj_c + park, radius=size[0], height=size[1], mass=0.30, color=np.array([0.9, 0.9, 0.95])))
        else:
            # ObjectSpec box: size_m = (length along yaw = the robot facing, width across, height) = local x, y, z of the cube
            made["obj"] = TensorBody(DynamicCuboid("/World/ScratchObj", position=obj_c + park, orientation=q, scale=np.array([size[0], size[1], size[2]]),
                                        mass=0.03 if args.case.startswith("glasses") else (0.10 if args.case == "smallbox_table" else 0.50), color=np.array([0.8, 0.6, 0.2])))

    bench = Bench(args.scene, "/tmp/pick_plan_run", realtime=True, controller=args.controller, role="physics", deploy_dir=args.deploy_dir,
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

    def obs(stop=False):
        tr = robot.truth()
        w, x, y, z = tr["quat"]
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        n = rng.normal(0.0, args.pose_noise_m, 2)
        m = measured()
        return DoorObservation(sim.t, (tr["pos"][0] + n[0], tr["pos"][1] + n[1], tr["yaw"] + float(rng.normal(0.0, 0.6 * args.pose_noise_m))), dict(zip(m.joint_names, m.joint_pos)), roll, pitch, stop)

    place_off = (float(left[0] * 0.10), float(left[1] * 0.10), 0.0)
    cfg = dataclasses.replace(PickConfig(), place_offset=place_off, grasp_style=args.grasp_style, carry=(args.mode != "pickplace"))
    pk = {}
    if args.pocket_dx_per_r is not None or args.pocket_dx_add_m:
        base_dx = args.pocket_dx_per_r if args.pocket_dx_per_r is not None else cfg.cyl_pocket_dx_per_r
        pk["cyl_pocket_dx_per_r"] = base_dx + (args.pocket_dx_add_m / size[0] if kind == "cylinder" else 0.0)
    if args.pocket_ky is not None:
        pk["cyl_pocket_ky"] = args.pocket_ky
    if args.carry_overdrive is not None:
        pk["carry_overdrive"] = args.carry_overdrive
    if args.hold_overdrive is not None:
        pk["hold_overdrive"] = args.hold_overdrive
    cfg = dataclasses.replace(cfg, **pk)
    res["pocket"] = {"label": args.pocket_label, **{k: v for k, v in pk.items()}}
    if args.controller in ("standin", "wbc"):                             # the stand-in / WBC stand lower than SONIC: use the MEASURED pelvis height
        cfg = dataclasses.replace(cfg, pelvis_height_m=float(robot.truth()["pos"][2]))
    res["pelvis_height_used"] = cfg.pelvis_height_m
    box_yaw = yaw if kind == "box" else 0.0
    spec = ObjectSpec(kind, tuple(map(float, obj_c)), radius_m=size[0] if kind == "cylinder" else 0.0, height_m=size[1] if kind == "cylinder" else 0.0,
                      size_m=tuple(map(float, size)) if kind == "box" else (0.0, 0.0, 0.0), yaw_rad=box_yaw)
    skill = PickObjectSkill(spec, cfg, limits)

    from pick_trial_metrics import Trial                                  # scripts/isaac is the script directory

    def obj_pos():
        return np.asarray(made["obj"].get_world_pose()[0], float)

    root_pose = (robot.truth()["pos"], robot.truth()["quat"])

    def closure_now():
        m = measured()
        jd = dict(zip(m.joint_names, m.joint_pos))
        return skill._right_closure([jd[n] for n in RIGHT_HAND_JOINTS])

    p_obj0 = obj_pos()
    res["object_start_truth"] = p_obj0.round(3).tolist()
    target_xy = (p_obj0[:2] + np.array(place_off[:2])).tolist()
    trial = Trial(args.mode, p_obj0, hold_s=args.hold_s, place_target_xy=None if args.no_place and args.mode != "pickplace" else target_xy)
    st = skill.start(sim.t, obs())
    stop_sent_at, stop_arm, stop_checks = None, None, []

    def tick(stop=False):
        nonlocal st
        st = skill.step(sim.t, obs(stop))
        if st.arm is not None:
            ctrl.set_upper_body(list(st.arm.body), list(st.arm.left), list(st.arm.right))
        else:
            ctrl.release_upper_body()
        ctrl.step(sim.t, dt, measured(), (0.0, 0.0, 0.0))
        sim.advance(dt)
        if args.fixed_base:                                               # pelvis held where it stands: grasp physics only (step 1)
            art.set_world_poses(np.array([root_pose[0]]), np.array([root_pose[1]]))
            art.set_velocities(np.zeros((1, 6)))
        tr = robot.truth()
        trial.update(sim.t, st.phase, obj_pos(), tr["tilt_deg"], closure_now() if skill.phase in ("lift", "rise", "carry", "place") else None,
                     tr["fallen"], st.info)
        if int(round(sim.t / dt)) % 10 == 0:
            res["log"].append({"t": round(sim.t, 2), "phase": st.phase, "obj": obj_pos().round(3).tolist(), "tilt": round(tr["tilt_deg"], 1),
                               "info": {k: v for k, v in (st.info or {}).items() if isinstance(v, (int, float, str, bool))}})

    t_end = sim.t + args.seconds
    # 1) pick: until the skill ends, or (sweep / carry) reaches the carry phase
    while sim.t < t_end and st.status == "running" and skill.phase != "carry":
        stop_now = args.stop_at is not None and skill.phase == args.stop_at
        tick(stop_now)
        if stop_now and stop_sent_at is None:
            stop_sent_at, stop_arm = sim.t, st.arm
        if stop_sent_at is not None:
            break
    # 2) standing hold / carry
    hold_s = args.hold_s if args.mode == "sweep" else (args.carry_s if args.mode == "carry" else 0.0)
    if stop_sent_at is None and st.status == "running" and skill.phase == "carry":
        t_hold = sim.t + hold_s
        res["carry_started_t"] = round(sim.t, 2)
        while sim.t < t_hold and st.status == "running":
            stop_now = args.stop_at == "carry" and sim.t > t_hold - hold_s + 2.0
            tick(stop_now)
            if stop_now and stop_sent_at is None:
                stop_sent_at, stop_arm = sim.t, st.arm
            if stop_sent_at is not None:
                break
    # 3) STOP injected: 5 s of stand-hold; the arm targets must not change after the first failed step, no fall
    if stop_sent_at is not None:
        for _ in range(round(5.0 / dt)):
            tick(True)
            stop_checks.append(st.arm == stop_arm or st.arm is None)
        res["stop_test"] = {"sent_t": round(stop_sent_at, 2), "status": st.status, "reason": st.reason, "stand_hold_info": bool((st.info or {}).get("stand_hold")),
                            "arm_unchanged": bool(all(stop_checks)), "stand_hold_s": 5.0}
    # 4) place (carry mode, not in the sweep: the sweep only measures the hold)
    if args.mode == "carry" and not args.no_place and stop_sent_at is None and st.status == "running" and skill.phase == "carry":
        why = skill.place_at(sim.t, tuple(float(v) for v in (p_obj0 + np.array([place_off[0], place_off[1], 0.0]))))
        res["place_at_refusal"] = why
        while sim.t < t_end and st.status == "running" and not why:
            tick()
    res["skill_events"] = [e for e in skill.log if any(k in e for k in ("close_fingers", "retry", "abort", "failed", "slip_warn", "release_on"))]
    for _ in range(round(1.5 / dt)):                                     # let the object settle
        ctrl.step(sim.t, dt, measured(), (0.0, 0.0, 0.0))
        sim.advance(dt)
    trial.release_on = next((e["release_on"] for e in skill.log if "release_on" in e), None)
    out = trial.finish(st.status, st.reason, obj_pos(), st.phase)
    out["release_on"] = trial.release_on
    res.update(out)
    res["success_strict"] = bool(out["success"])
    res["pelvis_height_used"] = cfg.pelvis_height_m
    res["grasp_pocket_used"] = {"cyl_pocket_dx_per_r": cfg.cyl_pocket_dx_per_r, "cyl_pocket_ky": cfg.cyl_pocket_ky}
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("PICK_DONE", json.dumps({k: v for k, v in r.items() if k not in ("log", "args", "phases", "placement_trace")}, default=str), flush=True)
except Exception:
    print("PICK_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
