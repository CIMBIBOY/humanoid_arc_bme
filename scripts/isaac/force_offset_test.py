"""Force through reference offset (physics only): the flat right hand pushes a spring-loaded plunger (known stiffness, so displacement = force);
the arm reference is placed `delta` past the first contact. Does SONIC turn a position offset into a usable, repeatable force?
    python.sh scripts/isaac/force_offset_test.py --scene <dir> --deploy-dir <d> --deploy-ld <ld> --out result.json
"""
from __future__ import annotations

import argparse, json, math, os, sys, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--stiffness", type=float, default=300.0, help="plunger spring N/m")
ap.add_argument("--stroke", type=float, default=0.15)
ap.add_argument("--deltas", default="0.0,0.02,0.04,0.06,0.08,0.10")
ap.add_argument("--stand-back", type=float, default=0.42, help="pelvis to the plunger face (m)")
ap.add_argument("--hold-s", type=float, default=3.0)
ap.add_argument("--deploy-dir", required=True)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("force_offset_test", lidar=False)
FIX = {}


def hook(bench) -> None:
    """Find open floor with an axis-aligned heading and build the plunger fixture there (before the physics views exist)."""
    import numpy as np
    import omni.usd
    from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
    from pxr import UsdPhysics

    from humanoid_arc_bme.isaac import scene as SC

    obs = bench.obstacles
    sx, sy, _ = SC.spawn_pose(bench.man)                                    # stay inside the house: near the scene's own spawn point
    best = None
    for x in np.arange(sx - 3.0, sx + 3.0, 0.25):
        for y in np.arange(sy - 3.0, sy + 3.0, 0.25):
            for yaw in (0.0, math.pi / 2, math.pi, -math.pi / 2):
                fr = SC.free_run(obs, float(x), float(y), yaw, 0.5)
                if fr < 1.5 or SC.clearance(obs, float(x), float(y)) < 0.6:
                    continue
                score = (min(fr, 2.5), -math.hypot(x - sx, y - sy))
                if best is None or score > best[0]:
                    best = (score, float(x), float(y), yaw, fr)
    _, x, y, yaw, fr = best
    FixedCuboid(prim_path="/World/TestFloor", position=np.array([x + 1.5 * round(math.cos(yaw)), y + 1.5 * round(math.sin(yaw)), -0.1]), scale=np.array([7.0, 7.0, 0.2]))   # the house floor may not extend here
    h = np.array([round(math.cos(yaw)), round(math.sin(yaw))], float)           # axis-aligned push direction
    face = np.array([x, y]) + h * args.stand_back
    thick = 0.06
    centre = face + h * (thick / 2)
    back_c = face + h * (thick + 0.30)
    axis = "X" if abs(h[0]) > 0.5 else "Y"
    sgn = float(h[0] + h[1])
    stage = omni.usd.get_context().get_stage()
    back = FixedCuboid(prim_path="/World/PlungerBack", position=np.array([back_c[0], back_c[1], 1.0]), scale=np.array([0.5, 0.5, 0.6]) if axis == "X" else np.array([0.5, 0.5, 0.6]))
    plunger = DynamicCuboid(prim_path="/World/Plunger", position=np.array([centre[0], centre[1], 1.0]),
                            scale=np.array([thick, 0.30, 0.30]) if axis == "X" else np.array([0.30, thick, 0.30]), mass=1.0)
    j = UsdPhysics.PrismaticJoint.Define(stage, "/World/PlungerJoint")
    j.CreateBody0Rel().SetTargets(["/World/PlungerBack"])
    j.CreateBody1Rel().SetTargets(["/World/Plunger"])
    from pxr import Gf
    off = np.array([centre[0] - back_c[0], centre[1] - back_c[1], 0.0])
    j.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in off]))
    j.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    j.CreateAxisAttr().Set(axis)
    lo, hi = (0.0, args.stroke) if sgn > 0 else (-args.stroke, 0.0)
    j.CreateLowerLimitAttr().Set(lo)
    j.CreateUpperLimitAttr().Set(hi)
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
    d.CreateStiffnessAttr().Set(args.stiffness)
    d.CreateDampingAttr().Set(30.0)
    d.CreateTargetPositionAttr().Set(0.0)
    d.CreateTypeAttr().Set("force")
    FIX.update({"plunger": plunger, "centre": centre, "h": h, "stand": np.array([x, y]), "yaw": yaw, "free_run": fr})


def main() -> dict:
    from types import SimpleNamespace
    import numpy as np
    from humanoid_arc_bme.isaac import g1_model
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.isaac.sonic import UB_ORDER_MOTOR, sonic_planner_controller_class
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS
    from humanoid_arc_bme.onboard.geometry import quat_to_matrix
    from humanoid_arc_bme.onboard.manipulation.kinematics import G1ArmKinematics
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
    from humanoid_arc_bme.onboard.pipeline.interfaces import Pose

    bench = Bench(args.scene, "/tmp/force_run", realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld,
                  defer_boot=True, setup_hook=hook)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    pl = FIX["plunger"]
    h = FIX["h"]
    yaw = FIX["yaw"]
    start = np.append(FIX["stand"], 0.0)
    res = {"stand": FIX["stand"].tolist(), "heading": h.tolist(), "free_run_m": round(FIX["free_run"], 2), "stiffness_N_per_m": args.stiffness, "log": [], "steps": []}
    art = robot.art
    art.set_world_poses(np.array([[start[0], start[1], g1_model.ROOT_HEIGHT]]), np.array([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]]))
    art.set_velocities(np.zeros((1, 6)))
    res["boot"] = deploy.boot()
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

    def reorder(b17):
        return [b17[m - 12] for m in UB_ORDER_MOTOR]

    class Ctl(sonic_planner_controller_class()):
        body_now = None
        def _optional(self):
            if self.body_now is None:
                return {}
            return {"upper_body_position": reorder(self.body_now), "left_hand_joints": [0.0] * 7, "right_hand_joints": [0.0] * 7}

    ctrl = Ctl(Tx(), enabled=True, threaded=False, clock=lambda: sim.t, limits=load_limits(DEFAULT_LIMITS), start_control=True)
    dt = 0.05
    ctrl.on_arm(sim.t, None)

    def pelvis():
        p, q = art.get_world_poses()
        return np.asarray(p[0], float), quat_to_matrix(tuple(np.asarray(q[0], float)))

    def tick():
        ctrl.step(sim.t, dt, measured(), (0, 0, 0))
        sim.advance(dt)

    for _ in range(round(5.0 / dt)):
        tick()
    jp = dict(zip(*[measured().joint_names, measured().joint_pos]))
    hold = {n: jp[n] for n in UPPER_BODY_JOINTS}
    q_arm = np.array([jp[n] for n in UPPER_BODY_JOINTS[10:17]])

    def plunger_disp():
        pos, _ = pl.get_world_pose()
        return float((np.asarray(pos)[:2] - FIX["centre"]) @ h)

    def kin_now():
        m = dict(zip(*[measured().joint_names, measured().joint_pos]))
        try:
            return G1ArmKinematics("right", waist=tuple(round(float(m[n]), 3) for n in UPPER_BODY_JOINTS[0:3])), m
        except ValueError:
            return G1ArmKinematics("right"), m

    kin0 = G1ArmKinematics("right")
    set_w = None                                                             # world target of the tool point (the reference)
    BIAS = np.array([0.004, 0.0, -0.044])

    def to_pelvis(p_w):
        pp, r = pelvis()
        return r.T @ (np.asarray(p_w) - pp) - BIAS

    # hand height 1.0 (the plunger centre), straight ahead of the right shoulder; start from the current tool point
    kin, m = kin_now()
    tool0 = np.array(kin.fk(np.array([m[n] for n in UPPER_BODY_JOINTS[10:17]])).position) + BIAS
    pp, r = pelvis()
    cur_w = pp + r @ tool0
    side = np.array([-h[1], h[0]])                                           # left of the heading
    goal0 = np.array([*(np.asarray(pp[:2]) + h * 0.18 - side * 0.12), 1.0])      # in front of the right shoulder, short of the face
    quat_flat = (1.0, 0.0, 0.0, 0.0)
    res["dbg"] = {"tool0": [float(v) for v in tool0], "pp": [float(v) for v in pp], "cur_w0": [float(v) for v in cur_w], "goal0": [float(v) for v in goal0], "R": [[float(v) for v in row] for row in r]}

    def drive(target_w, seconds, tag, speed=0.05):
        nonlocal cur_w, q_arm
        steps = round(seconds / dt)
        for k in range(steps):
            d = target_w - cur_w
            n_ = float(np.linalg.norm(d))
            if n_ > 1e-4:
                cur_w = cur_w + d / n_ * min(speed * dt, n_)
            kin, m = kin_now()
            qm = np.array([m[n] for n in UPPER_BODY_JOINTS[10:17]])
            r_ = kin.ik(Pose(tuple(to_pelvis(cur_w)), quat_flat), qm, ori_weight=0.3, max_iters=80)
            body = [hold[n] for n in UPPER_BODY_JOINTS]
            for i, v in enumerate(r_.q):
                body[10 + i] = float(v)
            ctrl.body_now = body
            tick()
            if k % 10 == 0:
                tr = robot.truth()
                res["log"].append({"tag": tag, "t": round(sim.t, 1), "plunger_cm": round(plunger_disp() * 100, 2), "ref_ahead_cm": round(float((cur_w[:2] - FIX["centre"]) @ h) * 100, 1),
                                   "tilt": round(tr["tilt_deg"], 1), "pelvis_back_cm": round(float(-((pelvis()[0][:2] - start[:2]) @ h)) * 100, 1), "ik_err_cm": round(r_.pos_err_m * 100, 1),
                                   "tgt_pelvis": [round(float(v), 3) for v in to_pelvis(cur_w)], "qm": [round(float(v), 2) for v in qm], "cur_w": [round(float(v), 2) for v in cur_w]})

    drive(goal0, 12.0, "reach-front")
    # slowly forward until the plunger moves 3 mm: first contact
    contact_ref = None
    for k in range(160):
        tgt = cur_w + np.array([*(h * 0.01), 0.0])
        drive(tgt, dt * 2, "approach", speed=0.03)
        if plunger_disp() > 0.003:
            contact_ref = cur_w.copy()
            break
    res["contact_found"] = contact_ref is not None
    if contact_ref is None:
        return res
    res["contact_ref_ahead_of_face_cm"] = round(float((contact_ref[:2] - (FIX["centre"] - h * 0.03)) @ h) * 100, 1)
    for delta in [float(v) for v in args.deltas.split(",")]:
        tgt = contact_ref + np.array([*(h * delta), 0.0])
        drive(tgt, 2.0, f"delta{delta:.2f}", speed=0.03)
        x0 = []
        for _ in range(round(args.hold_s / dt)):
            drive(tgt, dt, f"hold{delta:.2f}", speed=0.03)
            x0.append(plunger_disp())
        mean = float(np.mean(x0[-10:]))
        res["steps"].append({"delta_cm": round(delta * 100, 1), "plunger_cm": round(mean * 100, 2), "force_N": round(mean * args.stiffness, 1),
                             "pelvis_back_cm": res["log"][-1]["pelvis_back_cm"], "tilt": res["log"][-1]["tilt"]})
    drive(contact_ref - np.array([*(h * 0.06), 0.0]), 3.0, "retract")
    res["fallen"] = robot.truth()["fallen"]
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("FORCE_DONE", json.dumps({k: v for k, v in r.items() if k != "log"}), flush=True)
except Exception:
    print("FORCE_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
