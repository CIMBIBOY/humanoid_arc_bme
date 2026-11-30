"""Planned door grasp + open (physics only): choose a stance and a palm-first grasp from the handle estimate, stand there under the real SONIC deploy,
bring the hand to the pre-grasp and then onto the bar with the waist and arm solved together, close, optionally pull/push the door open while the
base follows the door's arc, and measure where the bar ended up in the hand.

    python.sh scripts/isaac/door_plan.py --scene <scene dir> --deploy-dir <gear_sonic_deploy> --deploy-ld <LD> --out result.json [--pull] [--record x.npy]

Candidate choice: `--select rule` (default) ranks grasp_search's candidates with scripts/isaac/stance_rank.py (rejects arm poses SONIC is not seen to
track, then base-lag tolerance + joint margin, see there); `--select margin` = grasp_search's own order (largest joint margin). `--rank N` = N-th.

Variation (every run records its arguments, the sampled values and what was set in USD in the JSON under "args" / "variation"):
  --seed S --vary            sample panel mass, hinge friction, hinge damping (uniform +-30 %) and handle height (+-5 cm)
  --mass-scale/--friction-scale/--damping-scale/--handle-dz   explicit values (override the sampled ones)
  --pose-err                 random start-pose error, uniform +-5 cm in x and y and +-5 deg in yaw (or --pose-dx/--pose-dy/--pose-dyaw-deg)
  --fault arm_pause|joint_noise|random   one fault during the opening: the arm command frozen for --fault-dur s (default 0.3), or the skill's
                             joint readings multiplied by (1 + N(0, --noise-frac=0.05)) for --fault-dur s (default 3); starts --fault-at s into the pull.
Simulator truth vs robot-style inputs (sim parity; each item one switch, default = the old truth behaviour):
  --handle-source scene|json    handle centre/axis/normal: the scene's affordance (+ handle-dz) or --handle-json (handle_detect.py on a rendered depth image)
  --hinge-source given|prior    hinge axis: --hinge-xy (from the asset) or bar centre + --hinge-lever along the door plane to --hinge-side (task input)
  --pelvis-source truth|noisy   pelvis pose for the IK and the base law: simulator truth, or truth + 5 mm / 3 mrad white noise + random-walk drift
                                (2 mm and 0.5 mrad per 50 ms tick: an odometry stand-in, NOT a measured DLIO error model)
  --door-angle-source truth|hand_fk   door angle for the base law and the arm target: the hinge joint, or the angle of the hand's pocket about the
                                hinge from forward kinematics of the measured joints + the pelvis pose (what the robot can know while it holds the handle)
Outcome: "result" = success_30 / success_80 (door >= 30 / >= 80 deg reached while the grasp - bar within 2 cm of the pocket across and 4.5 cm
along, the close's criterion - was held WITHOUT A BREAK since the door started to move; pull_stats.held_max_deg keeps the old loose 4 cm / 7 cm number), and "failure" = one of
no_grasp, fall, grip_lost, arm_stretch, base_lag, stall (see classify()). A load-guard pause (logs/<run>.guard.txt "event pause") is detected by the
sweep driver, not here.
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
ap.add_argument("--door", default="obj_001")
ap.add_argument("--grasp", default="grasp_0")
ap.add_argument("--handle-json", default="", help='{"center": [x,y,z], "axis": [..], "normal": [..]} from the depth detector (world)')
ap.add_argument("--handle-source", choices=("scene", "json"), default=None, help="default: json when --handle-json is given, else scene")
ap.add_argument("--select", choices=("rule", "margin"), default="rule")
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--pre-distance", type=float, default=0.08, help="pre-grasp: this far back along the approach (m)")
ap.add_argument("--approach-speed", type=float, default=0.02, help="palm-first approach speed (m/s)")
ap.add_argument("--reach-seconds", type=float, default=10.0)
ap.add_argument("--deploy-dir", required=True)
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""))
ap.add_argument("--fk-bias", default="0.004,0.0,-0.044", help="true tool point minus the forward-kinematics tool point, pelvis frame (m); measured in the simulator (door_reach.py)")
ap.add_argument("--pull", action="store_true", help="after the grasp: open the door (pull or push, detected) while the base follows the arc")
ap.add_argument("--hinge-xy", default="1.798,2.43", help="door hinge axis, world xy (this door: asset hinge (0.497,-0.07) from geom.usda)")
ap.add_argument("--hinge-source", choices=("given", "prior"), default="given")
ap.add_argument("--hinge-side", choices=("right", "left"), default=None, help="--hinge-source prior: which side of the handle the hinge is, seen by the robot facing the door (a task input; default for this door: right for grasp_0, left for grasp_1)")
ap.add_argument("--hinge-lever", type=float, default=0.85, help="--hinge-source prior: handle-to-hinge distance (m)")
ap.add_argument("--pelvis-source", choices=("truth", "noisy"), default="truth")
ap.add_argument("--door-angle-source", choices=("truth", "hand_fk"), default="truth")
ap.add_argument("--pull-seconds", type=float, default=16.0)
ap.add_argument("--min-walk", type=float, default=0.30, help="SONIC steps in place on smaller walking commands: when the base has to move, command at least this (m/s)")
ap.add_argument("--lead-rad", type=float, default=0.15, help="the base leads the door by this angle")
ap.add_argument("--stretch-rad-s", type=float, default=0.5, help="while the arm solver misses by more than 3 cm, the base target moves ahead of the door at this rate (rad/s)")
ap.add_argument("--max-lead-rad", type=float, default=0.5, help="the base target may be at most this far ahead of the door angle (rad)")
ap.add_argument("--law", choices=("stretch", "rigid", "reach"), default="stretch",
                help="stretch: ratchet + stretch integrator + cap (sweeps sw_/sw2_); rigid: th + lead, no integrator, tangent gate; reach: the base follows "
                     "the door rigidly (no lead) and additionally moves along the arm's unreachable residual (goal - FK(IK solution)), rate limited")
ap.add_argument("--reach-gain", type=float, default=1.5, help="--law reach: base speed per metre of arm residual (1/s)")
ap.add_argument("--vmax", type=float, default=0.5, help="base speed cap during the opening (m/s)")
ap.add_argument("--base-accel", type=float, default=0.0, help="base command rate limit (m/s^2; 0 = none, the old behaviour)")
ap.add_argument("--arm-lead-rad", type=float, default=0.0, help="the HAND target leads the door by this angle along the arc (0 = the handle where the door is now: then nothing but the base pulls)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--vary", action="store_true", help="sample mass/friction/damping +-30 %% and handle height +-5 cm from --seed")
ap.add_argument("--mass-scale", type=float, default=None)
ap.add_argument("--friction-scale", type=float, default=None)
ap.add_argument("--damping-scale", type=float, default=None)
ap.add_argument("--handle-dz", type=float, default=None)
ap.add_argument("--pose-err", action="store_true", help="random start-pose error +-5 cm (x, y), +-5 deg (yaw) from --seed")
ap.add_argument("--pose-dx", type=float, default=None)
ap.add_argument("--pose-dy", type=float, default=None)
ap.add_argument("--pose-dyaw-deg", type=float, default=None)
ap.add_argument("--fault", choices=("none", "arm_pause", "joint_noise", "random"), default="none")
ap.add_argument("--fault-at", type=float, default=None, help="seconds into the pull (default: uniform 0.5..4 from --seed)")
ap.add_argument("--fault-dur", type=float, default=None, help="default 0.3 s (arm_pause) / 3 s (joint_noise)")
ap.add_argument("--noise-frac", type=float, default=0.05)
ap.add_argument("--release-deg", type=float, default=0.0, help="push: stop opening at this door angle (the skill's estimate), release the bar and (with --pass-through) "
                "walk through on the doorway's centre line instead of following the rigid arc through the opening (0 = old behaviour: open to 88 deg)")
ap.add_argument("--jamb-clear", type=float, default=0.0, help="keep the base target at least this far (m, pelvis centre) from the LATCH jamb post, estimated as "
                "hinge + 1.014 m along hinge->handle (the door width + 2 cm: a task input, not truth); the target is pushed radially out of that circle (0 = off)")
ap.add_argument("--pass-through", action="store_true", help="after the release: back the hand out, walk to the doorway centre line in front of the opening, turn, walk through")
ap.add_argument("--pass-offset", type=float, default=0.12, help="pass line: this far from the doorway centre toward the latch side (m; the open leaf narrows the hinge side)")
ap.add_argument("--pass-beyond", type=float, default=0.9, help="walk this far past the door plane (m)")
ap.add_argument("--closer", default="", help="door closer 'preload_Nm,k_Nm_per_rad': joint torque -(preload + k*q) toward closed while open (X6); '' = none")
ap.add_argument("--latch-nm", type=float, default=0.0, help="ball-catch latch: the door is held at 0 by a 2000 N m/rad spring until that spring torque exceeds this (X6); 0 = none")
ap.add_argument("--record", default="")
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("door_plan", lidar=False)


def classify(res: dict) -> str | None:
    """None for a success_80; else the first failure that explains the run (order matters):
    no_grasp     the bar was not in the pocket at the end of the close (across > 2 cm or along > 4.5 cm)
    fall         the robot fell (truth: pelvis < 0.45 m or tilt > 45 deg) at any time
    grip_lost    during the opening the bar left the pocket (> 4 cm across) for good before the door reached its maximum
    base_lag     the base's bearing about the hinge trailed the door angle by > 15 deg in > 30 % of the opening ticks while the bar was held
    arm_stretch  (base not lagging) the arm solver missed by > 3 cm in > 30 % of the opening ticks while the bar was held
    stall        none of the above: the door stopped short."""
    if res.get("result") == "success_80":
        return None
    if not res.get("grasp_at_close", {}).get("ok"):
        return "no_grasp"
    if res.get("fell_any"):
        return "fall"
    st = res.get("pull_stats", {})
    if st.get("grip_lost_at_deg") is not None:
        return "grip_lost"
    if st.get("frac_base_lag", 0) > 0.3:
        return "base_lag"
    if st.get("frac_arm_stretch", 0) > 0.3:
        return "arm_stretch"
    return "stall"


def main() -> dict:
    from types import SimpleNamespace

    import numpy as np

    from humanoid_arc_bme.isaac import g1_model
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.isaac.sonic import sonic_planner_controller_class
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS
    from humanoid_arc_bme.onboard.geometry import quat_to_matrix
    from humanoid_arc_bme.onboard.manipulation import grasp_search as GS
    from humanoid_arc_bme.onboard.manipulation.dex3 import Dex3Hand
    from humanoid_arc_bme.onboard.manipulation.kinematics import G1ArmKinematics, _matrix_to_quat
    from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
    from humanoid_arc_bme.onboard.pipeline.interfaces import Pose
    import door_vary as DV
    import stance_rank as SR

    rng = np.random.default_rng(args.seed)
    var = DV.sample_variation(rng) if args.vary else {"mass_scale": 1.0, "friction_scale": 1.0, "damping_scale": 1.0, "handle_dz": 0.0}
    for k, a in (("mass_scale", args.mass_scale), ("friction_scale", args.friction_scale), ("damping_scale", args.damping_scale), ("handle_dz", args.handle_dz)):
        if a is not None:
            var[k] = float(a)
    perr = {"dx": float(rng.uniform(-0.05, 0.05)), "dy": float(rng.uniform(-0.05, 0.05)), "dyaw_deg": float(rng.uniform(-5, 5))} if args.pose_err else {"dx": 0.0, "dy": 0.0, "dyaw_deg": 0.0}
    for k, a in (("dx", args.pose_dx), ("dy", args.pose_dy), ("dyaw_deg", args.pose_dyaw_deg)):
        if a is not None:
            perr[k] = float(a)
    fault = args.fault
    if fault == "random":
        fault = ("arm_pause", "joint_noise")[int(rng.integers(0, 2))]
    fault_at = args.fault_at if args.fault_at is not None else float(rng.uniform(0.5, 4.0))
    fault_dur = args.fault_dur if args.fault_dur is not None else (0.3 if fault == "arm_pause" else 3.0)
    res = {"args": vars(args), "variation": {**var, "pose_err": perr, "fault": fault, "fault_at_s": round(fault_at, 2), "fault_dur_s": fault_dur}, "log": []}

    applied = {}

    def hook(b):
        import omni.usd
        obj_ = b._door_objects()[args.door]
        applied.update(DV.apply_door_variation(omni.usd.get_context().get_stage(), f"/World/Scene{obj_['prim_path'][len('/World'):]}/asset", var))

    bench = Bench(args.scene, "/tmp/door_plan_run", realtime=True, controller="sonic", role="physics", deploy_dir=args.deploy_dir,
                  deploy_ld=args.deploy_ld, defer_boot=True, setup_hook=hook)
    res["variation"]["applied_usd"] = applied
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    obj = bench._door_objects()[args.door]
    aff = next(a for a in obj["affordances"] if a["name"] == args.grasp)
    zone = next(z for z in obj["approach_zones"] if z["affordance"] == args.grasp)
    hsrc = args.handle_source or ("json" if args.handle_json else "scene")
    truth_bar = np.array(aff["pose_world"][:3], float) + np.array([0.0, 0.0, var["handle_dz"]])
    if hsrc == "json":
        h = json.loads(Path(args.handle_json).read_text())
        bar_c, bar_ax, normal = np.array(h["center"], float), np.array(h["axis"], float), np.array(h["normal"], float)
        src = f"detector ({args.handle_json})"
    else:
        bar_c = truth_bar.copy()
        bar_ax = np.array([0.0, 0.0, 1.0])
        normal = -np.array([math.cos(float(zone["facing_yaw"])), math.sin(float(zone["facing_yaw"])), 0.0])
        src = "scene affordance + handle_dz (SIM TRUTH; bar axis taken as vertical)"
    normal[2] = 0.0
    normal /= np.linalg.norm(normal)
    if bar_ax[2] < 0:
        bar_ax = -bar_ax
    res.update({"handle_source": src, "bar_centre": bar_c.tolist(), "bar_centre_truth": truth_bar.tolist(), "handle_err_cm": round(float(np.linalg.norm(bar_c - truth_bar)) * 100, 2),
                "bar_axis": bar_ax.tolist(), "door_normal": normal.tolist()})

    hinge_true = np.array([float(v) for v in args.hinge_xy.split(",")])
    if args.hinge_source == "prior":
        along = np.array([normal[1], -normal[0]])                       # normal x z (horizontal, along the door plane)
        robot_right = -along                                            # the robot faces -normal; its right = (-n) x z
        side = args.hinge_side or ("left" if args.grasp == "grasp_1" else "right")
        hinge = bar_c[:2] + (robot_right if side == "right" else -robot_right) * args.hinge_lever
    else:
        hinge = hinge_true.copy()
    res["hinge_xy_used"] = hinge.tolist()
    res["hinge_err_cm"] = round(float(np.linalg.norm(hinge - hinge_true)) * 100, 2)

    kin = G1ArmKinematics("right", use_waist=True)
    fk_bias = tuple(float(v) for v in args.fk_bias.split(","))
    cands = GS.search(bar_c, bar_ax, normal, kin=kin, fk_bias=fk_bias)
    res["n_candidates"] = len(cands)
    if not cands:
        res["error"] = "no reachable candidate"
        return res
    h_rel0 = bar_c[:2] - hinge
    handle_dir0 = np.array([-h_rel0[1], h_rel0[0]]) / np.linalg.norm(h_rel0)
    is_push = float(handle_dir0 @ normal[:2]) < 0.0
    res["mode"] = "push" if is_push else "pull"
    if args.select == "rule":
        ranked = SR.rank_candidates(cands, bar_c, normal, hinge, res["mode"], kin=kin, fk_bias=fk_bias)
        ok_ = [t for t in ranked if t[0] > -math.inf]
        pick = (ok_ or ranked)[min(args.rank, len(ok_ or ranked) - 1)]
        cand, feats, sc = pick[2], pick[1], pick[0]
        res["rule_accepted"] = len(ok_)
        res["rule_version"] = SR.RULE_VERSION
        res["rule_top5"] = [{"score": round(t[0], 2), **t[1]} for t in ranked[:5]]
    else:
        cand = cands[min(args.rank, len(cands) - 1)]
        feats = SR.stance_features(cand, bar_c, normal, hinge, res["mode"], kin=kin, fk_bias=fk_bias)
        sc = SR.score(feats, res["mode"])
    res["candidate"] = {"stance_xy": cand.stance_xy, "heading_deg": math.degrees(cand.heading), "approach_deg": cand.approach_deg, "axis_sign": cand.axis_sign, "margin": cand.margin,
                        "margin_rank": cands.index(cand), "q_grasp": cand.q_grasp.tolist(), "q_pre": cand.q_pre.tolist(), "features": feats, "score": sc}
    approach, R_w = cand.approach_dir, cand.wrist_R_world

    bench.apply_door(args.door, 0.0)
    door_state = {"latched": args.latch_nm > 0, "unlatch_t": None, "closer_max_nm": 0.0}
    if args.closer or args.latch_nm > 0:
        pre, kk = (float(v) for v in args.closer.split(",")) if args.closer else (0.0, 0.0)
        dart = bench._doors[args.door]

        def door_forces(_s):
            q_ = float(np.asarray(dart.get_joint_positions())[0][0])
            tau = 0.0
            if door_state["latched"]:
                tau = -2000.0 * q_
                if abs(tau) > args.latch_nm:
                    door_state["latched"], door_state["unlatch_t"] = False, round(sim.t, 2)
                    tau = 0.0
            if not door_state["latched"] and (pre or kk) and q_ > 0.005:
                tau += -(pre + kk * q_)
                door_state["closer_max_nm"] = max(door_state["closer_max_nm"], pre + kk * q_)
            dart.set_joint_efforts(np.array([[tau]]))
        sim.every(sim.dt, door_forces)
    res["door_mechanics"] = door_state
    art = robot.art
    yaw0 = cand.heading + math.radians(perr["dyaw_deg"])
    c, s = math.cos(yaw0 / 2), math.sin(yaw0 / 2)
    art.set_world_poses(np.array([[cand.stance_xy[0] + perr["dx"], cand.stance_xy[1] + perr["dy"], g1_model.ROOT_HEIGHT]]), np.array([[c, 0.0, 0.0, s]]))
    art.set_velocities(np.zeros((1, 6)))
    res["boot"] = deploy.boot()
    limits = load_limits(DEFAULT_LIMITS)
    names = MOTOR_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS
    noise_on = {"v": False}

    def measured():
        q = art.get_joint_positions()[0]
        pos = np.concatenate([q[robot.i_motor], q[robot.i_hand[0]], q[robot.i_hand[1]]])
        if noise_on["v"]:
            pos = pos * (1.0 + rng.normal(0.0, args.noise_frac, pos.shape))
        return SimpleNamespace(joint_names=names, joint_pos=tuple(map(float, pos)))

    class Tx:
        def send(self, msg):
            deploy.on_message(msg, sim.t)

        def close(self):
            pass

    ctrl = sonic_planner_controller_class()(Tx(), enabled=True, threaded=False, clock=lambda: sim.t, limits=limits, start_control=True)
    dt = 0.05
    rec = []
    if args.record:
        def _rec(_s):
            pz, qz = art.get_world_poses()
            rec.append(np.concatenate([[sim.t], np.asarray(pz[0], float), np.asarray(qz[0], float), np.asarray(art.get_joint_positions()[0], float),
                                       [float(np.asarray(bench._doors[args.door].get_joint_positions())[0][0])]]))
        sim.every(0.05, _rec)

    tilt_max = {"v": 0.0, "fell": False}

    def _watch(_s):
        tr = robot.truth()
        tilt_max["v"] = max(tilt_max["v"], tr["tilt_deg"])
        tilt_max["fell"] = tilt_max["fell"] or tr["fallen"]
    sim.every(0.05, _watch)

    def pelvis_truth():
        p, qt = art.get_world_poses()
        return np.asarray(p[0], float), quat_to_matrix(tuple(np.asarray(qt[0], float)))

    odo = {"b": np.zeros(2), "byaw": 0.0, "t": None, "n": None}

    def pelvis():
        """The pelvis pose the skill uses (see --pelvis-source). The noisy error is drawn once per control tick (cached on sim.t)."""
        p, R = pelvis_truth()
        if args.pelvis_source == "truth":
            return p, R
        if odo["t"] != sim.t:
            odo["t"] = sim.t
            odo["b"] += rng.normal(0.0, 0.002, 2)
            odo["byaw"] += float(rng.normal(0.0, 0.0005))
            odo["n"] = (odo["b"] + rng.normal(0.0, 0.005, 2), odo["byaw"] + float(rng.normal(0.0, 0.003)))
        dxy, a = odo["n"]
        ca, sa = math.cos(a), math.sin(a)
        Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
        return p + np.append(dxy, 0.0), Rz @ R

    ctrl.on_arm(sim.t, None)
    for _ in range(round(4.0 / dt)):
        ctrl.step(sim.t, dt, measured(), (0.0, 0.0, 0.0))
        sim.advance(dt)
    st = measured()
    jp = dict(zip(st.joint_names, st.joint_pos))
    hold = {n: jp[n] for n in UPPER_BODY_JOINTS}
    left_hand = [jp[n] for n in LEFT_HAND_JOINTS]
    hand = Dex3Hand("right")
    res["tilt_deg_start"] = robot.truth()["tilt_deg"]
    p_start, _ = pelvis_truth()
    res["stance_error_cm"] = round(float(np.linalg.norm(p_start[:2] - np.asarray(cand.stance_xy))) * 100, 1)

    def q10():
        m = measured()
        j = dict(zip(m.joint_names, m.joint_pos))
        return np.array([j[n] for n in UPPER_BODY_JOINTS[0:3]] + [j[n] for n in UPPER_BODY_JOINTS[10:17]])

    BIAS = np.array(fk_bias)

    def tool_pelvis_target(back_off):
        wrist_w = bar_c - approach * back_off - R_w @ GS.POCKET_IN_WRIST
        tool_w = wrist_w + R_w @ GS.TOOL_IN_WRIST
        pp, rp = pelvis()
        return rp.T @ (tool_w - pp) - BIAS, tuple(_matrix_to_quat(rp.T @ R_w))

    set_p = np.array(kin.fk(q10()).position, float)
    corr = np.zeros(3)
    closure = 0.0

    def phase(tag, back_off0, back_off1, seconds, speed):
        nonlocal set_p, corr
        t_end = sim.t + seconds
        bo = back_off0
        while sim.t < t_end:
            qm = q10()
            meas_p = np.array(kin.fk(qm).position)
            bo = max(back_off1, bo - speed * dt) if back_off1 < bo else bo
            goal_p, quat = tool_pelvis_target(bo)
            d = goal_p - set_p
            n_ = np.linalg.norm(d)
            if n_ > 1e-4:
                set_p = set_p + d / n_ * min(0.10 * dt if tag == "pre" else max(speed, 1e-6) * dt, n_)
            r = kin.ik(Pose(tuple(set_p + corr), quat), qm, ori_weight=1.0, max_iters=60)
            if r.pos_err_m < 0.02:
                corr = np.clip(corr + 0.8 * (set_p - meas_p) * dt, -0.10, 0.10)
            body = [hold[n] for n in UPPER_BODY_JOINTS]
            for i in range(3):
                body[i] = float(r.q[i])
            for i in range(7):
                body[10 + i] = float(r.q[3 + i])
            ctrl.set_upper_body(body, left_hand, list(hand.closure_to_joints(closure)))
            ctrl.step(sim.t, dt, measured(), (0.0, 0.0, 0.0))
            sim.advance(dt)
            if int(round(sim.t / dt)) % 10 == 0:
                jp2 = dict(zip(measured().joint_names, measured().joint_pos))
                res["log"].append({"phase": tag, "t": round(sim.t, 2), "back_off": round(bo, 3), "ik_pos_cm": round(r.pos_err_m * 100, 1), "ik_ori": round(r.ori_err_rad, 3),
                                   "meas_vs_set_cm": round(float(np.linalg.norm(set_p - meas_p)) * 100, 1), "tilt": round(robot.truth()["tilt_deg"], 1),
                                   "closure": round(hand.joints_to_closure([jp2[n] for n in RIGHT_HAND_JOINTS]), 2)})
        return bo

    widx = list(art.body_names).index("right_wrist_yaw_link")

    def wrist_truth():
        trs = np.asarray(art._physics_view.get_link_transforms())[0]
        rw = quat_to_matrix((trs[widx][6], trs[widx][3], trs[widx][4], trs[widx][5]))
        return trs, rw

    def door_true_rad():
        return float(np.asarray(bench._doors[args.door].get_joint_positions())[0][0])

    def bar_world(th):                                                  # where the TRUE bar is with the door at th (evaluation)
        c_, s_ = math.cos(th), math.sin(th)
        return np.append(hinge_true + np.array([[c_, -s_], [s_, c_]]) @ (truth_bar[:2] - hinge_true), truth_bar[2])

    def pocket_offset(th):
        trs, rw = wrist_truth()
        off = rw.T @ (bar_world(th) - trs[widx][:3]) - GS.POCKET_IN_WRIST
        ax = rw.T @ np.array([0.0, 0.0, 1.0])
        along = float(off @ ax)
        return float(np.linalg.norm(off - along * ax)), along, off

    big = args.pre_distance
    phase("pre", big, big, args.reach_seconds, 0.0)
    phase("approach", big, 0.0, big / args.approach_speed + 2.0, args.approach_speed)
    closure = 1.0
    phase("close", 0.0, 0.0, 4.0, 0.0)
    acr, alg, _ = pocket_offset(door_true_rad())
    res["grasp_at_close"] = {"across_cm": round(acr * 100, 1), "along_cm": round(alg * 100, 1), "ok": bool(acr < 0.02 and abs(alg) < 0.045),
                             "door_deg": round(math.degrees(door_true_rad()), 1)}

    if args.pull:
        p_close, rp_close = pelvis()
        psi_close = math.atan2(rp_close[1, 0], rp_close[0, 0])
        rel_p0 = p_close[:2] - hinge

        def rzθ(a):
            c_, s_ = math.cos(a), math.sin(a)
            return np.array([[c_, -s_, 0.0], [s_, c_, 0.0], [0.0, 0.0, 1.0]])

        # the hand-FK door angle: the pocket's bearing about the (used) hinge, relative to its bearing at the close
        def pocket_world_fk():
            pp, rp = pelvis()
            fk = kin.fk(q10())
            Rf = quat_to_matrix(tuple(fk.quat))                          # the tool frame = the wrist frame (the IK targets R_w for it)
            tool_w = pp + rp @ (np.array(fk.position) + BIAS)
            Rw_ = rp @ Rf
            return tool_w - Rw_ @ GS.TOOL_IN_WRIST + Rw_ @ GS.POCKET_IN_WRIST

        pt0, _ = pelvis_truth()
        pb0 = math.atan2(pt0[1] - hinge_true[1], pt0[0] - hinge_true[0])
        lag_deg_max = 0.0
        pk0 = pocket_world_fk()[:2] - hinge
        bear0 = math.atan2(pk0[1], pk0[0])
        th_est_f = {"v": 0.0}

        def door_ctrl_rad():
            if args.door_angle_source == "truth":
                return door_true_rad()
            pk = pocket_world_fk()[:2] - hinge
            a = (math.atan2(pk[1], pk[0]) - bear0 + math.pi) % (2 * math.pi) - math.pi
            th_est_f["v"] += 0.3 * (max(a, 0.0) - th_est_f["v"])           # low-pass (joint noise, gait sway)
            return th_est_f["v"]

        def jamb_dist(p_):
            return min(math.hypot(max(jx0 - p_[0], 0.0, p_[0] - jx1), max(2.43 - p_[1], 0.0, p_[1] - 2.57)) for jx0, jx1 in ((0.76, 0.80), (1.80, 1.84)))

        def leaf_dist(p_):                                               # truth: pelvis to the open leaf (segment hinge -> latch edge)
            a_ = door_true_rad()
            end = hinge_true + np.array([[math.cos(a_), -math.sin(a_)], [math.sin(a_), math.cos(a_)]]) @ np.array([-0.994, 0.0])
            ab = end - hinge_true
            t_ = float(np.clip((p_[:2] - hinge_true) @ ab / (ab @ ab), 0.0, 1.0))
            return float(np.linalg.norm(p_[:2] - (hinge_true + t_ * ab)))

        def pass_through(jmin0):
            """Release, back the hand out, walk to the doorway centre line (robot-side estimate: hinge + half the opening along the door plane,
            shifted --pass-offset toward the latch), turn to face through, walk --pass-beyond past the plane. Jamb/leaf clearance from truth."""
            out = {"phases": [], "jamb_min_m": math.inf, "leaf_min_m": math.inf}
            along = (bar_c[:2] - hinge) / np.linalg.norm(bar_c[:2] - hinge)           # hinge -> latch, door plane
            centre = hinge + along * (0.497 + args.pass_offset)
            n2 = normal[:2]                                                             # toward the start side
            wps = [("line_up", centre + n2 * 0.55), ("through", centre - n2 * args.pass_beyond)]
            face = math.atan2(-n2[1], -n2[0])

            def tick(vw, wz, closure_, arm_home):
                pp_, rp_ = pelvis()
                psi_ = math.atan2(rp_[1, 0], rp_[0, 0])
                vb_ = np.array([[math.cos(psi_), math.sin(psi_)], [-math.sin(psi_), math.cos(psi_)]]) @ vw
                if arm_home:
                    ctrl.set_upper_body([hold[n] for n in UPPER_BODY_JOINTS], left_hand, list(hand.closure_to_joints(closure_)))
                ctrl.step(sim.t, dt, measured(), (float(vb_[0]), float(vb_[1]), wz))
                sim.advance(dt)
                pt_, _ = pelvis_truth()
                out["jamb_min_m"] = min(out["jamb_min_m"], jamb_dist(pt_))
                out["leaf_min_m"] = min(out["leaf_min_m"], leaf_dist(pt_))
                return psi_

            out["phases"].append({"phase": "release", "t": round(sim.t, 2)})
            for _ in range(round(1.5 / dt)):                             # open the hand, base still
                ctrl.set_upper_body(last_body, left_hand, list(hand.closure_to_joints(0.0)))
                tick(np.zeros(2), 0.0, 0.0, False)
            for _ in range(round(3.0 / dt)):                             # arm home (the controller rate-limits), base still
                tick(np.zeros(2), 0.0, 0.0, True)
            for name, wp in wps:
                out["phases"].append({"phase": name, "t": round(sim.t, 2), "target": [round(float(v), 3) for v in wp]})
                t_lim = sim.t + 25.0
                while sim.t < t_lim:
                    pp_, rp_ = pelvis()
                    e_ = wp - pp_[:2]
                    d_ = float(np.linalg.norm(e_))
                    psi_ = math.atan2(rp_[1, 0], rp_[0, 0])
                    dpsi_ = (face - psi_ + math.pi) % (2 * math.pi) - math.pi
                    if d_ < 0.08 and abs(dpsi_) < 0.1:
                        break
                    vw = e_ / d_ * max(min(1.0 * d_, 0.4), args.min_walk) if d_ >= 0.08 else np.zeros(2)
                    if name == "through" and abs(dpsi_) > 0.25:
                        vw = np.zeros(2)                                 # face the opening first, then walk straight through
                    tick(vw, float(np.clip(1.0 * dpsi_, -0.5, 0.5)) if abs(dpsi_) > 0.05 else 0.0, 0.0, True)
                out["phases"][-1]["reached"] = bool(sim.t < t_lim)
            for _ in range(round(1.0 / dt)):
                tick(np.zeros(2), 0.0, 0.0, True)
            pt_, _ = pelvis_truth()
            out["beyond_plane_m"] = round(float(-(pt_[:2] - np.array([1.3, 2.5])) @ n2), 3)
            out["jamb_min_m"], out["leaf_min_m"] = round(out["jamb_min_m"], 3), round(out["leaf_min_m"], 3)
            return out

        t0_pull = sim.t
        t_end = sim.t + args.pull_seconds
        door_max_true = 0.0
        th_ref_prev = 0.0
        held_max_deg = 0.0                                               # largest true door angle seen with the bar in the pocket
        n_ticks = n_stretch = n_lag = 0
        lost_since = None
        grip_lost_at = None
        est_err = []
        last_body = None
        held_through, strict_broken = 0.0, False
        v_prev = np.zeros(2)                         # door angle reached with the strict grasp held without a break
        jamb_min = math.inf                                              # truth: pelvis to the nearest jamb post (this door: x 0.76-0.80 and 1.80-1.84, y 2.43-2.57)
        while sim.t < t_end:
            tpl = sim.t - t0_pull
            noise_on["v"] = fault == "joint_noise" and fault_at <= tpl < fault_at + fault_dur
            paused = fault == "arm_pause" and fault_at <= tpl < fault_at + fault_dur
            th_true = door_true_rad()
            th = door_ctrl_rad()
            est_err.append(math.degrees(th - th_true))
            door_max_true = max(door_max_true, th_true)
            Rz = rzθ(th + args.arm_lead_rad)
            bar_t = np.append(hinge + Rz[:2, :2] @ h_rel0, bar_c[2])
            wrist_w = bar_t - (Rz @ R_w) @ GS.POCKET_IN_WRIST
            tool_w = wrist_w + (Rz @ R_w) @ GS.TOOL_IN_WRIST
            pp, rp = pelvis()
            goal_p = rp.T @ (tool_w - pp) - BIAS
            quat = tuple(_matrix_to_quat(rp.T @ (Rz @ R_w)))
            qm = q10()
            meas_p = np.array(kin.fk(qm).position)
            set_p = goal_p
            r = kin.ik(Pose(tuple(set_p + corr), quat), qm, ori_weight=1.0, max_iters=60)
            if r.pos_err_m < 0.02:
                corr = np.clip(corr + 0.8 * (set_p - meas_p) * dt, -0.10, 0.10)
            body = [hold[n] for n in UPPER_BODY_JOINTS]
            for i in range(3):
                body[i] = float(r.q[i])
            for i in range(7):
                body[10 + i] = float(r.q[3 + i])
            if paused and last_body is not None:
                body = last_body                                         # fault: the arm command does not change
            last_body = body
            ctrl.set_upper_body(body, left_hand, list(hand.closure_to_joints(1.0)))
            if args.law == "stretch":
                if r.pos_err_m > 0.03:
                    th_ref_prev += args.stretch_rad_s * dt
                th_ref = min(max(th_ref_prev, th + args.lead_rad), th + args.max_lead_rad)
                th_ref_prev = th_ref
            elif args.law == "rigid":
                th_ref = th + args.lead_rad
            else:
                th_ref = th                                               # reach: rigid follow, no lead
            p_des = hinge + rzθ(th_ref)[:2, :2] @ rel_p0
            if args.jamb_clear > 0:
                jl = hinge + (h_rel0 / np.linalg.norm(h_rel0)) * 1.014     # latch post estimate (door width + 2 cm along hinge -> handle)
                dj = p_des - jl
                ndj = float(np.linalg.norm(dj))
                if ndj < args.jamb_clear:
                    p_des = jl + (dj / max(ndj, 1e-6)) * args.jamb_clear
            e = p_des - pp[:2]
            if args.law == "reach":                                      # + the part of the hand goal the arm cannot reach (world xy)
                resid_p = (np.array(set_p + corr) - np.array(kin.fk(r.q).position))
                e = e + args.reach_gain * (rp @ resid_p)[:2] / 1.2
            dist = float(np.linalg.norm(e))
            v_w = np.zeros(2)
            rel_now = pp[:2] - hinge
            tangent = rzθ(math.pi / 2)[:2, :2] @ rel_now / max(float(np.linalg.norm(rel_now)), 1e-6)
            ahead = float(e @ (tangent if (args.law in ("rigid", "reach") or is_push) else normal[:2])) > 0.0
            if dist > 0.03 and (ahead or args.law == "reach"):
                v_w = e / dist * max(min(1.2 * dist, args.vmax), args.min_walk)
            if args.base_accel > 0:                                      # ramp: limit the change of the world-frame command
                dv = v_w - v_prev
                ndv = float(np.linalg.norm(dv))
                if ndv > args.base_accel * dt:
                    v_w = v_prev + dv / ndv * args.base_accel * dt
            v_prev = v_w
            psi = math.atan2(rp[1, 0], rp[0, 0])
            dpsi = (psi_close + th_ref - psi + math.pi) % (2 * math.pi) - math.pi
            wz = float(np.clip(1.0 * dpsi, -0.5, 0.5)) if abs(dpsi) > 0.05 else 0.0
            vb = np.array([[math.cos(psi), math.sin(psi)], [-math.sin(psi), math.cos(psi)]]) @ v_w
            ctrl.step(sim.t, dt, measured(), (float(vb[0]), float(vb[1]), wz))
            sim.advance(dt)
            # evaluation (truth)
            acr, alg, off_ = pocket_offset(door_true_rad())
            held = acr < 0.04 and abs(alg) < 0.07                       # loose (diagnostic)
            held_strict = acr < 0.02 and abs(alg) < 0.045                 # the grasp criterion of the close: a success needs it through the motion
            if held_strict and not strict_broken:
                held_through = max(held_through, math.degrees(door_true_rad()))
            elif not held_strict and math.degrees(door_true_rad()) > 2.0:
                strict_broken = True
            n_ticks += 1
            ptn, _ = pelvis_truth()
            for jx0, jx1 in ((0.76, 0.80), (1.80, 1.84)):
                jamb_min = min(jamb_min, math.hypot(max(jx0 - ptn[0], 0.0, ptn[0] - jx1), max(2.43 - ptn[1], 0.0, ptn[1] - 2.57)))
            base_lag_deg = math.degrees(door_true_rad() - ((math.atan2(ptn[1] - hinge_true[1], ptn[0] - hinge_true[0]) - pb0 + math.pi) % (2 * math.pi) - math.pi))
            lag_deg_max = max(lag_deg_max, base_lag_deg)
            if held:
                held_max_deg = max(held_max_deg, math.degrees(door_true_rad()))
                lost_since = None
                n_stretch += r.pos_err_m > 0.03
                n_lag += base_lag_deg > 15.0
            elif lost_since is None:
                lost_since = math.degrees(door_true_rad())
            if int(round(sim.t / dt)) % 10 == 0:
                mm = measured()
                jj = dict(zip(mm.joint_names, mm.joint_pos))
                res["log"].append({"phase": "pull", "t": round(sim.t, 2), "door_deg": round(math.degrees(door_true_rad()), 1), "door_ctrl_deg": round(math.degrees(th), 1),
                                   "pocket_off_cm": [round(float(v) * 100, 1) for v in off_], "held": held, "held_strict": held_strict, "pelvis_err_cm": round(dist * 100, 1), "base_lag_deg": round(base_lag_deg, 1),
                                   "cmd": [round(float(vb[0]), 2), round(float(vb[1]), 2), round(wz, 2)], "ik_pos_cm": round(r.pos_err_m * 100, 1),
                                   "tilt": round(robot.truth()["tilt_deg"], 1), "closure": round(hand.joints_to_closure([jj[n] for n in RIGHT_HAND_JOINTS]), 2),
                                   "fault": "pause" if paused else "noise" if noise_on["v"] else ""})
            if math.degrees(door_true_rad()) > 88.0:
                break
            if args.release_deg > 0 and math.degrees(th) >= args.release_deg:
                break                                                    # release angle reached (on the control estimate, as on the robot)
        noise_on["v"] = False
        res["release"] = {"door_ctrl_deg": round(math.degrees(door_ctrl_rad()), 1), "door_true_deg": round(math.degrees(door_true_rad()), 1),
                          "held_through_deg": round(held_through, 1)} if args.release_deg > 0 else None
        if is_push and args.pass_through and math.degrees(door_ctrl_rad()) >= 0.9 * args.release_deg:
            res["pass"] = pass_through(jamb_min)                         # only through a door that is really open (estimate); pt70/j/k walked through any
            jamb_min = min(jamb_min, res["pass"]["jamb_min_m"])
        if lost_since is not None and held_max_deg < 80.0:
            grip_lost_at = round(lost_since, 1)
        res["pull_door_max_deg"] = round(math.degrees(door_max_true), 1)
        res["pull_stats"] = {"ticks": n_ticks, "held_max_deg": round(held_max_deg, 1), "held_through_deg": round(held_through, 1), "grip_lost_at_deg": grip_lost_at,
                             "frac_arm_stretch": round(n_stretch / max(n_ticks, 1), 3), "frac_base_lag": round(n_lag / max(n_ticks, 1), 3), "base_lag_deg_max": round(lag_deg_max, 1), "jamb_min_dist_m": round(jamb_min, 3),
                             "door_est_err_deg": {"mean": round(float(np.mean(est_err)), 2), "max_abs": round(float(np.max(np.abs(est_err))), 2)} if est_err else None}

    trs, rw = wrist_truth()
    in_wrist = lambda pw: rw.T @ (np.asarray(pw) - trs[widx][:3])               # noqa: E731
    th_end = door_true_rad()
    bar_w = in_wrist(bar_world(th_end))
    ppx, rpx = pelvis_truth()
    true_tool_p = rpx.T @ ((trs[widx][:3] + rw @ GS.TOOL_IN_WRIST) - ppx)
    res["bias_check_cm"] = [round(float(v) * 100, 1) for v in (true_tool_p - np.array(kin.fk(q10()).position))]
    res["waist_rad"] = [round(float(v), 2) for v in q10()[:3]]
    m = measured()
    qh = [dict(zip(m.joint_names, m.joint_pos))[n] for n in RIGHT_HAND_JOINTS]
    res["bar_to_pocket_cm"] = round(float(np.linalg.norm(bar_w - GS.POCKET_IN_WRIST)) * 100, 1)
    ax_in_wrist = rw.T @ np.array([0.0, 0.0, 1.0])
    off = bar_w - GS.POCKET_IN_WRIST
    along = float(off @ ax_in_wrist)
    res["bar_off_across_cm"] = round(float(np.linalg.norm(off - along * ax_in_wrist)) * 100, 1)
    res["bar_off_along_cm"] = round(along * 100, 1)
    res["hand_closure_measured"] = round(hand.joints_to_closure(qh), 3)
    res["final_door_deg"] = round(math.degrees(th_end), 1)
    res["beyond_door_plane_m"] = round(float(-(ppx[:2] - np.array([1.3, 2.5])) @ normal[:2]), 3)   # truth; this door's plane passes (1.3, 2.5); + = past it, away from the start side
    res["fallen"] = robot.truth()["fallen"]
    res["fell_any"] = tilt_max["fell"]
    res["final_tilt_deg"] = round(robot.truth()["tilt_deg"], 1)
    res["max_tilt_deg"] = round(tilt_max["v"], 1)
    res["grasp_ok"] = bool(res["bar_off_across_cm"] < 2.0 and abs(res["bar_off_along_cm"]) < 4.5)
    if args.pull:
        hm = res["pull_stats"]["held_through_deg"]                       # STRICT: grasp (2 cm across, 4.5 cm along) held through the whole door motion
        res["result"] = "success_80" if hm >= 80.0 and not tilt_max["fell"] else "success_30" if hm >= 30.0 and not tilt_max["fell"] else "fail"
        res["failure"] = classify(res)
        if is_push and args.release_deg > 0:
            pj = res["pull_stats"]["jamb_min_dist_m"]
            ps = res.get("pass") or {}
            res["push_strict"] = {"held_through_deg": res["pull_stats"]["held_through_deg"], "jamb_min_m": pj, "jamb_ok": pj >= 0.22,
                                  "opened_ok": res["pull_stats"]["held_through_deg"] >= 60.0 and not tilt_max["fell"],
                                  "passed": bool(ps.get("beyond_plane_m", -9) >= 0.5 and not tilt_max["fell"]),
                                  "success": bool(res["pull_stats"]["held_through_deg"] >= 60.0 and pj >= 0.22 and not tilt_max["fell"]),
                                  "success_with_pass": bool(res["pull_stats"]["held_through_deg"] >= 60.0 and pj >= 0.22 and ps.get("beyond_plane_m", -9) >= 0.5 and not tilt_max["fell"])}
    if args.record:
        np.save(args.record, np.array(rec))
    return res


FAILED = False
try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print("DOOR_PLAN_DONE", json.dumps({k: v for k, v in r.items() if k not in ("log", "candidate", "rule_top5", "args")}, default=str), flush=True)
except Exception:
    print("DOOR_PLAN_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
