"""seed's scene -> G1 with the full stack -> scenarios S1-S7 -> JSON report. Headless Isaac Sim.

    python.sh scripts/isaac/run_scenarios.py --scene <scene dir> --out report.json [--only s1,s2] [--seed 0]

The scene is any directory with a `scene.json` manifest and its USD file. The report has one entry per scenario (pass / fail / not
applicable, metrics, failure reason), the timing of the run and the list of stand-ins in use. Checkpointed: the report is rewritten
after every scenario, so a run that is killed keeps what it finished.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--only", default="s1,s2,s3,s4,s5,s6,s7")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--record", default=None, help="directory for one .npz per sensor frame (images, raw lidar, IMU, truth): large, use a data drive")
ap.add_argument("--controller", default="standin", choices=("standin", "sonic", "wbc"), help="sonic = NVIDIA's real gear_sonic_deploy as the walking controller (the one on the robot); needs --deploy-dir. wbc = NVIDIA Decoupled WBC (isaac/wbc.py, lockstep, SIMULATION ONLY)")
ap.add_argument("--deploy-dir", default=None)
ap.add_argument("--deploy-ld", default="")
ap.add_argument("--guard", default="fitted", choices=("stock", "fitted"), help="pipeline runner obstacle geometry (see scenarios.GUARD_PROFILES)")
ap.add_argument("--record-npy", default="", help="20 Hz rows [t, pelvis xyz, quat wxyz, all joints, door angle of --record-door] for render_replay.py")
ap.add_argument("--record-door", default="obj_000")
ap.add_argument("--min-walk-speed", type=float, default=None, help="GrootPlannerController(min_walk_speed=...): the planner speed floor (onboard option; 0 = off). Default (2026-11-28): config/robot_runtime.yaml groot.min_walk_speed (0.3), the robot's value. SONIC steps in place below ~0.3 m/s")
ap.add_argument("--costmap-corridor", default="", choices=("", "inflated", "footprint"), help="RunnerConfig.costmap_corridor override (onboard option)")
ap.add_argument("--nav-permit", action="store_true", help="Move commands are confirmed with accept_relaxations (the operator's nav permit)")
ap.add_argument("--cameras", default="", help="comma list of rig cameras to render (default: all in sensor_mounts.yaml); the scenarios read only d435")
ap.add_argument("--localizer-drift", default="", help="sim parity: 'm,rad' random-walk drift per sqrt(s) on the stand-in localizer (default: truth + white noise only)")
ap.add_argument("--lidar-mount", default=os.environ.get("HUMANOID_ARC_LIDAR_MOUNT", "inverted"), choices=("inverted", "upright"), help="simulated Mid-360 mount: inverted = the real robot (vertical FOV ~-52..+7 deg, default); upright = the asset (-7..+52)")
args, _ = ap.parse_known_args()
os.environ["HUMANOID_ARC_LIDAR_MOUNT"] = args.lidar_mount

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("run_scenarios", lidar=True)

STAND_INS = {"locomotion": "NVIDIA AGILE lower-body policy behind the SONIC planner interface (isaac/standin.py), lockstep in-process link",
             "detector": "simulator segmentation behind the SemanticsModel interface (no YOLO weights on this machine)",
             "localizer": "simulator ground truth + 5 mm / 3 mrad white noise behind the Localizer interface (DLIO not run)",
             "jev": "FakeJev (placeholder API schema)", "lidar": "40-line approximation of the Mid-360 rosette, 2 slices per frame"}


def main() -> dict:
    from humanoid_arc_bme.isaac.scenarios import BOUNDS, Bench

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sonic = args.controller == "sonic"
    bench = Bench(args.scene, out.with_suffix("").as_posix() + "_runlog", seed=args.seed, guard=args.guard, record_dir=args.record,
                  controller=args.controller, deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld, realtime=sonic,
                  localizer_drift=tuple(float(v) for v in args.localizer_drift.split(",")) if args.localizer_drift else None, min_walk_speed=args.min_walk_speed,
                  costmap_corridor=args.costmap_corridor or None, nav_permit=args.nav_permit,
                  cameras=tuple(args.cameras.split(",")) if args.cameras else None)
    rec = []
    if args.record_npy:
        import numpy as np
        dobj = bench._door_objects()[args.record_door]

        def _rec(_s):
            pz, qz = bench.robot.art.get_world_poses()
            da = bench.door_angle(dobj)
            rec.append(np.concatenate([[bench.sim.t], np.asarray(pz[0], float), np.asarray(qz[0], float), np.asarray(bench.robot.art.get_joint_positions()[0], float), [0.0 if da is None else da]]))
        bench.sim.every(0.05, _rec)
    if args.controller == "wbc":
        STAND_INS["locomotion"] = "NVIDIA Decoupled WBC (Balance/Walk.onnx legs, arms straight to the motors; isaac/wbc.py), lockstep in-process link"
    rep = {"scene": bench.man["scene_id"], "seed": bench.man.get("seed"), "profile": bench.man.get("profile"), "bounds": BOUNDS, "stand_ins": STAND_INS, "guard_profile": args.guard, "controller": args.controller,
           "home": [round(v, 3) for v in bench.home], "args": vars(args), "scenarios": {}}
    for k in args.only.split(","):
        rep["scenarios"].update(bench.run_all((k,)))
        rep["timing"] = bench.timing()
        rep["starts"] = bench.start_log                                  # every reset: transient after the hold release, fallen, tilt
        out.write_text(json.dumps(rep, indent=1, default=str))
        r = rep["scenarios"][k]
        print("SCENARIO", k, "na" if r.get("na") else "PASS" if r["pass"] else "FAIL", r.get("reason", ""), f"({r['sim_s']} s sim, {r['wall_s']} s wall)", flush=True)
    if args.record_npy:
        import numpy as np
        np.save(args.record_npy, np.array(rec))
    rep["complete"] = True
    out.write_text(json.dumps(rep, indent=1, default=str))
    return rep


FAILED = False
try:
    r = main()
    print("SCENARIOS_DONE", json.dumps({k: ("na" if v.get("na") else v["pass"]) for k, v in r["scenarios"].items()}), json.dumps(r["timing"]), flush=True)
except Exception:
    print("SCENARIOS_TRACEBACK", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
