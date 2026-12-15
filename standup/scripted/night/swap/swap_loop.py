"""End-to-end pipeline loop in Isaac Sim (G1 29 DoF + Dex3), one instance = one process = one robot, several cycles.

One cycle:
  1. robot lies on its back or face down (cycle 0: random; later: wherever the previous fall left it);
  2. scripted get-up (runner/getup_scripted.py ScriptedRunner, robot-side code, unchanged): getup_back_v3, or getup_front_v3b (rolls to the back);
  3. hand-over to the REAL, patched SONIC deploy (gate file + ZMQ start, as handover_runner.py);
  4. a fixed text command is accepted and executed: walk to the cup on table 1, pick it up (SIM SHORTCUT: attach), walk towards table 2;
  5. mid-walk a trip (floor bar, or a push impulse as fallback);
  6. the fall guard (fall_guard.py, final_spec_v3.json, 50 Hz from lowstate only) pre-empts SONIC: the harness stops forwarding SONIC's
     rt/lowcmd to the motors (mux) and sends SONIC the ZMQ stop; the guard drives motors + Dex3 fingers;
  7. settle, kill the deploy, spawn a fresh GATED deploy, next cycle starts from step 2 where the robot lies.
Scored from simulator truth per cycle (see CycleScore / the JSON written to --out).

SIM-ONLY SHORTCUTS are listed in PIPELINE.md next to this file (and in the "shortcuts" key of the output).
Run: night/pipeline/run_instance.sh  (see PIPELINE.md).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import re
import sys
import threading
import time
import traceback
from pathlib import Path

TREE = Path(__file__).resolve().parents[4]
STANDUP = TREE / "standup"
SCR = STANDUP / "scripted"
RUNDIR = STANDUP / "runner"
HANDOVER = STANDUP / "handover"
PIPE = Path(__file__).resolve().parent.parent / "pipeline"
DATA = Path(os.environ.get("ARC_DATA_DIR", __import__("os").environ["ARC_DATA_DIR"]))

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--deploy-dir", default=os.environ.get("DEPLOY", ""))
ap.add_argument("--deploy-ld", default=os.environ.get("LDP", ""))
ap.add_argument("--out", required=True)
ap.add_argument("--cycles", type=int, default=3, help="full cycles; one extra get-up-only cycle follows (scores 'recovered' of the last one)")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--first-pose", default="rand", choices=["rand", "back", "front"])
ap.add_argument("--ramp", type=float, default=0.5)
ap.add_argument("--plane", action="store_true", help="swap harness: flat floor = the house floors lose their collision and a 100 m x 100 m static slab with its top at z = 0 replaces them")
ap.add_argument("--extra-colliders", action="store_true", help="swap harness: add the colliders the G1 USD lacks (night/isaac_common/colliders.py) before the first physics step")
ap.add_argument("--stand-s", type=float, default=10.0, help="swap harness: seconds stood under SONIC after the first SONIC command")
ap.add_argument("--back-plan", default="v3", choices=["v3", "v9", "candA9", "v3f", "i1", "i2", "i2r", "i3", "i3b", "i3c", "i4a", "i4b", "i4c", "i2h"], help="supine get-up plan (v9/candA9 = the plans that passed in Isaac / on the robot)")
ap.add_argument("--idle-facing", default="frame0", choices=["frame0", "chase"], help="swap harness: planner facing sent in the stand window after 1.6 s; chase = old bug (robot spins), frame0 = hold the start heading")
ap.add_argument("--front-plan", default="v3b", choices=["v3b", "v3r", "v2b"])
ap.add_argument("--getup-timeout", type=float, default=75.0)
ap.add_argument("--warmup-s", type=float, default=100.0, help="wall seconds of deploy warm-up before cycle 0 (Kit + first deploy load starve the CPU)")
ap.add_argument("--no-warmup", action="store_true")
ap.add_argument("--fg-spec", default=str(SCR / "night/fall/final_spec_v3.json"))
ap.add_argument("--no-fg", action="store_true", help="control: no fall guard (SONIC keeps writing; the robot falls under SONIC)")
ap.add_argument("--trip", default="bar+push", choices=["bar", "push", "bar+push", "none"])
ap.add_argument("--command", default="pick up the cup from table one and put it on table two")
ap.add_argument("--speed", type=float, default=0.45, help="commanded walking speed (m/s, planner slow-walk)")
ap.add_argument("--heading-offset", type=float, default=float(os.environ.get("PIPE_HEADING_OFFSET", "nan")), help="deploy heading frame minus world yaw (rad); nan = robot yaw at SONIC start is the deploy's frame origin")
ap.add_argument("--zmq-out-port0", type=int, default=5671)
ap.add_argument("--stream", type=int, default=0, help="WebRTC signalling port (same number used for the media port); 0 = headless without streaming")
ap.add_argument("--front-teleport", action="store_true", help="a robot that landed face down is turned onto its back by teleport instead of running the front plan (the front plan does not work in Isaac)")
ap.add_argument("--getup-retries", type=int, default=1, help="extra scripted get-up attempts from where the robot lies, before the fallback")
ap.add_argument("--teleport-fallback", action="store_true", help="when the get-ups from the landed pose fail, rotate the robot onto its back in place (teleport, sim-only) and try once more, so the later stages are still exercised")
ap.add_argument("--push-dv", type=float, nargs=2, default=[1.4, 2.0], help="push impulse as a horizontal velocity step of the whole robot (m/s); 35 kg x 1.4-2.0 = 49-70 N s")
ap.add_argument("--getup-only", action="store_true", help="only get-up + hand-over + 5 s stand per cycle, from a freshly spawned lying pose each time (random back/front unless --first-pose)")
ap.add_argument("--stand-start", action="store_true", help="fall-guard tuning mode: no get-up; every cycle starts with the robot placed standing (teleport, sim-only) in the get-up end pose and handed to SONIC the same way (gate + start). Cycles are ~3x faster")
ap.add_argument("--fg-cfg-json", default="", help="JSON dict merged over the spec's cfg, e.g. '{\"rate_fast\": 1.0, \"tilt_step\": 22}'")
ap.add_argument("--replay", default="", help="fall-guard replay mode: comma-separated run dirs with *_fallstate_k*.npz; every recorded fall is replayed from 0.6 s before the guard fired (open-loop SONIC commands, then the guard) for every variant in --variants-json")
ap.add_argument("--variants-json", default="", help="replay mode: JSON list of {name, spec (path, optional), cfg {..}, poses {class: {joint: value}}}")
ap.add_argument("--tune", default="", help="replay mode: JSON {classes:[0,6], joints:[22..28], pop, gens, sigma, seed}: evolution strategy on those class poses")
ap.add_argument("--replay-pre", type=float, default=0.6)
ap.add_argument("--replay-post", type=float, default=3.0)
ap.add_argument("--stand-push", action="store_true", help="after the hand-over stand under SONIC (cup attached) and push with growing velocity steps (0.5, 0.8, 1.1, 1.4, 1.8 m/s) until the robot falls; no pick-and-place walk")
ap.add_argument("--push-dur", type=float, default=0.0, help="push duration (s): the velocity step is spread evenly over this time (0 = instantaneous step); a hand shove lasts ~0.1-0.3 s")
ap.add_argument("--push-ladder", type=float, nargs="+", default=[0.5, 0.8, 1.1, 1.4, 1.8], help="--stand-push: velocity steps (m/s, x ~35 kg = N s) tried one after the other")
ap.add_argument("--push-dir-set", type=float, nargs="*", default=None, help="--stand-push: push directions in the robot's heading frame (deg, 0 = from behind pushing it forward) to pick from; default uniform")
ap.add_argument("--push-dir-spread", type=float, default=20.0)
ap.add_argument("--back-fallback", default="v9", help="back plan used for the retries after the first back get-up attempt failed (the primary is --back-plan)")
ap.add_argument("--cup-mass", type=float, default=0.0, help="0 = the cup is a kinematic attachment (no mass for the robot); > 0 = a DYNAMIC cup of this mass (kg) held to the right palm by a fixed joint, so carrying loads the arm and changes the dynamics")
ap.add_argument("--no-cup", action="store_true", help="--stand-push: do not attach the cup (carry stays off); for the with/without-object comparison of the push survival")
ap.add_argument("--preempt", default="mux", choices=["mux", "dds-stop", "stop-gate"], help="how the guard takes the motors: mux = the harness's motor driver switches to the guard's command (SONIC keeps writing, ignored; ZMQ stop sent); "
                "stop-gate = the robot design: a patched deploy (SONIC_STOP_GATE_FILE, proposal sonic_stop_gate.patch) stops ALL its output within one writer tick when the file is touched, a second writer (the guard) takes the topics; the gap with no command is measured. "
                "dds-stop = SIGSTOP stopgap: SIGSTOP the deploy process and publish the guard's commands on the same rt/lowcmd DDS topic (+ rt/dex3/*/cmd) from a second writer, no mux anywhere")
ap.add_argument("--selfcol", type=int, default=1, help="robot self-collision (1 = on: needed to see hand/body contacts)")
ap.add_argument("--no-realtime", action="store_true")
ap.add_argument("--exit-after-wall", type=float, default=0.0)
args = ap.parse_args()

sys.path.insert(0, str(HANDOVER))
sys.path.insert(0, str(TREE))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)


def make_app_any():
    if not args.stream:
        from humanoid_arc_bme.isaac.app import make_app
        return make_app("pipeline", lidar=False)
    # WebRTC stream, same kit arguments as night/viz/run_stream.sh + tools/launch.sh --stream (AppLauncher, streaming experience)
    from isaaclab.app import AppLauncher
    ilab = Path(os.environ["ISAACLAB_DIR"])      # the IsaacLab checkout (required)
    asset_root = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1"
    pub = os.environ.get("PUBLIC_IP", "127.0.0.1")
    p = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(p)
    a = p.parse_args(["--headless", "--enable_cameras", "--livestream", "1", "--experience",
                      str(ilab / "_isaac_sim/apps/isaacsim.exp.full.streaming.kit"),
                      "--kit_args", f"--/app/livestream/port={args.stream} --/persistent/isaac/asset_root/default={asset_root} "
                      f"--/app/livestream/publicEndpointAddress={pub} --/app/livestream/fixedHostPort={args.stream} "
                      f"--/app/livestream/publicEndpointPort={args.stream} --/app/livestream/allowResize=true"])
    return AppLauncher(a).app


app = make_app_any()
SHORTCUTS = [
    "grasp = ATTACH: when the robot has stopped within reach of the cup, the cup is moved to the right palm every physics step (kinematic, collisions off); no finger/physics grasp. Release = it stays attached until the cycle ends",
    "arm motion of the pick (reach/lift) is not executed: SONIC keeps its default arm pose while walking; the cup is carried at the right palm",
    "the spoken/text command is parsed by a regex grammar in this script (sim-only), the plan (waypoints) comes from the generated room's free space (ground-truth obstacles), the walker uses ground-truth pose",
    "tables and cup are scratch objects added to the generated room (the room has no pickable object); the cup is teleported back to table 1 at the end of every cycle",
    "mux: the harness (read_cmd) stops forwarding SONIC's rt/lowcmd when the guard fires and sends SONIC the ZMQ stop (3x, as the runner's request_stop); on the robot a real command mux/relay or the deploy's own stop is needed (one-writer rule); SONIC's DDS publisher is not silenced",
    "push impulse = instantaneous root velocity change (J/m) instead of a force over 50-300 ms",
    "if the robot lands in a pose neither back nor front get-up applies to (on its side, kneeling, propped), it is rotated in place onto its back (teleport), counted as 'reset_teleport'",
    "the hand-over start pose, friction/torso-mass/PD randomisation are those of handover_runner.py; Isaac PhysX contact reports (self-collision enabled here) provide hand contacts",
]
R2 = math.sqrt(0.5)


def main() -> dict:
    import numpy as np

    import handover_common as HC  # noqa: F401  (FinishedCheck is used by the runner's own checks; imported for parity)
    from humanoid_arc_bme.isaac import scene as SC
    from humanoid_arc_bme.isaac.lowlevel import LowCmd
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.onboard.runtime.groot_controller import build_command_message, build_planner_message

    rng_master = np.random.default_rng(args.seed)
    run_dir = Path(args.out).parent
    run_dir.mkdir(parents=True, exist_ok=True)
    tag = Path(args.out).stem

    def setup_hook(b):
        from isaacsim.core.api.objects import DynamicCuboid, DynamicCylinder
        far = np.array([60.0, 60.0, 1.0])
        b.tableA = DynamicCuboid("/World/TableA", position=far, scale=np.array([0.6, 0.6, 0.68]), mass=40.0, color=np.array([0.55, 0.4, 0.3]))
        b.tableB = DynamicCuboid("/World/TableB", position=far + 2, scale=np.array([0.6, 0.6, 0.68]), mass=40.0, color=np.array([0.3, 0.4, 0.55]))
        b.cup = DynamicCylinder("/World/Cup", position=far + 4, radius=0.04, height=0.10, mass=0.3, color=np.array([0.9, 0.1, 0.1]))
        b.bar = DynamicCuboid("/World/TripBar", position=far + 6, scale=np.array([0.9, 0.05, 0.12]), mass=5.0, color=np.array([0.9, 0.6, 0.1]))
        if args.plane:
            from isaacsim.core.api.objects import FixedCuboid
            FixedCuboid("/World/FlatFloor", position=np.array([0.0, 0.0, -0.5]), scale=np.array([100.0, 100.0, 1.0]), color=np.array([0.5, 0.5, 0.5]))
        from pxr import UsdPhysics
        for o in (b.tableA, b.tableB, b.bar):
            UsdPhysics.RigidBodyAPI(o.prim).GetKinematicEnabledAttr().Set(True)
        from pxr import PhysxSchema
        import omni.usd as _ou
        if args.extra_colliders:
            sys.path.insert(0, str(SCR / "night/isaac_common"))
            import colliders as _col
            print("[swap] extra colliders:", {k: (len(v) if hasattr(v, "__len__") else v) for k, v in _col.add_extra_colliders(_ou.get_context().get_stage(), b.robot.prim_path).items()}, flush=True)
        n_cr = 0
        for p in _ou.get_context().get_stage().Traverse():                 # contact reports on the robot's rigid bodies (before the physics views exist)
            if str(p.GetPath()).startswith(b.robot.prim_path) and p.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.0)
                n_cr += 1
        print("[pipe] contact reports on", n_cr, "robot bodies", flush=True)

    bench = Bench(args.scene, str(run_dir / (tag + ".bench")), realtime=not args.no_realtime, controller="sonic", role="physics",
                  deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld, defer_boot=True, setup_hook=setup_hook, seed=args.seed)
    sim, robot, deploy = bench.sim, bench.robot, bench.deploy
    art = robot.art
    from isaacsim.core.prims import RigidPrim
    RP = {n: RigidPrim(f"/World/{n}") for n in ("TableA", "TableB", "Cup", "TripBar")}

    def setp(name, pos, quat=(1, 0, 0, 0), vel=False):
        RP[name].set_world_poses(np.asarray(pos, float)[None], np.asarray(quat, float)[None])
        if vel:
            RP[name].set_velocities(np.zeros((1, 6)))

    # self collisions on (needed to see hand/body contacts)
    try:
        art.set_enabled_self_collisions(np.array([bool(args.selfcol)]))
    except Exception as e:  # noqa: BLE001
        print("[pipe] set_enabled_self_collisions failed", e, flush=True)
    sc_on = bool(np.asarray(art.get_enabled_self_collisions()).ravel()[0])
    print("[pipe] self collisions enabled:", sc_on, flush=True)

    # ---------------------------------------------------------------- randomisation setup (as handover_runner.py)
    import socket as _so
    import subprocess as _sp
    from pxr import PhysxSchema, Sdf, UsdPhysics, UsdShade
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    zport0 = [args.zmq_out_port0]

    def _free_port():
        for p in range(zport0[0], zport0[0] + 200):
            with _so.socket() as s_:
                try:
                    s_.bind(("0.0.0.0", p))
                    zport0[0] = p + 1
                    return p
                except OSError:
                    continue

    _orig_popen = _sp.Popen

    class _Popen(_orig_popen):
        def __init__(self, argv, *a, **kw):
            if isinstance(argv, list) and argv and str(argv[0]).endswith("g1_deploy_onnx_ref"):
                p = _free_port()
                argv = list(argv) + ["--zmq-out-port", str(p)]
            super().__init__(argv, *a, **kw)
    _sp.Popen = _Popen
    mat = UsdShade.Material.Define(stage, Sdf.Path("/World/RandFloorMat"))
    mapi = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    mapi.CreateStaticFrictionAttr(1.0)
    mapi.CreateDynamicFrictionAttr(1.0)
    mapi.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr().Set("min")
    # bind to the scene + robot colliders but NOT to the cup (attached object; collisions off while carried)
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.CollisionAPI) and not str(p.GetPath()).startswith("/World/Cup"):
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
    if args.plane:
        _nf = 0
        for p in stage.Traverse():
            if "/floors/" in str(p.GetPath()).lower() and p.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Set(False)
                _nf += 1
        print("[swap] flat floor: house floor colliders disabled:", _nf, flush=True)
    bn = list(art.body_names)
    ti = bn.index("torso_link")
    m0 = np.asarray(art.get_body_masses()).reshape(-1)

    # ---------------------------------------------------------------- contact reports (hands)
    HAND_L = [n for n in bn if "hand" in n or "wrist" in n]
    contacts = {"hand_floor": 0, "hand_self": 0, "obj_floor": 0, "hand_floor_pairs": {}, "hand_self_pairs": {}, "on": False, "n_events": 0}
    robot_root = robot.prim_path
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    def side_chain(n):
        return "left" if n.startswith("left") else "right" if n.startswith("right") else ""

    def on_contact(headers, data):
        if not contacts["on"]:
            return
        for h in headers:
            try:
                if h.type.name.endswith("LOST"):
                    continue
            except Exception:  # noqa: BLE001
                pass
            contacts["n_events"] += 1
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            n0, n1 = a0.split("/")[-1], a1.split("/")[-1]
            r0, r1 = a0.startswith(robot_root), a1.startswith(robot_root)
            for (na, ra, nb, rb, pb) in ((n0, r0, n1, r1, a1), (n1, r1, n0, r0, a0)):
                if not (ra and na in HAND_L):
                    continue
                if not rb:
                    if "/Cup" in pb:
                        continue
                    low = pb.lower()
                    if "table" in low:
                        continue
                    k = na + "|" + "/".join(pb.split("/")[-3:])
                    if "/floors/" in low:
                        contacts["hand_floor"] += 1
                        contacts["hand_floor_pairs"][k] = contacts["hand_floor_pairs"].get(k, 0) + 1
                    else:
                        contacts["hand_other"] = contacts.get("hand_other", 0) + 1       # walls, doors, furniture (not the floor)
                        contacts.setdefault("hand_other_pairs", {})[k] = contacts.setdefault("hand_other_pairs", {}).get(k, 0) + 1
                elif nb != na and not (nb in HAND_L and side_chain(nb) == side_chain(na)) and not (side_chain(nb) == side_chain(na) and ("elbow" in nb or "wrist" in nb)):
                    contacts["hand_self"] += 1
                    k = na + "|" + nb
                    contacts["hand_self_pairs"][k] = contacts["hand_self_pairs"].get(k, 0) + 1
    contact_sub = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)

    # ---------------------------------------------------------------- runner imports (robot-side code)
    sys.path.insert(0, str(RUNDIR))
    sys.path.insert(0, str(SCR))
    sys.path.insert(0, str(SCR / "night/fall"))
    import getup_runner as G
    import getup_scripted as GS
    from sonic_start import SonicStarter, ZmqTransport
    import fall_guard as FG
    from player_core import JOINT_RANGE  # noqa: F401
    JOINT_LO, JOINT_HI = JOINT_RANGE[:, 0] + 0.02, JOINT_RANGE[:, 1] - 0.02
    _BACK = {"v3": ("getup_back_v3.npz", "layout_scripted_g1_back_v3.yaml"), "v3f": ("getup_back_v3f.npz", "layout_scripted_g1_back_v3f.yaml"),
             "v9": ("getup_v9.npz", "layout_scripted_g1.yaml"), "i1": ("getup_back_i1.npz", "layout_scripted_g1_back_i1.yaml"), "i2": ("getup_back_i2.npz", "layout_scripted_g1_back_i2.yaml"), "i2r": ("getup_back_i2.npz", "layout_scripted_g1_back_i2r.yaml"),
             "i3": ("getup_back_i3.npz", "layout_scripted_g1_back_i3.yaml"), "i3b": ("getup_back_i3b.npz", "layout_scripted_g1_back_i3b.yaml"), "i3c": ("getup_back_i3c.npz", "layout_scripted_g1_back_i3c.yaml"),
             "i4a": ("getup_back_i4a.npz", "layout_scripted_g1_back_i4a.yaml"), "i4b": ("getup_back_i4b.npz", "layout_scripted_g1_back_i4b.yaml"), "i4c": ("getup_back_i4c.npz", "layout_scripted_g1_back_i4c.yaml"), "candA9": ("getup_candA9.npz", "layout_scripted_g1_candA9.yaml"),
             "i2h": ("getup_back_i2h.npz", "layout_scripted_g1_back_i2h.yaml")}
    _FRONT = {"v3b": ("getup_front_v3b.npz", "layout_scripted_g1_front_v3b.yaml"), "v3r": ("getup_front_v3r.npz", "layout_scripted_g1_front_v3r.yaml"),
              "v2b": ("getup_front_v2b.npz", "layout_scripted_g1_front_v2b.yaml")}
    PLANS = {"back": (str(SCR / "traj" / _BACK[args.back_plan][0]), str(RUNDIR / _BACK[args.back_plan][1])),
             "front": (str(SCR / "traj" / _FRONT[args.front_plan][0]), str(RUNDIR / _FRONT[args.front_plan][1])),
             "back9": (str(SCR / "traj" / _BACK[args.back_fallback][0]), str(RUNDIR / _BACK[args.back_fallback][1]))}
    LOADED = {}
    for k_, (tp, lp) in PLANS.items():
        tr_, probs_, sha_ = GS.load_checked(tp)
        pin_ = (G.load_layout(lp).scripted or {}).get("traj_sha256")
        print(f"[pipe] plan {k_}: sha ok {pin_ == sha_}, problems {probs_}", flush=True)
        LOADED[k_] = tr_
    spec = json.load(open(args.fg_spec))
    if args.fg_cfg_json:
        spec["cfg"] = dict(spec.get("cfg") or {}, **json.loads(args.fg_cfg_json))

    def make_guard():
        pl = LOADED["back"]
        return FG.FallGuard(cfg=spec.get("cfg"), poses=spec.get("poses"), com_b=np.asarray(pl["com_b"][-1]), e_nom=np.asarray(pl["e_ref"][-1]))

    guard = make_guard()
    try:
        deploy.tx._sock.close(0)
    except Exception as e:  # noqa: BLE001
        print("[pipe] could not close the harness ZMQ sender:", e, flush=True)

    # ---------------------------------------------------------------- Isaac link for the runner (copy of handover_runner.IsaacLink)
    class IsaacLink:
        can_command = True

        def __init__(self):
            self.cv = threading.Condition()
            self.s = None
            self.clock = 0.0
            self.cmd = None
            self.published = 0
            self.foreign = 0
            self.waiting_until = None
            self.stop_flag = False
            self.done = False
            self.keys = []

        def now(self):
            return self.clock

        def feed(self, obs, t, tick):
            with self.cv:
                self.s = G.Sample(t=t, q=obs["q"].copy(), dq=obs["dq"].copy(), tau=np.zeros(29), quat=obs["quat"].copy(), gyro=obs["gyro"].copy(),
                                  acc=np.asarray(obs["accel"], float).copy(), tick=tick, temp=np.full(29, 35.0), err=np.zeros(29, int))
                self.clock = t
                self.cv.notify_all()
                w0 = time.time()
                while not self.stop_flag and not self.done and (self.waiting_until is None or self.waiting_until <= t + 1e-9) and time.time() - w0 < 2.0:
                    self.cv.wait(0.05)

        def sleep_until(self, t):
            with self.cv:
                self.waiting_until = t
                self.cv.notify_all()
                while not self.stop_flag and self.clock + 1e-9 < t:
                    self.cv.wait(0.05)

        def end(self):
            return self.stop_flag

        def latest(self):
            return self.s

        def foreign_lowcmd(self):
            return self.foreign

        def poll_keys(self):
            out = [k_ for (tk, k_) in self.keys if tk <= self.clock]
            self.keys = [(tk, k_) for (tk, k_) in self.keys if tk > self.clock]
            return out

        def publish(self, cmd):
            self.cmd = cmd
            self.published += 1

        def close(self):
            pass

    _ATT = {}

    class RunnerCtrl:
        def __init__(self, k, plan, gate, dlog):
            tp, lp = PLANS[plan]
            self.plan = plan
            self.link = IsaacLink()
            self.starter = SonicStarter(ZmqTransport(deploy.port, "127.0.0.1"))
            self.starter.start()
            GS.ScriptedRunner.traj = LOADED[plan]
            _n = _ATT.get(k, 0); _ATT[k] = _n + 1
            self.log_path = str(run_dir / f"{tag}_runner_k{k}{'' if _n == 0 else '_a%d' % _n}.npz")
            self.r = GS.ScriptedRunner(G.load_layout(lp), None, self.link, live=True, handover=True, log_path=self.log_path, verbose=bool(os.environ.get('PIPE_VERBOSE')),
                                       gate_file=gate, sonic_log=dlog, starter=self.starter, reposition="off")
            # the runner starts reading the deploy's log at the file size it has when the runner is built; our deploy was spawned (fresh log) before
            # the runner was built, so read from the start (the log of this cycle only; nothing stale in it)
            self.r._log_off, self.r._log_ino = 0, None
            if plan == "front":
                # the v3b layout file has no scripted.start_pose, so the runner's precheck refuses a face-down robot ("not face up"). The
                # face-down start is what the plan is for, so declare it the way layout_scripted_g1_front_v1b.yaml does (sim-only workaround).
                self.r.lay.scripted = dict(self.r.lay.scripted or {}, start_pose="prone")
            self.th = None
            self.t_tick = 0
            self.code = None
            self.precheck = None
            self.last = None
            self.starter_stopped = False

        def _run(self):
            try:
                self.code = self.r.run()
            except Exception as e:  # noqa: BLE001
                self.code = f"exception {e!r}"
                traceback.print_exc()
            finally:
                self.link.done = True

        def step(self, obs):
            self.t_tick += 20
            if self.th is None:
                with self.link.cv:
                    self.link.s = G.Sample(t=obs["t"], q=obs["q"].copy(), dq=obs["dq"].copy(), tau=np.zeros(29), quat=obs["quat"].copy(), gyro=obs["gyro"].copy(),
                                           acc=np.asarray(obs["accel"], float).copy(), tick=self.t_tick, temp=np.full(29, 35.0), err=np.zeros(29, int))
                    self.link.clock = obs["t"]
                self.precheck = self.r.precheck(self.link.latest(), 500.0, foreign_since=0)
                print("[runner] precheck:", self.precheck or "ok", flush=True)
                if self.precheck:
                    return None
                self.th = threading.Thread(target=self._run, daemon=True)
                self.th.start()
                with self.link.cv:
                    w0 = time.time()
                    while self.link.waiting_until is None and time.time() - w0 < 2.0:
                        self.link.cv.wait(0.05)
            else:
                self.link.feed(obs, obs["t"], self.t_tick)
            c = self.link.cmd
            if c is None:
                return self.last
            self.last = {"q": np.asarray(c.q, float), "kp": np.asarray(c.kp, float), "kd": np.asarray(c.kd, float)}
            return self.last

        def stop_starter_thread(self):
            """After the start messages are done: our own planner stream replaces the starter's IDLE stream (the PUB socket is kept)."""
            if not self.starter_stopped:
                self.starter_stopped = True
                self.starter._stop.set()
                if self.starter._th is not None:
                    self.starter._th.join(1.0)

        def finish(self):
            self.link.stop_flag = True
            with self.link.cv:
                self.link.cv.notify_all()
            if self.th is not None:
                self.th.join(5.0)
            try:
                self.starter.stop()
            except Exception:  # noqa: BLE001
                pass
            r = self.r
            return {"plan": self.plan, "phase": r.phase, "fault": r.fault, "exit": self.code, "precheck": self.precheck,
                    "done_t": None if r.done_t is None else round(float(r.done_t), 2), "gate_t": r.gate_t,
                    "events": [(round(float(t), 2), m[:160]) for t, m in r.events][-8:], "zmq": self.starter.summary(),
                    "published": self.link.published, "foreign": self.link.foreign}

    # ---------------------------------------------------------------- shared state
    st = {"phase": "idle", "cmd": None, "ref": None, "t_first": None, "ctrl": None, "runner": None, "gate_touched": False,
          "fg_state": "off", "swap": None, "last_sonic_q": None, "mux_guard": False, "tx": None, "hand_cmd": None,
          "carry": False, "push": None, "stop_sent": 0}
    log = []        # 20 Hz truth samples of the current cycle
    acc = {"head": 0.0, "head_series": []}

    # ---------------------------------------------------------------- 50 Hz control callback (runner obs + fall guard)
    # SONIC_HANDOVER_HOLD=1 (deploy hand-over patch v4): the deploy captures the get-up runner's last rt/lowcmd. In this harness the runner's command is applied
    # in-process, so it is ALSO published on rt/lowcmd (as the robot's runner does), marked reserve[0]=77; the sim's own reader drops marked samples.
    HO_PUB = None
    if os.environ.get("SONIC_HANDOVER_HOLD") == "1":
        _hm = bench.link._m
        _hdp = _hm["DomainParticipant"](bench.link.domain)
        _hw = _hm["DataWriter"](_hdp, _hm["Topic"](_hdp, "rt/lowcmd", _hm["LowCmd_"]))
        _hcrc = _hm["CRC"]()
        _orig_newest = bench.link._newest

        def _newest_nomark(topic):
            if topic != "rt/lowcmd":
                return _orig_newest(topic)
            if bench.link._closed:
                return bench.link._last.get(topic), False
            got = [x for x in bench.link._r[topic].take(N=32) if type(x).__name__ != "InvalidSample" and int(x.reserve[0]) != 77]
            if got:
                bench.link._last[topic] = got[-1]
                return got[-1], True
            return bench.link._last.get(topic), False
        bench.link._newest = _newest_nomark

        _stale_after = float(os.environ.get("SWAP_HO_STALE_AFTER_S", "nan"))   # test only (1 cycle): stop publishing the runner's command this many s after the first one -> the deploy's capture is stale (exit 3)

        def HO_PUB(cmd):
            if not math.isnan(_stale_after):
                st.setdefault("ho_t0", sim.t)
                if sim.t - st["ho_t0"] > _stale_after:
                    return
            msg = _hm["D"].unitree_hg_msg_dds__LowCmd_()
            msg.mode_pr, msg.mode_machine = 0, 0
            msg.reserve[0] = 77
            for i in range(29):
                c_ = msg.motor_cmd[i]
                c_.mode, c_.q, c_.dq, c_.tau, c_.kp, c_.kd = 1, float(cmd.q[i]), float(cmd.dq[i]), float(cmd.tau[i]), float(cmd.kp[i]), float(cmd.kd[i])
            msg.crc = _hcrc.Crc(msg)
            _hw.write(msg)
            st["ho_pub_n"] = st.get("ho_pub_n", 0) + 1

    def control_cb(_s):
        if st["phase"] not in ("getup", "handover", "deploy") or sim.state is None:
            return
        ls = sim.state
        obs = {"t": sim.t, "q": np.array(ls.q), "dq": np.array(ls.dq), "quat": np.array(ls.quat), "gyro": np.array(ls.gyro), "accel": np.array(ls.accel)}
        c = st["ctrl"].step(obs)
        if c is None:
            st["cmd"] = None
        else:
            z = np.zeros(29)
            st["cmd"] = LowCmd(np.asarray(c["q"], float), z, z, np.asarray(c["kp"], float), np.asarray(c["kd"], float), None, sim.t)
            if HO_PUB is not None and st["phase"] in ("getup", "handover"):
                HO_PUB(st["cmd"])
        # fall guard: only while SONIC is in control
        if st["phase"] == "deploy" and st["fg_state"] in ("armed", "fired") and not args.no_fg:
            qc = st["last_sonic_q"] if st["last_sonic_q"] is not None else obs["q"]
            out = guard.step(sim.t, obs["q"], obs["dq"], obs["quat"], obs["gyro"], None, qc)
            if out is not None and st["fg_state"] == "armed" and guard.state not in ("armed", "disarmed"):
                st["fg_state"] = "fired"
                st["carry_at_fire"] = float(st["carry"])
                st["swap"] = {"t": sim.t, "reason": guard.reason, "dir": guard.direction}
                st["mux_guard"] = True
                tx = st["tx"]
                if args.preempt == "stop-gate":
                    st["dds_guard"] = True
                    st["gap_log"].clear()
                    t_touch = time.monotonic_ns()
                    Path(st["stop_gate"]).touch()
                    st["swap"]["touch_ns"] = t_touch
                    tx = None
                elif args.preempt == "dds-stop":
                    st["dds_guard"] = True
                    try:
                        os.kill(deploy.child.pid, signal.SIGSTOP)
                        st["swap"]["sigstop_t"] = time.time()
                    except Exception as e:  # noqa: BLE001
                        print("[pipe] SIGSTOP failed", e, flush=True)
                    tx = None
                if tx is not None:
                    for _ in range(3):
                        try:
                            tx.send(build_command_message(False, True, True))
                            st["stop_sent"] += 1
                        except Exception:  # noqa: BLE001
                            pass
                print(f"[pipe] FALL GUARD FIRED t={sim.t:.2f} reason={guard.reason} dir={guard.direction}", flush=True)
            if out is not None and st["fg_state"] == "fired":
                z = np.zeros(29)
                hq = out.get("hand_q")
                hands = None if hq is None else (np.asarray(hq[:7], float), np.asarray(hq[7:], float))
                st["guard_cmd"] = LowCmd(np.asarray(out["q"], float), z, z, np.asarray(out["kp"], float), np.asarray(out["kd"], float), hands, sim.t)
                if st.get("dds_guard"):
                    ctrl_link.write_cmd(st["guard_cmd"])          # the real thing: a second writer on rt/lowcmd while the deploy is frozen

    sim.every(0.02, control_cb)
    orig_read = bench.link.read_cmd
    ctrl_link = None
    if args.preempt in ("dds-stop", "stop-gate"):
        # a second DDS participant on the sim's domain = "another process writing rt/lowcmd" (what the guard process on the robot would be)
        _m = bench.link._m
        _dp2 = _m["DomainParticipant"](bench.link.domain)
        _w = {"rt/lowcmd": _m["DataWriter"](_dp2, _m["Topic"](_dp2, "rt/lowcmd", _m["LowCmd_"])),
              "left": _m["DataWriter"](_dp2, _m["Topic"](_dp2, "rt/dex3/left/cmd", _m["HandCmd_"])),
              "right": _m["DataWriter"](_dp2, _m["Topic"](_dp2, "rt/dex3/right/cmd", _m["HandCmd_"]))}
        _crc = _m["CRC"]()
        gap_log = []                                   # (monotonic ns, marker): every rt/lowcmd sample as the SIM side receives it
        from cyclonedds.core import Listener as _L

        class _Tap(_L):
            def on_data_available(self, reader):
                try:
                    for x in reader.take(N=64):
                        if type(x).__name__ != "InvalidSample":
                            gap_log.append((time.monotonic_ns(), int(x.reserve[0])))
                except Exception:  # noqa: BLE001
                    pass
        _tap_reader = _m["DataReader"](_dp2, _m["Topic"](_dp2, "rt/lowcmd", _m["LowCmd_"]), listener=_Tap())
        st["gap_log"] = gap_log

        class _GuardWriter:
            @staticmethod
            def write_cmd(cmd):
                msg = _m["D"].unitree_hg_msg_dds__LowCmd_()
                msg.mode_pr, msg.mode_machine = 0, 0
                msg.reserve[0] = 1                      # marker for the gap measurement only
                for i in range(29):
                    c = msg.motor_cmd[i]
                    c.mode, c.q, c.dq, c.tau, c.kp, c.kd = 1, float(cmd.q[i]), float(cmd.dq[i]), float(cmd.tau[i]), float(cmd.kp[i]), float(cmd.kd[i])
                msg.crc = _crc.Crc(msg)
                _w["rt/lowcmd"].write(msg)
                for side, q in zip(("left", "right"), cmd.hands if cmd.hands is not None else (None, None)):
                    if q is not None:
                        h = _m["D"].unitree_hg_msg_dds__HandCmd_()
                        for i in range(7):
                            h.motor_cmd[i].mode, h.motor_cmd[i].q = 1, float(q[i])
                        _w[side].write(h)
        ctrl_link = _GuardWriter()

    def read_cmd():
        c = orig_read()
        if st["phase"] in ("getup", "handover") and st["gate_touched"] and c is not None and c is not st["ref"]:
            st["phase"], st["t_first"] = "deploy", sim.t
        if st["phase"] == "deploy" and c is not None and c is not st.get("last_foreign"):
            st["last_foreign"] = c
            st["runner"].link.foreign += 1
            if not st["mux_guard"] and not st.get("dds_guard"):
                st["last_sonic_q"] = np.asarray(c.q, float).copy()
                st["last_sonic_cmd"] = c
        if st["phase"] == "replay":
            return st.get("rcmd")
        if st["phase"] == "getup":
            return st["cmd"]
        if st["phase"] == "handover":
            if st["ref"] is not None and c is not None and c is not st["ref"]:
                st["phase"], st["t_first"] = "deploy", sim.t
                return c
            return st["cmd"]
        if st["phase"] == "deploy":
            if st["mux_guard"] and not st.get("dds_guard"):
                return st.get("guard_cmd")
            return c
        return None
    bench.link.read_cmd = read_cmd

    # ---------------------------------------------------------------- per-physics-step bookkeeping (head accel, carry attach, push)
    HEAD_OFF = np.array([0.0, 0.0, 0.40])        # head centre in the torso_link frame (m), approx. (no head link in the asset)
    hv = {"prev": None, "ser": []}

    def quat_rot(q, v):
        w, x, y, z = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        return R @ v

    palm_i = bn.index("right_hand_palm_link")
    pv = art._physics_view

    def link_pose():
        tf = np.asarray(pv.get_link_transforms())[0]            # (links, 7) pos + quat (xyzw)
        return tf

    PUSH_LADDER = list(args.push_ladder)

    def physics_cb(_s):
        if st.get("hold") is not None:
            if st["phase"] in ("getup", "handover") or (st["phase"] == "deploy" and st["t_first"] is not None and sim.t - st["t_first"] < float(os.environ.get("PIPE_HOLD_AFTER", "1.0"))):
                # --stand-start only: the standing robot is held up by its root (a gantry) until SONIC's first command; the plan's end pose
                # is only balanced by the runner's feedback, so plain PD does not stand
                art.set_world_poses(st["hold"][0], st["hold"][1])
                art.set_velocities(np.zeros((1, 6)))
            else:
                st["hold"] = None
        # head acceleration (finite difference of the head point velocity, 200 Hz)
        if st["phase"] in ("deploy", "handover"):
            try:
                tf = link_pose()
                vel = np.asarray(pv.get_link_velocities())[0]
                q_t = tf[ti, 3:7]
                qwxyz = np.array([q_t[3], q_t[0], q_t[1], q_t[2]])
                r = quat_rot(qwxyz, HEAD_OFF)
                vh = vel[ti, :3] + np.cross(vel[ti, 3:6], r)
                if hv["prev"] is not None:
                    a = np.linalg.norm(vh - hv["prev"]) / sim.dt
                    acc["head"] = max(acc["head"], float(a))
                hv["ser"].append((sim.t, vh.copy()))
                hv["prev"] = vh
            except Exception:  # noqa: BLE001
                pass
        if st["carry"] and args.cup_mass <= 0:
            try:
                tf = link_pose()
                p = tf[palm_i, :3]
                qx = tf[palm_i, 3:7]
                qwxyz = np.array([qx[3], qx[0], qx[1], qx[2]])
                pos = p + quat_rot(qwxyz, np.array([0.10, 0.0, 0.0]))          # palm frame offset (approx. fingers' pocket)
                RP["Cup"].set_world_poses(pos[None], np.array([[1.0, 0, 0, 0]]))
            except Exception:  # noqa: BLE001
                pass
        if st["push"] is not None and sim.t >= st["push"]["t"] and not st["push"].get("done"):
            dur = float(st["push"].get("dur", args.push_dur if "push_dur" not in st["push"] else st["push"]["push_dur"]))
            vel = np.asarray(art.get_velocities())[0].copy()
            if dur <= 1e-6:
                vel[:3] += st["push"]["dv"]
                st["push"]["done"] = True
            else:
                st["push"].setdefault("t_apply0", sim.t)
                vel[:3] += st["push"]["dv"] * (sim.dt / dur)
                if sim.t - st["push"]["t_apply0"] + sim.dt >= dur - 1e-9:
                    st["push"]["done"] = True
            art.set_velocities(vel[None])
            st["push"].setdefault("applied_t", sim.t)
    sim.every(sim.dt, physics_cb)

    # swap harness: minimum link z (floor penetration check; the floor of the house scene is at z = 0)
    ARM_I = [i for i, n in enumerate(bn) if any(k in n for k in ("shoulder", "elbow", "wrist", "hand"))]
    FOOT_I = [i for i, n in enumerate(bn) if "ankle_roll" in n]
    def sample_cb(_s):
        t = robot.truth()
        tf = None
        try:
            tf = link_pose()
        except Exception:  # noqa: BLE001
            pass
        hz = None if tf is None else float(min(tf[[bn.index(n) for n in HAND_L], 2]))
        cup = None
        try:
            cup = [round(float(v), 3) for v in np.asarray(RP["Cup"].get_world_poses()[0][0])]
        except Exception:  # noqa: BLE001
            pass
        lz = None
        if tf is not None:
            lz = {"all": float(tf[:, 2].min()), "arm": float(tf[ARM_I, 2].min()), "foot": float(tf[FOOT_I, 2].min())}
        log.append({"t": round(sim.t, 3), "lz": lz, "p": [round(v, 3) for v in t["pos"]], "yaw": round(t["yaw"], 3), "z": round(t["pos"][2], 3), "tilt": round(t["tilt_deg"], 1),
                    "ph": st["phase"], "fg": st["fg_state"], "hz": None if hz is None else round(hz, 3), "cup": cup})
    sim.every(0.05, sample_cb)

    REC = {"rows": []}
    HR = [bn.index(n) for n in HAND_L if n.startswith("right")]
    HLf = [bn.index(n) for n in HAND_L if n.startswith("left")]

    def rec_cb(_s):
        # 50 Hz full-state record of the walk+fall (while SONIC walks / the guard acts). Row layout (164):
        # 0 t, 1 tilt, 2 guard_fired, 3:6 pelvis pos, 6:10 pelvis quat wxyz, 10:16 root vel (lin, ang; world), 16 min z right hand links, 17 min z left hand links,
        # 18 cup z, 19:48 q, 48:77 dq, 77:106 SONIC q cmd, 106:135 SONIC kp, 135:164 SONIC kd  (the last SONIC command before the guard took over)
        if st["phase"] != "deploy" or st["fg_state"] not in ("armed", "fired") or sim.state is None:
            return
        try:
            tf = link_pose()
            t_ = robot.truth()
            lc = st.get("last_sonic_cmd")
            cup = np.asarray(RP["Cup"].get_world_poses()[0][0])
            vel = np.asarray(art.get_velocities())[0]
            nan29 = np.full(29, np.nan)
            REC["rows"].append(np.concatenate([[sim.t, t_["tilt_deg"], float(st["fg_state"] == "fired")], t_["pos"], t_["quat"], vel, [tf[HR, 2].min(), tf[HLf, 2].min(), cup[2]],
                                               np.asarray(sim.state.q), np.asarray(sim.state.dq),
                                               nan29 if lc is None else np.asarray(lc.q), nan29 if lc is None else np.asarray(lc.kp), nan29 if lc is None else np.asarray(lc.kd)]))
        except Exception:  # noqa: BLE001
            if not REC.get("err"):
                REC["err"] = True
                traceback.print_exc()
    sim.every(0.02, rec_cb)

    # ---------------------------------------------------------------- scene layout (tables, route, trip bar)
    man = bench.man
    obst = bench.obstacles
    sx, sy, _ = SC.spawn_pose(man)

    def plan_layout(rng):
        angs = np.arange(16) * math.pi / 8
        order = rng.permutation(16)
        for ia in order:
            hA = angs[ia]
            for dA in (2.0, 2.4, 1.7):
                PA = np.array([sx + dA * math.cos(hA), sy + dA * math.sin(hA)])
                if SC.clearance(obst, *PA) < 0.9 or SC.free_run(obst, sx, sy, hA, 0.35, max_m=dA) < dA - 0.6:
                    continue
                uA = np.array([math.cos(hA), math.sin(hA)])
                SA = PA - 0.62 * uA
                for ib in rng.permutation(16):
                    hB = angs[ib]
                    for dB in (3.0, 2.6, 3.4):
                        PB = PA + dB * np.array([math.cos(hB), math.sin(hB)])
                        if SC.clearance(obst, *PB) < 0.9:
                            continue
                        uB = (PB - PA) / np.linalg.norm(PB - PA)
                        SB = PB - 0.62 * uB
                        L = float(np.linalg.norm(SB - SA))
                        if L < 2.0:
                            continue
                        hSS = math.atan2(*(SB - SA)[::-1])
                        if SC.free_run(obst, SA[0], SA[1], hSS, 0.4, max_m=L + 0.1) < L:
                            continue
                        # the route must not pass through the tables
                        dmin = min(float(np.linalg.norm(np.array([SA[0] + (SB[0] - SA[0]) * f, SA[1] + (SB[1] - SA[1]) * f]) - PA)) for f in np.linspace(0.3, 1, 15))
                        if dmin < 0.8:
                            continue
                        return {"PA": PA, "PB": PB, "SA": SA, "SB": SB, "hA": hA, "hSS": hSS, "L": L}
        return None

    lay = plan_layout(np.random.default_rng(args.seed))
    if lay is None:
        raise RuntimeError("no table layout found in this room")
    print("[pipe] layout", {k: (np.round(v, 2).tolist() if hasattr(v, "tolist") else round(v, 2)) for k, v in lay.items()}, flush=True)
    setp("TableA", [*lay["PA"], 0.34])
    setp("TableB", [*lay["PB"], 0.34])
    CUP_HOME = np.array([lay["PA"][0], lay["PA"][1], 0.68 + 0.05 + 0.002])

    cj_ref = {}

    def cup_home():
        # the cup waits on table A as a kinematic body (a dynamic one slid off / fell through the scratch table in the first runs);
        # from the pick on it is carried kinematically too, so "object touches the floor" = the carrying hand got to the floor
        UsdPhysics.CollisionAPI(stage.GetPrimAtPath("/World/Cup")).GetCollisionEnabledAttr().Set(False)
        if cj_ref.get("detach"):
            cj_ref["detach"]()
        UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath("/World/Cup")).GetKinematicEnabledAttr().Set(True)
        setp("Cup", CUP_HOME, vel=False)

    cj = {"joint": None}

    def cup_attach():
        """Start carrying: kinematic attach (cup-mass 0) or a dynamic cup of cup_mass kg fixed to the right palm."""
        cup = stage.GetPrimAtPath("/World/Cup")
        UsdPhysics.CollisionAPI(cup).GetCollisionEnabledAttr().Set(False)
        if args.cup_mass <= 0:
            UsdPhysics.RigidBodyAPI(cup).GetKinematicEnabledAttr().Set(True)
            return
        tf = link_pose()
        p = tf[palm_i, :3]
        qx = tf[palm_i, 3:7]
        qwxyz = np.array([qx[3], qx[0], qx[1], qx[2]])
        pos = p + quat_rot(qwxyz, np.array([0.10, 0.0, 0.0]))
        UsdPhysics.RigidBodyAPI(cup).GetKinematicEnabledAttr().Set(False)
        UsdPhysics.MassAPI.Apply(cup).GetMassAttr().Set(float(args.cup_mass))
        RP["Cup"].set_world_poses(pos[None], qwxyz[None])
        try:
            RP["Cup"].set_velocities(np.zeros((1, 6)))
        except Exception:  # noqa: BLE001
            pass
        from pxr import Gf
        if cj["joint"] is None:
            palm_path = next(str(q.GetPath()) for q in stage.Traverse() if str(q.GetPath()).startswith(robot_root) and q.GetName() == "right_hand_palm_link" and q.HasAPI(UsdPhysics.RigidBodyAPI))
            j = UsdPhysics.FixedJoint.Define(stage, "/World/CupJoint")
            j.CreateBody0Rel().SetTargets([palm_path])
            j.CreateBody1Rel().SetTargets(["/World/Cup"])
            j.CreateLocalPos0Attr().Set(Gf.Vec3f(0.10, 0.0, 0.0))
            j.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
            j.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
            j.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
            cj["joint"] = j
        cj["joint"].GetJointEnabledAttr().Set(True)

    def cup_detach():
        if cj["joint"] is not None:
            cj["joint"].GetJointEnabledAttr().Set(False)
        UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath("/World/Cup")).GetKinematicEnabledAttr().Set(True)

    cj_ref["detach"] = cup_detach
    cup_home()
    setp("TripBar", [60, 60, 0.03])

    # ---------------------------------------------------------------- text command (sim-only grammar)
    def parse_command(text):
        m = re.match(r"\s*pick up the (\w+) from table (one|two) and (?:put|place) it on table (one|two)\s*$", text.lower())
        if not m:
            raise ValueError("command not understood: " + text)
        return {"obj": m.group(1), "src": m.group(2), "dst": m.group(3)}
    cmd_parsed = parse_command(args.command)

    # ---------------------------------------------------------------- walker (planner messages over the runner's ZMQ PUB socket)
    def send_planner(mode, movement, facing, speed=-1.0):
        tx = st["tx"]
        if tx is None:
            return
        try:
            tx.send(build_planner_message(mode, movement, facing, speed, -1.0))
        except Exception:  # noqa: BLE001
            pass

    ex = {"state": "off", "t0": 0.0, "dir_off": 0.0, "trip": None, "events": {}, "wp_i": 0}

    def to_frame(th):
        return th + ex["dir_off"]

    def walk_to(target, final_yaw=None, speed=None):
        t = robot.truth()
        p = np.array(t["pos"][:2])
        d = np.asarray(target) - p
        dist = float(np.linalg.norm(d))
        if dist < 0.18:
            return True, dist
        th = math.atan2(d[1], d[0])
        spd = speed or args.speed
        if dist < 0.6:
            spd = max(0.3, min(spd, 0.3 + dist * 0.4))
        yaw_face = th if (final_yaw is None or dist > 0.9) else final_yaw
        send_planner(1, (math.cos(to_frame(th)), math.sin(to_frame(th)), 0.0), (math.cos(to_frame(yaw_face)), math.sin(to_frame(yaw_face)), 0.0), spd)
        return False, dist

    def idle_msg(yaw=None):
        y = robot.truth()["yaw"] if yaw is None else yaw
        send_planner(0, (0, 0, 0), (math.cos(to_frame(y)), math.sin(to_frame(y)), 0.0), -1.0)

    def exec_tick(_s):
        """20 Hz: the command executor (ground-truth walker + scripted pick/trip). Runs only while SONIC is in control and not pre-empted."""
        if st["phase"] != "deploy" or st["tx"] is None:
            return
        if st["mux_guard"]:
            return                                        # the fall guard has the motors: SONIC gets nothing more from us
        s_ = ex["state"]
        t = sim.t
        if s_ == "off":
            return
        if int(round(t * 20)) % 60 == 0:
            tq = robot.truth()
            print(f"[exec] t={t:.1f} {s_} pos=({tq['pos'][0]:.2f},{tq['pos'][1]:.2f}) yaw={tq['yaw']:.2f} tilt={tq['tilt_deg']:.1f} fg={st['fg_state']} cup_z={(log[-1]['cup'][2] if log and log[-1]['cup'] is not None else float('nan')):.2f} carry={st['carry']}", flush=True)
        if s_ == "calib":
            # heading-frame calibration: the deploy interprets facing/movement in its own frame (origin = the robot's yaw at its start). Face
            # "0" in that frame, wait until the robot has turned, and read the world yaw it ends at: that is the frame's offset delta
            # (world = deploy + delta), so a world direction th is commanded as th - delta.
            send_planner(0, (0, 0, 0), (1.0, 0.0, 0.0), -1.0)
            yw = robot.truth()["yaw"]
            ex.setdefault("calib_yaws", []).append((t, yw))
            ys = [y for (tt_, y) in ex["calib_yaws"] if t - tt_ < 1.0]
            spread = max(abs(math.remainder(y - ys[-1], 2 * math.pi)) for y in ys) if ys else 9
            if (t - ex["t0"] > 2.5 and spread < 0.03 and len(ys) > 15) or t - ex["t0"] > 10.0:
                delta = float(math.atan2(np.mean([math.sin(y) for y in ys]), np.mean([math.cos(y) for y in ys])))
                ex["delta"] = delta
                ex["dir_off"] = -delta if math.isnan(args.heading_offset) else args.heading_offset
                ex["events"]["calib_delta"] = round(delta, 3)
                ex["events"]["calib_s"] = round(t - ex["t0"], 1)
                ex["hold_yaw"] = delta
                ex["state"], ex["t0"] = ("spush" if args.stand_push else "stand"), t
                print(f"[exec] heading calibration: delta={delta:.3f} (yaw at SONIC start {ex.get('yaw_start', 0):.3f}), took {t - ex['t0']:.1f}", flush=True)
        elif s_ == "stand":
            idle_msg(ex["hold_yaw"])
            if t - ex["t0"] > 2.0:
                ex["state"], ex["t0"] = "goto_pick", t
                ex["events"]["command_t"] = round(t, 2)
        elif s_ == "goto_pick":
            ok, dist = walk_to(lay["SA"], final_yaw=lay["hA"])
            if ok:
                ex["state"], ex["t0"] = "face_pick", t
        elif s_ == "face_pick":
            idle_msg(lay["hA"])
            if t - ex["t0"] > 2.0:
                ex["state"], ex["t0"] = "pick", t
        elif s_ == "pick":
            idle_msg(lay["hA"])
            tt = robot.truth()
            if t - ex["t0"] > 1.0 and not st["carry"]:
                # reach check on truth: the cup is within reach of the right hand side of the robot
                dcup = math.dist(tt["pos"][:2], [lay["PA"][0], lay["PA"][1]])
                ex["events"]["pick_dist"] = round(dcup, 3)
                if dcup < 0.85:
                    cup_attach()
                    st["carry"] = True
                    ex["events"]["attach_t"] = round(t, 2)
            if t - ex["t0"] > 2.5:
                ex["state"], ex["t0"], ex["cup_z0"] = "goto_place", t, None
                ex["place_start"] = np.array(robot.truth()["pos"][:2])
                ex["events"]["place_walk_t"] = round(t, 2)
        elif s_ == "goto_place":
            tt = robot.truth()
            p = np.array(tt["pos"][:2])
            frac = float(np.dot(p - lay["SA"], lay["SB"] - lay["SA"]) / (lay["L"] ** 2))
            # trip: bar across the route 0.9 m ahead once 35 % of the place walk is done; push fallback 1.2 s after the robot passes it
            if args.trip in ("bar", "bar+push") and ex["trip"] is None and frac > 0.30:
                u = (lay["SB"] - lay["SA"]) / lay["L"]
                ahead = p + u * 0.80
                setp("TripBar", [ahead[0], ahead[1], 0.06], (math.cos(ex["hSS_half"]), 0, 0, math.sin(ex["hSS_half"])))
                ex["trip"] = {"kind": "bar", "t": t, "pos": ahead.tolist(), "u": u, "t_pass": None}
                ex["events"]["trip_t"] = round(t, 2)
                ex["events"]["trip_kind"] = "bar"
            if args.trip == "push" and ex["trip"] is None and frac > 0.30:
                ex["trip"] = {"kind": "push", "t": t, "t_pass": t}
            tr = ex["trip"]
            if tr is not None and st["push"] is None and args.trip in ("push", "bar+push"):
                if tr["kind"] == "bar" and tr.get("t_pass") is None and float(np.dot(p - np.array(tr["pos"]), tr["u"])) > 0.30:
                    tr["t_pass"] = t
                if tr.get("t_pass") is not None and t - tr["t_pass"] > 1.2 and not any(r["tilt"] > 15 for r in log[-20:]):
                    rng_p = ex["rng"]
                    ang = float(rng_p.uniform(-math.pi, math.pi))
                    dv = float(rng_p.uniform(args.push_dv[0], args.push_dv[1]))
                    st["push"] = {"t": t + 0.02, "dv": np.array([dv * math.cos(ang), dv * math.sin(ang), 0.0]), "ang": ang, "dv_ms": dv}
                    ex["events"]["push_t"] = round(t, 2)
                    ex["events"]["trip_kind"] = (ex["events"].get("trip_kind", "") + "+push") if tr["kind"] == "bar" else "push"
            ok, dist = walk_to(lay["SB"], final_yaw=math.atan2(*(lay["PB"] - lay["SB"])[::-1]))
            if ok:
                ex["state"], ex["t0"] = "placed", t
                ex["events"]["arrived_place_t"] = round(t, 2)
        elif s_ == "spush":
            # --stand-push: the robot stands under SONIC (idle planner) carrying the cup; pushes of growing size (velocity step of the whole robot)
            idle_msg()
            if not st["carry"] and not args.no_cup:
                st["carry"] = True
                cup_attach()
                ex["events"]["attach_t"] = round(t, 2)
            npu = ex.get("n_push", 0)
            if npu >= len(PUSH_LADDER):
                if t - ex["t0"] > 3.0 + 4.0 * npu:
                    ex["state"], ex["t0"] = "placed", t
            elif t - ex["t0"] > 3.0 + 4.0 * npu and (st["push"] is None or st["push"].get("done")) and not any(r["tilt"] > 15 for r in log[-20:]):
                if args.push_dir_set:
                    cdeg = float(ex["rng"].choice(args.push_dir_set)) + float(ex["rng"].uniform(-args.push_dir_spread, args.push_dir_spread))
                    ang = robot.truth()["yaw"] + math.radians(cdeg)       # world direction of the push velocity: robot heading + cdeg
                else:
                    ang = float(ex["rng"].uniform(-math.pi, math.pi))
                dv = PUSH_LADDER[npu]
                st["push"] = {"t": t + 0.02, "dv": np.array([dv * math.cos(ang), dv * math.sin(ang), 0.0]), "ang": ang, "dv_ms": dv}
                ex["n_push"] = npu + 1
                ex["events"]["push_t"] = round(t, 2)
                ex["events"].setdefault("push_dvs", []).append(round(dv, 2))
        elif s_ == "placed":
            idle_msg()
            if st["carry"] and t - ex["t0"] > 1.0:
                # place: let go of the cup over table B (sim-only: attach released, cup put down on the table top)
                st["carry"] = False
                cup_detach()
                setp("Cup", [lay["PB"][0], lay["PB"][1], 0.68 + 0.05 + 0.002], vel=False)
                ex["events"]["place_t"] = round(t, 2)
    sim.every(0.05, exec_tick)

    # ---------------------------------------------------------------- helpers
    def qmul(a_, b_):
        w1, x1, y1, z1 = a_
        w2, x2, y2, z2 = b_
        return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

    def lying_quat(pose, yaw, dpitch, roll):
        pt = (-math.pi / 2 if pose == "back" else math.pi / 2) + dpitch
        return qmul(np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]),
                    qmul(np.array([math.cos(pt / 2), 0, math.sin(pt / 2), 0]), np.array([math.cos(roll / 2), 0, 0, math.sin(roll / 2)])))

    sys.path.insert(0, str(STANDUP / "policy"))
    from standup import robot_params as _P
    LYING_Q = np.array(_P.LYING_ANGLES, float)
    PRONE_Q = LYING_Q.copy()
    if os.environ.get("PIPE_PRONE_ARMS", "abd") == "abd":
        PRONE_Q[[16, 23]] = [0.45, -0.45]          # gsim.PRONE_ANGLES: arms abducted, elbows 0.3
        PRONE_Q[[18, 25]] = 0.3
    elif os.environ.get("PIPE_PRONE_ARMS") == "fwd":
        PRONE_Q[[15, 22]] = -0.3                  # shoulders slightly forward-down: arms at the sides, hands by the hips

    def body_R():
        t = robot.truth()
        w, x, y, z = t["quat"]
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

    lim = np.asarray(art.get_dof_limits()).reshape(-1, len(robot.dof_names), 2)[0][robot.i_motor]

    class StandCtrl:
        """--stand-start: holds the get-up end pose with the plan's last gains (the robot stands), then touches the gate like the runner does
        (after 2 s and a ZMQ peer); the same start sender as RunnerCtrl (IDLE planner stream) so SONIC takes over exactly as after a get-up."""
        def __init__(self, k, plan, gate, dlog):
            import types
            tr = LOADED["back"]
            self.q = np.asarray(tr["q_ref"][-1], float)
            self.kp = np.asarray(tr["kp"][-1], float)
            self.kd = np.asarray(tr["kd"][-1], float)
            self.gate = gate
            self.starter = SonicStarter(ZmqTransport(deploy.port, "127.0.0.1"))
            self.starter.start()
            self.link = types.SimpleNamespace(foreign=0, stop_flag=False, published=0)
            self.r = types.SimpleNamespace(fault=None, phase="STAND", done_t=None, gate_t=None, events=[])
            self.th = None
            self.t0 = None
            self.starter_stopped = False

        def step(self, obs):
            if self.t0 is None:
                self.t0 = obs["t"]
            self.n = getattr(self, "n", 0) + 1
            if self.n % 25 == 1 and os.environ.get("PIPE_DEBUG"):
                tq_ = robot.truth()
                print(f"[stand] t={obs['t'] - self.t0:.2f} z={tq_['pos'][2]:.3f} tilt={tq_['tilt_deg']:.1f} gate={Path(self.gate).exists()}", flush=True)
            if obs["t"] - self.t0 > 3.0 and not Path(self.gate).exists() and self.starter.connected():
                Path(self.gate).touch()
            return {"q": self.q, "kp": self.kp, "kd": self.kd}

        def stop_starter_thread(self):
            if not self.starter_stopped:
                self.starter_stopped = True
                self.starter._stop.set()
                if self.starter._th is not None:
                    self.starter._th.join(1.0)

        def finish(self):
            try:
                self.starter.stop()
            except Exception:  # noqa: BLE001
                pass
            return {"plan": "stand", "phase": "STAND", "fault": None, "zmq": self.starter.summary()}

    def spawn_standing(xy, yaw, rng):
        tr = LOADED["back"]
        qa = np.zeros(len(robot.dof_names))
        qa[robot.i_motor] = np.asarray(tr["q_ref"][-1], float)
        st["hold"] = (np.array([[xy[0], xy[1], 0.765]]), np.array([[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]]))
        art.set_world_poses(*st["hold"])
        art.set_velocities(np.zeros((1, 6)))
        art.set_joint_positions(qa[None])
        art.set_joint_velocities(np.zeros((1, len(robot.dof_names))))

    def spawn_lying(pose, xy, yaw, rng):
        qa = np.zeros(len(robot.dof_names))
        base = PRONE_Q if pose == "front" else LYING_Q
        qa[robot.i_motor] = np.clip(base + rng.uniform(-0.15, 0.15, 29), lim[:, 0], lim[:, 1])
        q = lying_quat(pose, yaw, float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.15, 0.15)))
        art.set_world_poses(np.array([[xy[0], xy[1], 0.16]]), q[None])
        art.set_velocities(np.zeros((1, 6)))
        art.set_joint_positions(qa[None])
        art.set_joint_velocities(np.zeros((1, len(robot.dof_names))))

    def spawn_deploy(k):
        dlog = str(run_dir / f"{tag}.k{k}.deploy.log")
        Path(dlog).unlink(missing_ok=True)
        gate = f"/tmp/pipe{os.getpid()}_gate_k{k}"
        for suf in ("", ".status"):
            Path(gate + suf).unlink(missing_ok=True)
        os.environ.pop("SONIC_START_GATE_FILE", None)
        os.environ.pop("SONIC_STANDING_START_RAMP_S", None)
        os.environ["SONIC_STANDING_START_RAMP_S"] = str(args.ramp)
        os.environ["SONIC_START_GATE_FILE"] = gate
        os.environ.pop("SONIC_STOP_GATE_FILE", None)
        if args.preempt == "stop-gate":
            sg = f"/tmp/pipe{os.getpid()}_stopgate_k{k}"
            Path(sg).unlink(missing_ok=True)
            os.environ["SONIC_STOP_GATE_FILE"] = sg
            st["stop_gate"] = sg
        deploy.log = dlog
        deploy._spawn()
        os.environ.pop("SONIC_STOP_GATE_FILE", None)
        return gate, dlog

    def wait_loaded(dlog, timeout=240):
        w0 = time.time()
        while "[start-gate] loaded" not in Path(dlog).read_text(errors="replace") and time.time() - w0 < timeout:
            sim.advance(0.1)
            if deploy.child.poll() is not None:
                return False
        return "[start-gate] loaded" in Path(dlog).read_text(errors="replace")

    def kill_deploy():
        if deploy.child is not None and deploy.child.poll() is None:
            if st.get("dds_guard"):
                deploy.child.kill()                 # a SIGSTOPped process ignores SIGTERM
            else:
                deploy.child.terminate()
            try:
                deploy.child.wait(5)
            except Exception:  # noqa: BLE001
                deploy.child.kill()

    # ---------------------------------------------------------------- warm-up (first deploy load in a process runs the sim at 0.15-0.3 real time)
    if not args.no_warmup:
        Path("/tmp/pipe_gate_warmup_%d" % os.getpid()).unlink(missing_ok=True)
        os.environ["SONIC_START_GATE_FILE"] = "/tmp/pipe_gate_warmup_%d" % os.getpid()
        deploy.log = str(run_dir / f"{tag}.warmup.deploy.log")
        deploy._spawn()
        w0 = time.time()
        while "[start-gate] loaded" not in Path(deploy.log).read_text(errors="replace") and time.time() - w0 < 240 and deploy.child.poll() is None:
            sim._wall0 = None
            sim.advance(0.1)
        while time.time() - w0 < args.warmup_s:
            sim._wall0 = None
            sim.advance(0.5)
        print("[pipe] warm-up done", round(time.time() - w0, 1), flush=True)
        kill_deploy()

    # ---------------------------------------------------------------- replay mode (fall-guard tuning on recorded falls)
    def make_guard_v(var):
        sp = json.load(open(var["spec"])) if var.get("spec") else json.loads(json.dumps(spec))
        cfg_ = dict(sp.get("cfg") or {}, **(var.get("cfg") or {}))
        poses_ = [list(p) for p in sp["poses"]]
        for cls, jd in (var.get("poses") or {}).items():
            for j, v in jd.items():
                poses_[int(cls)][int(j)] = float(v)
        pl = LOADED["back"]
        return FG.FallGuard(cfg=cfg_, poses=poses_, com_b=np.asarray(pl["com_b"][-1]), e_nom=np.asarray(pl["e_ref"][-1]))

    def replay_events():
        out = []
        for d_ in args.replay.split(","):
            for f in sorted(Path(d_).glob("*_fallstate_k*.npz")):
                z = np.load(f)
                rows = z["rows"]
                if not (rows[:, 2] > 0).any() or not (float(z["carry"]) >= 0):
                    continue
                out.append({"file": str(f), "rows": rows, "e0": z["e0"], "carry": float(z["carry"]), "friction": float(z["friction"]) if "friction" in z else None,
                            "dmass": float(z["dmass"]) if "dmass" in z else 0.0, "push": z["push"] if "push" in z else np.full(6, np.nan), "bar": z["bar"] if "bar" in z else np.full(3, np.nan)})
        return out

    def replay_one(ev, var):
        rows = ev["rows"]
        i_f = int(np.argmax(rows[:, 2] > 0))
        n_pre = int(round(args.replay_pre / 0.02))
        i0 = max(0, i_f - n_pre)
        r0 = rows[i0]
        g = make_guard_v(var)
        g.reset()
        g.arm()
        if not np.isnan(ev["e0"]).any():
            g.e0 = np.asarray(ev["e0"], float).copy()
        st.update(carry=bool(ev["carry"] > 0.5), mux_guard=False, guard_cmd=None, last_sonic_q=None, rcmd=None, rfired=False)
        if st["carry"]:
            cup_attach()
        else:
            cup_home()
        if ev.get("friction") is not None:
            mapi.GetStaticFrictionAttr().Set(ev["friction"])
            mapi.GetDynamicFrictionAttr().Set(ev["friction"])
        mm_ = m0.copy()
        mm_[ti] = m0[ti] + ev.get("dmass", 0.0)
        art.set_body_masses(mm_[None])
        bar_ = ev.get("bar")
        if bar_ is not None and not np.isnan(bar_).any():
            setp("TripBar", [bar_[0], bar_[1], 0.06], (math.cos(bar_[2]), 0, 0, math.sin(bar_[2])))
        else:
            setp("TripBar", [60, 60, 0.03])
        pu_ = ev.get("push")
        st["push"] = None
        if pu_ is not None and not np.isnan(pu_).any() and pu_[0] >= r0[0] - 1e-6:
            st["push"] = {"t": None, "t_rel": float(pu_[0] - r0[0]), "dv": np.array(pu_[1:4]), "ang": 0.0, "dv_ms": float(pu_[4]), "dur": float(pu_[5]) if len(pu_) > 5 else 0.0}
        qa = np.zeros(len(robot.dof_names))
        dqa = np.zeros(len(robot.dof_names))
        qa[robot.i_motor] = r0[19:48]
        dqa[robot.i_motor] = r0[48:77]
        art.set_world_poses(r0[3:6][None].copy(), r0[6:10][None].copy())
        art.set_velocities(r0[10:16][None].copy())
        art.set_joint_positions(qa[None])
        art.set_joint_velocities(dqa[None])
        contacts.update(hand_floor=0, hand_self=0, obj_floor=0, hand_floor_pairs={}, hand_self_pairs={}, n_events=0, on=True, hand_other=0, hand_other_pairs={})
        hz_min, cup_min, fired_t, tilt_max = 9.0, 9.0, None, 0.0
        n_post = 0
        i = i0
        t_start = sim.t
        z0 = np.zeros(29)
        if st["push"] is not None:
            st["push"]["t"] = t_start + st["push"]["t_rel"]
        hidx = [bn.index(n) for n in HAND_L]
        while True:
            if not st["rfired"]:
                c_ = rows[min(i, len(rows) - 1)]
                if not np.isnan(c_[77:106]).any():
                    st["rcmd"] = LowCmd(c_[77:106].copy(), z0, z0, c_[106:135].copy(), c_[135:164].copy(), None, sim.t)
                    st["last_sonic_q"] = c_[77:106].copy()
            sim.advance(0.02)
            i += 1
            ls_ = sim.state
            out = g.step(sim.t, np.array(ls_.q), np.array(ls_.dq), np.array(ls_.quat), np.array(ls_.gyro), None, st["last_sonic_q"])
            if not st["rfired"] and out is not None and g.state not in ("armed", "disarmed"):
                st["rfired"] = True
                fired_t = sim.t - t_start
            if st["rfired"] and out is not None:
                hq = out.get("hand_q")
                hands = None if hq is None else (np.asarray(hq[:7], float), np.asarray(hq[7:], float))
                st["rcmd"] = LowCmd(np.asarray(out["q"], float), z0, z0, np.asarray(out["kp"], float), np.asarray(out["kd"], float), hands, sim.t)
                n_post += 1
            try:
                tfp = link_pose()
                hz_min = min(hz_min, float(tfp[hidx, 2].min()))
                cup_min = min(cup_min, float(np.asarray(RP["Cup"].get_world_poses()[0][0])[2]))
            except Exception:  # noqa: BLE001
                pass
            tq = robot.truth()
            tilt_max = max(tilt_max, tq["tilt_deg"])
            if (st["rfired"] and n_post * 0.02 > args.replay_post) or sim.t - t_start > args.replay_pre + 4.0 + args.replay_post:
                break
        contacts["on"] = False
        tq = robot.truth()
        return {"file": Path(ev["file"]).name, "fired": bool(st["rfired"]), "fire_t_rel_s": None if fired_t is None else round(fired_t - (i_f - i0) * 0.02, 3),
                "dir": None if not st["rfired"] else round(float(g.direction), 1), "cls": None if not st["rfired"] else int(round((float(g.direction) % 360) / 45.0)) % 8,
                "hand_floor_n": contacts["hand_floor"], "hand_floor_pairs": dict(list(contacts["hand_floor_pairs"].items())[:6]),
                "dex_floor_n": sum(v for k_, v in contacts["hand_floor_pairs"].items() if "hand_" in k_.split("|")[0]),
                "wrist_floor_n": sum(v for k_, v in contacts["hand_floor_pairs"].items() if "hand_" not in k_.split("|")[0]),
                "hand_self_n": contacts["hand_self"], "hand_min_z": round(hz_min, 3), "cup_min_z": round(cup_min, 3), "carry": bool(ev["carry"] > 0.5),
                "obj_floor": bool(ev["carry"] > 0.5 and cup_min < 0.075), "tilt_max": round(tilt_max, 1), "final_z": round(tq["pos"][2], 3),
                "final_tilt": round(tq["tilt_deg"], 1), "pose": getattr(g, "pose", None), "reason": getattr(g, "reason", None)}

    def tally(pe):
        n = len(pe)
        return {"n": n, "fired": sum(e["fired"] for e in pe), "hands_free": sum(1 for e in pe if e["fired"] and e["hand_floor_n"] == 0),
                "dex_free": sum(1 for e in pe if e["fired"] and e["dex_floor_n"] == 0),
                "dex_obj_free": sum(1 for e in pe if e["fired"] and e["dex_floor_n"] == 0 and not e["obj_floor"]),
                "obj_free": sum(1 for e in pe if e["fired"] and not e["obj_floor"]),
                "both_free": sum(1 for e in pe if e["fired"] and e["hand_floor_n"] == 0 and not e["obj_floor"])}

    def event_cost(e):
        if not e["fired"]:
            return 3.0
        return ((1.0 if e["dex_floor_n"] > 0 else 0.0) + 0.5 * (1.0 if e["wrist_floor_n"] > 0 else 0.0) + (1.0 if e["obj_floor"] else 0.0)
                + 8.0 * max(0.0, 0.06 - e["hand_min_z"]) + 0.3 * min(1.0, e["hand_self_n"] / 20.0))

    def run_replay():
        events = replay_events()
        variants = json.load(open(args.variants_json)) if args.variants_json else [{"name": "base"}]
        print(f"[replay] {len(events)} recorded falls, {len(variants)} variants", flush=True)
        st["phase"] = "replay"
        res = {"events": [e["file"] for e in events], "variants": []}
        for var in variants:
            vr = {"name": var["name"], "var": var, "per_event": [replay_one(ev, var) for ev in events]}
            vr.update(tally(vr["per_event"]))
            print(f"[replay] {var['name']}: {tally(vr['per_event'])}", flush=True)
            res["variants"].append(vr)
            Path(args.out).write_text(json.dumps({"args": vars(args), "replay": res, "partial": True}, default=str))
        if args.tune:
            res["tune"] = run_tune(events, variants[0], res)
        return {"args": vars(args), "replay": res}

    def run_tune(events, base_var, res):
        """(mu, lambda) evolution strategy over the arm joints of some classes; falls are split train/test by index parity (test never used for selection)."""
        tc = json.loads(args.tune)
        classes, joints = tc.get("classes", [0, 6]), tc.get("joints", list(range(22, 29)))
        pop, gens, sigma = tc.get("pop", 8), tc.get("gens", 6), tc.get("sigma", 0.3)
        rng_t = np.random.default_rng(tc.get("seed", 0))
        base_pe = res["variants"][0]["per_event"]
        # events whose baseline class is in `classes` (the replay's own direction estimate); the rest only checked for side effects
        idx_in = [i for i, e in enumerate(base_pe) if e["fired"] and e["cls"] in classes]
        train = [i for i in idx_in if i % 2 == 0]
        test = [i for i in idx_in if i % 2 == 1]
        print(f"[tune] classes {classes} events in class {len(idx_in)} train {len(train)} test {len(test)}", flush=True)
        sp0 = json.load(open(base_var["spec"])) if base_var.get("spec") else spec
        x0 = np.array([[sp0["poses"][c][j] for j in joints] for c in classes], float).ravel()
        lo = np.array([JOINT_LO[j] for j in joints] * len(classes)); hi = np.array([JOINT_HI[j] for j in joints] * len(classes))

        def var_of(x):
            xs = x.reshape(len(classes), len(joints))
            return {"name": "tune", "spec": base_var.get("spec"), "cfg": base_var.get("cfg"),
                    "poses": {str(c): {str(j): float(xs[ci, ji]) for ji, j in enumerate(joints)} for ci, c in enumerate(classes)}}

        lam = float(tc.get("travel", 0.05))
        cls_of = {i: base_pe[i]["cls"] for i in idx_in}

        def travel(x, ids):
            # mean |class pose - arm angle at the recorded fire| over the events of the class (rad per joint): the arm has only ~0.3 s
            xs = x.reshape(len(classes), len(joints))
            out = []
            for i in ids:
                rws = events[i]["rows"]
                qf = rws[int(np.argmax(rws[:, 2] > 0)), 19:48][joints]
                out.append(float(np.mean(np.abs(xs[classes.index(cls_of[i])] - qf))))
            return float(np.mean(out)) if out else 0.0

        def cost_on(x, ids):
            v = var_of(x)
            return float(np.mean([event_cost(replay_one(events[i], v)) for i in ids])) + lam * travel(x, ids) if ids else 0.0
        mean = x0.copy()
        best = (cost_on(x0, train), x0.copy())
        print(f"[tune] baseline train cost {best[0]:.3f}", flush=True)
        hist = [{"gen": 0, "best_train": best[0], "x": best[1].tolist()}]
        for g_ in range(1, gens + 1):
            cand = [np.clip(mean + sigma * rng_t.standard_normal(len(mean)), lo, hi) for _ in range(pop)]
            sc_ = [cost_on(x, train) for x in cand]
            order = np.argsort(sc_)
            mu = max(2, pop // 3)
            mean = np.mean([cand[i] for i in order[:mu]], axis=0)
            if sc_[order[0]] < best[0]:
                best = (sc_[order[0]], cand[order[0]].copy())
            sigma *= 0.9
            hist.append({"gen": g_, "best_train": best[0], "gen_best": float(sc_[order[0]]), "x": best[1].tolist()})
            print(f"[tune] gen {g_} gen_best {sc_[order[0]]:.3f} best_train {best[0]:.3f}", flush=True)
            Path(args.out).write_text(json.dumps({"args": vars(args), "replay": res, "tune": {"hist": hist, "classes": classes, "joints": joints}, "partial": True}, default=str))
        out = {"classes": classes, "joints": joints, "hist": hist, "best_x": best[1].tolist(), "x0": x0.tolist(), "best_var": var_of(best[1]), "train_ids": train, "test_ids": test}
        for name, ids in (("train", train), ("test", test)):
            for lab, x in (("base", x0), ("tuned", best[1])):
                pe = [replay_one(events[i], var_of(x)) for i in ids]
                out[f"{lab}_{name}"] = tally(pe)
        print("[tune] result", json.dumps({k: out[k] for k in out if k.endswith(("train", "test"))}), flush=True)
        return out

    if args.replay:
        sim.advance(1.0)
        return run_replay()

    # ---------------------------------------------------------------- the cycles
    cycles = []
    t_wall0 = time.time()
    xy_lie = np.array([sx, sy])
    prev_pose = None
    for k in range(args.cycles + (0 if (args.getup_only or args.stand_start) else 1)):
        final = args.getup_only or (k == args.cycles and not args.stand_start)
        rng = np.random.default_rng(args.seed * 1000 + k)
        sc = {"k": k, "final_getup_only": final, "events": {}, "notes": []}
        cond = {"friction": float(rng.uniform(0.4, 1.2)), "dmass": float(rng.uniform(-1, 3)), "pd": float(rng.uniform(0.8, 1.2))}
        mapi.GetStaticFrictionAttr().Set(cond["friction"])
        mapi.GetDynamicFrictionAttr().Set(cond["friction"])
        mm = m0.copy()
        mm[ti] = m0[ti] + cond["dmass"]
        art.set_body_masses(mm[None])
        sc["cond"] = {kk: round(v, 3) for kk, v in cond.items()}
        # ---- 1. lying
        st.update(phase="idle", cmd=None, ref=None, t_first=None, gate_touched=False, fg_state="off", swap=None, last_sonic_q=None, mux_guard=False, dds_guard=False,
                  tx=None, carry=False, push=None, guard_cmd=None, stop_sent=0)
        cup_home()
        setp("TripBar", [60, 60, 0.03])
        ex.update(state="off", trip=None, n_push=0, events={}, rng=np.random.default_rng(args.seed * 7 + k), hSS_half=lay["hSS"] / 2 + math.pi / 4)
        # bar is perpendicular to the route: yaw = route yaw + 90 deg (its long side is x, so rotate by hSS + pi/2)
        ex["hSS_half"] = (lay["hSS"] + math.pi / 2) / 2
        hv["prev"] = None
        hv["ser"] = []
        REC["rows"] = []
        acc.update(head=0.0)
        contacts.update(hand_floor=0, hand_self=0, obj_floor=0, hand_floor_pairs={}, hand_self_pairs={}, n_events=0, on=False, hand_other=0, hand_other_pairs={})
        guard.reset()
        guard.disarm()
        if args.stand_start:
            plan = "back"
            sc["start"] = "stand"          # the standing spawn happens after the deploy is loaded (nothing commands the robot while it loads)
        elif k == 0 or args.getup_only:
            plan = args.first_pose if args.first_pose != "rand" else ("back" if rng.uniform() < 0.5 else "front")
            yaw = float(rng.uniform(-math.pi, math.pi))
            spawn_lying(plan, xy_lie, yaw, rng)
            sc["start"] = "spawn"
        else:
            t_ = robot.truth()
            Rb = body_R()
            lying = t_["pos"][2] < 0.45 and t_["tilt_deg"] > 50
            if lying and Rb[2, 0] > 0.5:
                plan = "back"
            elif lying and Rb[2, 0] < -0.5 and not args.front_teleport:
                plan = "front"
            else:
                plan = "back"
                sc["notes"].append(f"reset_teleport (z {t_['pos'][2]:.2f} tilt {t_['tilt_deg']:.0f} Rx_z {Rb[2, 0]:.2f})")
                sc["reset_teleport"] = True
                spawn_lying("back", xy_lie, float(rng.uniform(-math.pi, math.pi)), rng)
            sc["start"] = "landed" if not sc.get("reset_teleport") else "teleport"
        sc["plan"] = plan
        sc["lying_pose"] = plan
        log.clear()
        # ---- 2. deploy gated (the deploy's load runs while the robot lies) -- spawn now (first cycle) or it was spawned at the previous fall
        if st.get("pre") is None:
            gate, dlog = spawn_deploy(k)
        else:
            gate, dlog = st["pre"]
            st["pre"] = None
        sim.advance(1.0)
        loaded = wait_loaded(dlog)
        sc["deploy_loaded"] = bool(loaded)
        if not loaded:
            sc["result"] = "FAIL deploy_not_loaded"
            cycles.append(sc)
            kill_deploy()
            continue
        # ---- 3. get-up (up to 1 + getup_retries attempts from the landed pose; then, with --teleport-fallback, one more from a clean back-lying pose)
        attempts = []
        sc["getup_attempts"] = attempts
        teleported = False
        t0 = sim.t
        sc["t_cycle0"] = round(t0, 2)
        w_cyc = time.time()
        n_try = 0
        if args.stand_start:
            spawn_standing(xy_lie, float(rng.uniform(-math.pi, math.pi)), rng)
        while True:
            run_plan = "back9" if (plan == "back" and n_try > 0 and args.back_fallback != args.back_plan) else plan
            st["runner"] = (StandCtrl if args.stand_start else RunnerCtrl)(k, run_plan, gate, dlog)
            st["ctrl"] = st["runner"]
            st["phase"], st["gate_touched"] = "getup", False
            st["ref"] = getattr(bench.link, "_cmd", None) or object()
            tg = sim.t
            while not Path(gate).exists() and sim.t - tg < args.getup_timeout and (st["runner"].th is None or st["runner"].th.is_alive() or sim.t - tg < 1.0) \
                    and not (st["runner"].r.fault is not None and sim.t - tg > 2.0) \
                    and not (getattr(st["runner"], "precheck", None) and sim.t - tg > 4.0):
                sim._wall0 = None
                sim.advance(0.02)
            st["gate_touched"] = Path(gate).exists()
            if st["gate_touched"]:
                sc["events"]["getup_s"] = round(sim.t - tg, 2)
                attempts.append({"plan": run_plan, "ok": True, "s": round(sim.t - tg, 1), "teleported": teleported})
                break
            rr = st["runner"].finish()
            attempts.append({"plan": run_plan, "ok": False, "s": round(sim.t - tg, 1), "teleported": teleported, "phase": rr["phase"], "fault": rr["fault"],
                             "events": [e for e in rr["events"] if "DEVIATION" in e[1] or "DAMP" in e[1]][:2]})
            print("[pipe] get-up attempt failed:", json.dumps(attempts[-1], default=str)[:300], flush=True)
            st["phase"] = "idle"
            n_try += 1
            # lying still again (damped); re-read the pose and choose the plan
            sim.advance(1.0)
            t_ = robot.truth()
            Rb = body_R()
            if n_try > args.getup_retries:
                if not args.teleport_fallback or teleported:
                    break
                sc["notes"].append("get-up failed from the landed pose: teleported onto the back (sim-only fallback)")
                # relocate to the start spot (the landing spot may be against furniture / a wall, which also made the legs "track badly")
                spawn_lying("back", xy_lie, float(rng.uniform(-math.pi, math.pi)), rng)
                teleported = True
                plan = "back"
                sc["teleport_fallback"] = True
                sim.advance(1.0)
            else:
                plan = "back" if Rb[2, 0] > 0 else ("front" if not args.front_teleport else "back")
                if plan == "back" and Rb[2, 0] <= 0:
                    spawn_lying("back", t_["pos"][:2], t_["yaw"], rng)
                    sc["reset_teleport"] = True
            sc["plan"] = plan
        sc["getup_ok"] = bool(st["gate_touched"]) and not teleported
        sc["getup_ok_incl_teleport"] = bool(st["gate_touched"])
        if not st["gate_touched"]:
            sc["result"] = "FAIL getup"
            sc["runner"] = None
            st["phase"] = "idle"
            kill_deploy()
            cycles.append(sc)
            print("[pipe] CYCLE", k, sc["result"], flush=True)
            continue
        # ---- 4. hand-over
        st["phase"] = "handover" if st["phase"] != "deploy" else "deploy"
        sim._wall0 = None
        t_h = sim.t
        while sim.t - t_h < 30 and st["phase"] != "deploy":
            sim.advance(0.01)
            if deploy.child.poll() is not None:
                break
        if st["t_first"] is None:
            sc["swap_ok"] = False
            sc["result"] = "FAIL no_deploy_cmd"
            sc["runner"] = st["runner"].finish()
            st["phase"] = "idle"
            kill_deploy()
            cycles.append(sc)
            continue
        sc["events"]["first_sonic_cmd"] = round(st["t_first"] - t0, 2)
        n0 = len(log)
        t_s = sim.t
        st["tx"] = st["runner"].starter.tr
        hold_q = None
        STAND_S = args.stand_s
        # stand under SONIC for STAND_S s: swap_ok = no fall in that window
        w_s = time.time()
        while sim.t - t_s < STAND_S:
            sim.advance(0.05)
            if sim.t - t_s > 1.6:
                st["runner"].stop_starter_thread()
                if args.idle_facing == "chase":
                    idle_msg(None)            # OLD behaviour (BUG): facing = the robot's WORLD yaw in the deploy's own frame -> a constant spin of 3-5 rad/s whenever the spawn yaw != 0
                else:
                    send_planner(0, (0, 0, 0), (1.0, 0.0, 0.0), -1.0)   # IDLE, facing = the deploy frame's zero = the heading at the SONIC start: no turn command
        post = [r for r in log if r["t"] >= st["t_first"]]
        fell5 = any(r["z"] < 0.6 or r["tilt"] > 20 for r in post)
        sc["swap_ok"] = bool(post) and not fell5
        sc["swap_max_tilt"] = max((r["tilt"] for r in post), default=None)
        sc["swap_min_z"] = min((r["z"] for r in post), default=None)
        _lz = [r["lz"] for r in log if r.get("lz")]
        sc["min_link_z"] = {k: round(min(x[k] for x in _lz), 3) for k in ("all", "arm", "foot")} if _lz else None
        _lzs = [r["lz"] for r in post if r.get("lz")]
        sc["min_link_z_stand"] = {k: round(min(x[k] for x in _lzs), 3) for k in ("all", "arm", "foot")} if _lzs else None
        sc["rt_stand"] = round((sim.t - t_s) / max(1e-6, time.time() - w_s), 2)
        if final or not sc["swap_ok"]:
            sc["runner"] = st["runner"].finish()
            st["phase"] = "idle"
            kill_deploy()
            if not sc["swap_ok"]:
                sc["result"] = "FAIL swap (fell within the stand window after the hand-over)"
            else:
                sc["result"] = "OK final get-up + stand"
            cycles.append(sc)
            continue
        # ---- 5. command
        tt = robot.truth()
        yaw_now = tt["yaw"]
        # the deploy's heading frame: planner messages are in the frame whose origin is the robot's yaw when SONIC started
        ex["dir_off"] = 0.0
        ex["yaw_start"] = yaw_now
        ex["calib_yaws"] = []
        ex["hold_yaw"] = yaw_now
        ex["state"], ex["t0"] = "calib", sim.t
        st["fg_state"] = "armed"
        guard.reset()
        guard.arm()
        contacts["on"] = True
        sc["command"] = {"text": args.command, "parsed": cmd_parsed}
        t_cmd0 = sim.t
        # run until: guard fired and robot settled, or timeout, or arrived
        settled_n, t_fire, t_onset = 0, None, None
        spawned_next = False
        max_t = 150.0
        while sim.t - t_cmd0 < max_t:
            sim.advance(0.05)
            r = log[-1]
            if ex["events"].get("trip_t") is not None and t_onset is None and r["tilt"] > 15 and sim.t > ex["events"]["trip_t"]:
                t_onset = sim.t
            if st["swap"] is not None and t_fire is None:
                t_fire = st["swap"]["t"]
                kill_sonic_t = sim.t
            # after the guard has fired: spawn the next gated deploy right away (loads while the robot falls and settles)
            if st["swap"] is not None and not spawned_next and sim.t - st["swap"]["t"] > 0.6:
                kill_deploy()
                st["pre"] = spawn_deploy(k + 1)
                spawned_next = True
            # outcomes
            if r["z"] < 0.45 and r["tilt"] > 50:
                if t_onset is None:
                    t_onset = sim.t
                v = np.abs(np.asarray(sim.state.dq)).max() if sim.state is not None else 9
                g = np.abs(np.asarray(sim.state.gyro)).max() if sim.state is not None else 9
                settled_n = settled_n + 1 if (v < 0.3 and g < 0.3) else 0
                if settled_n >= 20 or (sim.t - (t_onset or sim.t)) > 12.0:
                    break
            else:
                settled_n = 0
            if ex["state"] == "placed" and sim.t - ex["t0"] > 4.0:
                sc["notes"].append("arrived at the place target without falling")
                break
        # ---- 6. score
        contacts["on"] = False
        trip_t = ex["events"].get("trip_t")
        push_t = ex["events"].get("push_t")
        sc["events"].update(ex["events"])
        fell = any(r["z"] < 0.45 and r["tilt"] > 50 for r in log[-5:]) or t_onset is not None
        sc["fell"] = bool(fell)
        sc["trip_triggered"] = bool(any(r["z"] < 0.5 for r in log if r["t"] > t_cmd0) and (trip_t is not None or push_t is not None))
        sc["t_fall_onset"] = None if t_onset is None else round(t_onset - t_cmd0, 2)
        sc["t_trip_rel"] = None if trip_t is None else round(trip_t - t_cmd0, 2)
        sc["fg_fired"] = st["swap"] is not None
        sc["swapped_to_fg"] = bool(st["swap"] is not None)
        sc["fg_reason"] = None if st["swap"] is None else st["swap"]["reason"]
        # fall onset = the last sample with tilt < 12 deg before the pelvis first drops below 0.5 m (a recovered stumble does not count)
        t_low = next((r["t"] for r in log if r["t"] > t_cmd0 and r["z"] < 0.5), None)
        t_on2 = None if t_low is None else max((r["t"] for r in log if r["t"] < t_low and r["tilt"] < 12), default=None)
        sc["t_fall_onset_final"] = None if t_on2 is None else round(t_on2 - t_cmd0, 2)
        sc["fg_latency_from_onset_s"] = None if (st["swap"] is None or t_on2 is None) else round(st["swap"]["t"] - t_on2, 3)
        if st.get("swap") and st["swap"].get("touch_ns") and st.get("gap_log"):
            gl = list(st["gap_log"]); tt = st["swap"]["touch_ns"]
            g0 = [t for t, m in gl if m == 1]
            if g0:
                tg = g0[0]
                so_before = [t for t, m in gl if m == 0 and t <= tg]
                so_after = [t for t, m in gl if m == 0 and t > tg]
                so_all = [t for t, m in gl if m == 0]
                sc["stop_gate"] = {"touch_to_last_sonic_ms": round((max(so_all) - tt) / 1e6, 2) if so_all else None,
                                   "gap_last_sonic_to_first_guard_ms": round((tg - max(so_before)) / 1e6, 2) if so_before else None,
                                   "touch_to_first_guard_ms": round((tg - tt) / 1e6, 2), "sonic_msgs_after_first_guard": len(so_after),
                                   "sonic_msgs_total_after_touch": len([1 for t, m in gl if m == 0 and t >= tt]),
                                   "guard_msgs": len(g0), "sonic_interval_before_touch_ms": round(float(np.median(np.diff([t for t, m in gl if m == 0 and t < tt][-20:]))) / 1e6, 2) if len([1 for t, m in gl if m == 0 and t < tt]) > 3 else None}
        sc["fg_fire_before_pelvis_low_s"] = None if (st["swap"] is None or t_low is None) else round(t_low - st["swap"]["t"], 3)
        sc["fg_fire_from_event_s"] = None if (st["swap"] is None or (trip_t is None and push_t is None)) else round(st["swap"]["t"] - max(x for x in (trip_t, push_t) if x is not None), 3)
        sc["zmq_stops_sent"] = st["stop_sent"]
        pick = ex["events"].get("attach_t") is not None
        cups = [r for r in log if r["cup"] is not None and r["t"] >= (ex["events"].get("attach_t") or 1e9) + 0.5]
        carried = max((math.dist(r["cup"][:2], [lay["PA"][0], lay["PA"][1]]) for r in cups), default=0.0)
        sc["cup_carried_m"] = round(carried, 2)
        sc["pick_ok"] = bool(pick and carried >= 1.0)
        cupz = [r["cup"][2] for r in cups]
        sc["cup_max_z"] = None if not cupz else round(max(cupz), 3)
        # floor contacts, truth based
        hz_att = [r["hz"] for r in log if r["hz"] is not None and r["t"] > (t_cmd0 + 3)]
        sc["hand_min_z"] = None if not hz_att else round(min(hz_att), 3)
        sc["hand_floor_contact"] = bool(contacts["hand_floor"] > 0)
        sc["hand_floor_contact_n"] = contacts["hand_floor"]
        sc["hand_floor_pairs"] = dict(list(contacts["hand_floor_pairs"].items())[:8])
        sc["hand_other_contact_n"] = contacts.get("hand_other", 0)
        sc["hand_other_pairs"] = dict(list(contacts.get("hand_other_pairs", {}).items())[:6])
        sc["track"] = [[r["t"], *r["p"], r["yaw"], r["tilt"], r["ph"]] for r in log if abs(r["t"] * 1 - round(r["t"])) < 0.026][::1][:400]
        sc["hand_self_contact"] = bool(contacts["hand_self"] > 0)
        sc["hand_self_contact_n"] = contacts["hand_self"]
        sc["hand_self_pairs"] = dict(list(contacts["hand_self_pairs"].items())[:8])
        sc["contact_events"] = contacts["n_events"]
        cupz_all = [r["cup"][2] for r in cups]
        sc["object_floor_contact"] = bool(cupz_all and min(cupz_all) < 0.075)
        sc["object_min_z"] = None if not cupz_all else round(min(cupz_all), 3)
        sc["head_peak_acc_ms2"] = round(acc["head"], 1)
        # filtered head acceleration: |v(t) - v(t - w)| / w over a window w (a moving average of the acceleration vector over w); the 5 ms
        # per-step value above is dominated by contact spikes. Peak over the walk+fall (from the command on), kinematic (gravity not added).
        ser = [(tt_, vv_) for (tt_, vv_) in hv["ser"] if tt_ >= t_cmd0]
        if len(ser) > 10:
            tt_a = np.array([x[0] for x in ser])
            vv_a = np.array([x[1] for x in ser])
            for w_ms in (10, 20, 50):
                w_ = w_ms / 1000.0
                j = np.searchsorted(tt_a, tt_a - w_)
                ok_ = (tt_a - w_ >= tt_a[0])
                dv_ = np.linalg.norm(vv_a - vv_a[j.clip(0, len(tt_a) - 1)], axis=1) / w_
                sc[f"head_peak_acc_w{w_ms}ms_ms2"] = round(float(dv_[ok_].max()), 1) if ok_.any() else None
            # when the peak happens: before / after the guard fired and relative to the first floor contact of the body
            if st["swap"] is not None:
                w_ = 0.01
                j = np.searchsorted(tt_a, tt_a - w_)
                dv_ = np.linalg.norm(vv_a - vv_a[j.clip(0, len(tt_a) - 1)], axis=1) / w_
                ip = int(np.argmax(dv_))
                sc["head_peak10_t_after_fire_s"] = round(float(tt_a[ip] - st["swap"]["t"]), 2)
        fin = robot.truth()
        sc["landed"] = {"z": round(fin["pos"][2], 2), "tilt": round(fin["tilt_deg"], 1), "pose": getattr(guard, "pose", None)}
        sc["rt_cycle"] = round((sim.t - t0) / max(1e-6, time.time() - w_cyc), 2)
        sc["fg_pose"] = guard.pose
        if REC["rows"]:
            e0_ = getattr(guard, "e0", None)
            np.savez_compressed(str(run_dir / f"{tag}_fallstate_k{k}.npz"), rows=np.array(REC["rows"]), e0=(np.full(2, np.nan) if e0_ is None else np.asarray(e0_, float)),
                                carry=float(st.get("carry_at_fire", 0.0)), swap_t=(np.nan if st["swap"] is None else st["swap"]["t"]),
                                friction=cond["friction"], dmass=cond["dmass"],
                                push=(np.full(6, np.nan) if (st["push"] is None or "applied_t" not in st["push"]) else np.array([st["push"]["applied_t"], *st["push"]["dv"], st["push"]["dv_ms"], args.push_dur])),
                                bar=(np.full(4, np.nan) if (ex["trip"] is None or ex["trip"].get("kind") != "bar") else np.array([*ex["trip"]["pos"], ex["hSS_half"]])))
        sc["runner"] = st["runner"].finish()
        st["phase"] = "idle"
        st["mux_guard"] = False
        st["fg_state"] = "off"
        if st["swap"] is None:
            kill_deploy()
        sc["result"] = "OK" if (sc["getup_ok"] and sc["swap_ok"] and sc["fg_fired"]) else "PARTIAL"
        sim.advance(0.5)
        cycles.append(sc)
        print("[pipe] CYCLE", k, json.dumps({kk: sc.get(kk) for kk in ("plan", "getup_ok", "swap_ok", "pick_ok", "trip_triggered", "fg_fired", "fg_latency_from_onset_s", "hand_floor_contact", "hand_self_contact", "object_floor_contact", "head_peak_acc_ms2", "landed", "result")}), flush=True)
        # partial dump
        Path(args.out).write_text(json.dumps({"args": vars(args), "cycles": cycles, "partial": True, "shortcuts": SHORTCUTS}, default=str))
        if args.exit_after_wall and time.time() - t_wall0 > args.exit_after_wall:
            break
    kill_deploy()
    # recovered(k) = getup_ok of the next cycle
    for i, c in enumerate(cycles[:-1]):
        c["recovered"] = bool(cycles[i + 1].get("getup_ok") and cycles[i + 1].get("swap_ok"))
    return {"args": vars(args), "layout": {kk: (np.round(v, 3).tolist() if hasattr(v, "tolist") else v) for kk, v in lay.items()}, "cycles": cycles,
            "shortcuts": SHORTCUTS, "self_collisions": sc_on, "heading_offset": ex["dir_off"], "wall_s": round(time.time() - t_wall0, 1)}


try:
    r = main()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, default=str))
    print("PIPELINE_DONE", json.dumps({"cycles": len(r.get("cycles", []))}), flush=True)
except Exception:
    print("PIPELINE_TRACE", traceback.format_exc(), flush=True)
finally:
    app.close()
