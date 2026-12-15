"""The whole pipeline, live: the simulated G1 with the full onboard stack in a scene, and a web page to watch and operate it.

    python.sh scripts/isaac/sim_ui.py --scene <scene dir> --host <127.0.0.1 or a Tailscale address> --port 8765 \
        [--yolo yolo11n-seg.onnx] [--token <token>] [--seconds 3600]

Behind a supervised physics process (`sim_physics.py --behaviour`, see scripts/isaac/e2e.sh) the page's behaviour panel drives the real chain
(get-up -> hand-over -> SONIC -> fall guard -> reflex) and its commands reach SONIC through the supervisor's gateway; the link file says so.

Real time, headless. The page shows the lidar map and the pose, both RGB-D cameras, the detector's masks, and takes operator input
(arm, hold-to-run, velocity, map goal, stop) and sentences (the stack's command gateway, with the Jev fake selectable). Prints the
address with the token. Stand-ins are named on the page: locomotion policy, pose source (no DLIO), Jev (fake).
"""

from __future__ import annotations

import argparse
import os
import secrets
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=0, help="0 = a free port chosen by the kernel (other services on this machine use many fixed ones)")
ap.add_argument("--token", default=None)
ap.add_argument("--yolo", default=None, help="YOLO-seg ONNX file; without it the simulator's segmentation stands in")
ap.add_argument("--guard", default="fitted", choices=("stock", "fitted"))
ap.add_argument("--seconds", type=float, default=3600.0)
ap.add_argument("--run-dir", default=None)
ap.add_argument("--controller", default="standin", choices=("standin", "sonic"),
                help="standin: the in-process AGILE stand-in (default). sonic: NVIDIA's real gear_sonic_deploy as a child process over loopback DDS + ZMQ")
ap.add_argument("--physics-link", default=None, help="two-process mode: the link file of a running sim_physics.py; this process draws the sensors and runs the stack and the UI, the robot is posed from the physics process (implies --controller sonic)")
ap.add_argument("--sensor-hz", type=float, default=None, help="camera and lidar frame rate (one lidar slice per frame); default: the config's 10 Hz, or 2 Hz with one-process --controller sonic")
ap.add_argument("--nav", action="store_true", default=os.environ.get("G1_SIM_NAV") == "1", help="click-to-go and the Traversable / Planned route layers (the navmap planner on the scene's TRUTH geometry, as c2g_sim does); env G1_SIM_NAV=1")
ap.add_argument("--nav-map", default=os.environ.get("G1_SIM_NAV_MAP") or None, help="--nav on a SENSOR-built map (navmap GlobalMap folder, e.g. .../nav_maps/house3_m2; built by build_sim_map.py) instead of the scene's truth raster; implies --nav; env G1_SIM_NAV_MAP. Live costmap evidence on replans needs HAB_SIM_AUTONOMY_YAML=config/autonomy_sim_avoid.yaml (nav.evidence_min_hits 3)")
ap.add_argument("--deploy-dir", default=None, help="--controller sonic: the gear_sonic_deploy folder (binary in target/release, models in policy/ and planner/)")
ap.add_argument("--deploy-ld", default=os.environ.get("LD_LIBRARY_PATH", ""), help="--controller sonic: LD_LIBRARY_PATH for the deploy process only (TensorRT, CUDA, ONNX Runtime)")
ap.add_argument("--finger-grasp", action="store_true", help="a pick holds the object with the simulated fingers only (default: SIM-ONLY grasp assist, the object is glued to the hand while held)")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac import recorder as REC  # noqa: E402  (stdlib only at import time)
from humanoid_arc_bme.isaac import scene as SC  # noqa: E402  (the view blockers of the video camera; stdlib only at import time)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

REC.add_args(ap)                                      # --record OUT.mp4 (+ --record-cam/size/fps/fixed/distance)
ap.add_argument("--record-live", action="store_true", help="--record: render the main view LIVE in this process (isaac/recorder.py; slows the sensors, jumpy under load). "
                "Default: no main-view rendering; this process logs the scene objects and the panel column to <run-dir>/replay (with the physics process's robot log "
                "it is rendered offline by scripts/isaac/replay_render.py)")
ap.add_argument("--replay-dir", default=None, help="--record (not --record-live): where the scene log and the panel stream go (default <run-dir>/replay; e2e.sh: $OUT/replay, next to the physics process's robot log)")
args, _ = ap.parse_known_args()
app = make_app("sim_ui", lidar=True)
STOP = threading.Event()
session_log_ = None


def main() -> None:
    global bench, recorder_, session_log_
    import socket
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.isaac.ui.live import LiveSim, RecordingSemantics
    from humanoid_arc_bme.isaac.ui.server import serve
    from humanoid_arc_bme.onboard.command.jev import FakeJev

    head = None
    if args.yolo:
        from humanoid_arc_bme.onboard.perception.yolo_seg import YoloSegConfig, YoloSegDetector
        from humanoid_arc_bme.isaac.session import sim_autonomy_config
        cfg = YoloSegConfig.from_section(sim_autonomy_config().get("detector"))   # the robot's detector settings (conf, the dictionary's classes)
        det = RecordingSemantics(YoloSegDetector(args.yolo, cfg), f"YOLO ({Path(args.yolo).stem}, stock COCO weights)")
        head = YoloSegDetector(args.yolo, cfg)
    else:
        det = RecordingSemantics(None, "simulator segmentation (stand-in, no YOLO weights)")
    run_dir = args.run_dir or f"/tmp/sim_ui_{os.getpid()}"
    if args.physics_link:
        args.controller = "sonic"
    if args.controller == "sonic" and not args.deploy_dir and not args.physics_link:
        raise SystemExit("--controller sonic needs --deploy-dir")
    bench = Bench(args.scene, run_dir, guard=args.guard, semantics=det if args.yolo else None, realtime=True,
                  controller=args.controller, deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld, defer_boot=True,
                  role="render" if args.physics_link else "full", link_file=args.physics_link, sensor_hz=args.sensor_hz)
    if not args.yolo:                                                # wrap the stand-in the bench built, so the page can show its masks
        det.inner = bench.ses.stack.semantics
        bench.ses.stack.semantics = det
        bench.ses.stack.runner.semantics = det
    from humanoid_arc_bme.isaac import footprint_sim_guard
    if footprint_sim_guard.wanted():                                  # G1_SIM_GUARD=footprint: lidar + depth + body mask + floor-plane fit as the stage's source
        footprint_sim_guard.install(bench)
        print("SIM_UI_GUARD footprint (floor_plane on)", flush=True)
    live = LiveSim(bench, det, head_detector=head, jev_factory=lambda mode: FakeJev(mode=mode), grasp_assist=not args.finger_grasp)
    if args.record and not args.record_live:                          # decoupled video: the logs only, the main view is rendered afterwards (isaac/replay.py)
        from humanoid_arc_bme.isaac.replay import SessionLog
        session_log_ = SessionLog(bench, live, args.replay_dir or Path(run_dir) / "replay", args.scene, name=Path(args.record).stem)
        print(f"SIM_UI_REPLAY_LOG {session_log_.folder} (panels + scene objects; the robot log is the physics process's; render: scripts/isaac/replay_render.py)", flush=True)
    elif args.record:                                                # third-person video on its own frame schedule of sim time (isaac/recorder.py)
        recorder_ = REC.attach(bench.sim, bench.robot, args.record, REC.config_from_args(args), clearance=bench.obstacles, blockers=SC.view_blockers(bench.man),
                               status_cb=lambda: [f"sim_ui  {args.controller}"])
        if recorder_.cfg.panel_width:                                # the pipeline panels from the page's own LiveSim (isaac/video_panels.py): no second perception path
            from humanoid_arc_bme.isaac.video_panels import PanelSource
            recorder_.panels_cb = PanelSource(live).column
    nav_planner = None
    if args.nav or args.nav_map:
        from humanoid_arc_bme.isaac import map_builder
        from humanoid_arc_bme.navmap.adapter import MapPlanner
        nav_planner = MapPlanner()
        if args.nav_map:                                              # sensor-built map: gmap frame == sim world, no transform
            info = nav_planner.set_map_dir(args.nav_map)
            print(f"SIM_UI_NAV navmap planner on a SENSOR-BUILT map: {info['name']} dir={info['dir']} map_id={info['map_id']} "
                  f"extent={tuple(round(v, 2) for v in info['extent'])} ({info['notes']}); live costmap evidence per HAB_SIM_AUTONOMY_YAML="
                  f"{os.environ.get('HAB_SIM_AUTONOMY_YAML') or '(default autonomy.yaml: evidence OFF)'}", flush=True)
        else:
            nav_planner.set_trav(map_builder.scene_fallback_trav(bench.man, bench.obstacles), "TRUTH-GEOMETRY")
            print("SIM_UI_NAV navmap planner on the scene's TRUTH geometry (walls only, no door leaves; --nav-map DIR for a sensor map)", flush=True)
    token = args.token or secrets.token_urlsafe(12)
    def settle() -> None:
        bench.start_controller()                                     # sonic: the real deploy starts only now (it gives up on a silent rt/lowstate)
        if args.controller == "sonic":
            print("SIM_UI_SONIC", bench.boot_info, flush=True)
        bench.ses.run(2.0)                                           # sensors deliver, the robot settles (DISARMED)
        live.after_step()

    if args.controller != "sonic":
        settle()
    port = args.port
    if not port:
        import socket
        with socket.socket() as sk:
            sk.bind((args.host, 0))
            port = sk.getsockname()[1]
    serve(live, token, args.host, port, nav_planner=nav_planner, behaviour_endpoint=bench.supervisor.control_endpoint if bench.supervisor else None)
    time.sleep(1.0)
    with socket.socket() as probe:                                   # the server thread logs a bind error and dies: check it listens
        if probe.connect_ex((args.host, port)) != 0:
            raise RuntimeError(f"the UI server is not listening on {args.host}:{port}")
    if args.controller == "sonic":                                   # the web server is up first: the deploy is stopped by 0.5 s without stepping
        settle()
    print(f"SIM_UI_READY http://{args.host}:{port}/#token={token}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())              # a stop request ends the loop; the cleanup below runs
    signal.signal(signal.SIGINT, lambda *_: STOP.set())
    t_end, wall0, sim0 = time.time() + args.seconds, time.perf_counter(), bench.sim.t
    while time.time() < t_end and not STOP.is_set():
        bench.sim.step()
        live.after_step()
        if session_log_ is not None:
            session_log_.poll()
    report_run(bench, live, bench.sim.t - sim0, time.perf_counter() - wall0)
    print("SIM_UI_DONE", flush=True)


def report_run(bench, live, sim_s: float, wall_s: float) -> None:
    """Real-time factor of the serving loop (simulated s per wall s; below 1 = the session fell behind, see G1Sim._pace), the simulated time that slipped
    (not caught up after stalls) and the sensor frame rate."""
    print(f"SIM_UI_PERF rtf {sim_s / max(wall_s, 1e-9):.3f} sim_s {sim_s:.0f} slipped_s {bench.sim.slipped_s:.2f} sensor_frames {live.snap['frame']} "
          f"sensor_hz {live.snap['frame'] / max(sim_s, 1e-9):.2f}", flush=True)
    if bench.rig is not None and bench.rig.lidar_summary():
        print(f"SIM_UI_LIDAR {bench.rig.lidar_summary()}", flush=True)


FAILED = False
try:
    main()
except Exception:
    print("SIM_UI_TRACEBACK", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    try:
        if session_log_ is not None:
            print("SIM_UI_REPLAY_LOG_STATS", session_log_.close(), flush=True)
        if "recorder_" in globals():
            print("SIM_UI_RECORDER", recorder_.close(), flush=True)
        if "bench" in globals() and hasattr(bench.deploy, "close"):
            bench.deploy.close()
    except Exception:  # noqa: BLE001
        pass
    app.close()
if FAILED:
    sys.exit(1)
