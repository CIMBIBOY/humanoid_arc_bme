"""The whole pipeline, live: the simulated G1 with the full onboard stack in a scene, and a web page to watch and operate it.

    python.sh scripts/isaac/sim_ui.py --scene <scene dir> --host <127.0.0.1 or a Tailscale address> --port 8765 \
        [--yolo yolo11n-seg.onnx] [--token <token>] [--seconds 3600]

With --behaviour the behaviour supervisor (humanoid_arc_bme/behaviour) owns SONIC, as on the robot: the robot starts lying on its back, the page's
behaviour panel (get-up, stop, damp, resume, walk / grab) drives the real chain (get-up -> hand-over -> SONIC -> fall guard -> reflex), and
the runtime's commands reach SONIC through the supervisor's gateway. See scripts/isaac/e2e.sh.

Real time, headless. The page shows the lidar map and the pose, both RGB-D cameras, the detector's masks, and takes operator input
(arm, hold-to-run, velocity, map goal, stop) and sentences (the stack's command gateway, with the Jev fake selectable). Prints the
address with the token. Stand-ins are named on the page: locomotion policy, pose source (no DLIO), Jev (fake).
"""

from __future__ import annotations

import argparse
import json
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
ap.add_argument("--deploy-dir", default=os.environ.get("DEPLOY"), help="--controller sonic / --behaviour: the gear_sonic_deploy folder (binary in target/release, models in policy/ and planner/); default env DEPLOY")
ap.add_argument("--deploy-ld", default=os.environ.get("LDP") or os.environ.get("LD_LIBRARY_PATH", ""), help="--controller sonic / --behaviour: LD_LIBRARY_PATH for the deploy process only (TensorRT, CUDA, ONNX Runtime); default env LDP, else LD_LIBRARY_PATH")
ap.add_argument("--behaviour", action="store_true", help="the behaviour supervisor owns SONIC (needs --deploy-dir, the patched deploy; implies --controller sonic): the robot starts lying on its back")
ap.add_argument("--port-base", type=int, default=5900, help="--behaviour: four consecutive loopback TCP ports (deploy output, supervisor control, gateway input, SONIC input)")
ap.add_argument("--overrun-factor", type=float, default=0.0, help="--behaviour, SIM ONLY on a loaded shared PC: the get-up runner's loop-overrun factor (0 = the layout as pinned)")
ap.add_argument("--floor-thick", type=float, default=1.0, help="--behaviour: floor slab thickness (m), so a fast fall does not tunnel")
ap.add_argument("--seed", type=int, default=1, help="--behaviour: the lying start pose's joint jitter")
args, _ = ap.parse_known_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("sim_ui", lidar=True)
import numpy as np  # noqa: E402 - after Kit (see make_app)

from humanoid_arc_bme.isaac import supervised as SV  # noqa: E402

STOP = threading.Event()
SUPERVISOR: dict = {}              # --behaviour: proc, link, port, dir of the supervisor this process started


def main() -> None:
    global bench
    import socket
    from humanoid_arc_bme.isaac.scenarios import Bench
    from humanoid_arc_bme.isaac.ui.live import LiveSim, RecordingSemantics
    from humanoid_arc_bme.isaac.ui.server import serve
    from humanoid_arc_bme.onboard.command.jev import FakeJev

    head = None
    if args.yolo:
        from humanoid_arc_bme.onboard.perception.yolo_seg import YoloSegConfig, YoloSegDetector
        cfg = YoloSegConfig(conf=0.30)
        det = RecordingSemantics(YoloSegDetector(args.yolo, cfg), f"YOLO ({Path(args.yolo).stem}, stock COCO weights)")
        head = YoloSegDetector(args.yolo, cfg)
    else:
        det = RecordingSemantics(None, "simulator segmentation (stand-in, no YOLO weights)")
    run_dir = args.run_dir or f"/tmp/sim_ui_{os.getpid()}"
    if args.physics_link and args.behaviour:
        raise SystemExit("--behaviour and --physics-link are exclusive")
    if args.physics_link or args.behaviour:
        args.controller = "sonic"
    if args.controller == "sonic" and not args.deploy_dir and not args.physics_link:
        raise SystemExit("--controller sonic and --behaviour need --deploy-dir")
    ports = None
    if args.behaviour:
        ports = SV.Ports.from_base(args.port_base)
        if ports.busy():
            raise SystemExit(f"--behaviour: ports in use: {ports.busy()}")
    bench = Bench(args.scene, run_dir, guard=args.guard, semantics=det if args.yolo else None, realtime=True,
                  controller=args.controller, deploy_dir=args.deploy_dir, deploy_ld=args.deploy_ld, defer_boot=True,
                  role="render" if args.physics_link else "full", link_file=args.physics_link, sensor_hz=args.sensor_hz,
                  supervisor=ports, setup_hook=SV.stage_hook(args.floor_thick) if ports else None)
    if ports:
        SV.finish_world(bench)
    if not args.yolo:                                                # wrap the stand-in the bench built, so the page can show its masks
        det.inner = bench.ses.stack.semantics
        bench.ses.stack.semantics = det
        bench.ses.stack.runner.semantics = det
    from humanoid_arc_bme.isaac import footprint_sim_guard
    if footprint_sim_guard.wanted():                                  # G1_SIM_GUARD=footprint: lidar + depth + body mask + floor-plane fit as the stage's source
        footprint_sim_guard.install(bench)
        print("SIM_UI_GUARD footprint (floor_plane on)", flush=True)
    live = LiveSim(bench, det, head_detector=head, jev_factory=lambda mode: FakeJev(mode=mode))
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
        if ports:
            x, y, yaw = bench.home
            SV.spawn_lying(bench, (x, y), yaw, np.random.default_rng(args.seed))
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
    serve(live, token, args.host, port, nav_planner=nav_planner, behaviour_endpoint=ports.control_endpoint if ports else None)
    time.sleep(1.0)
    with socket.socket() as probe:                                   # the server thread logs a bind error and dies: check it listens
        if probe.connect_ex((args.host, port)) != 0:
            raise RuntimeError(f"the UI server is not listening on {args.host}:{port}")
    if args.controller == "sonic":                                   # the web server is up first: the deploy is stopped by 0.5 s without stepping
        settle()
    if ports:                                                        # the supervisor waits for rt/lowstate: the simulator steps from here on
        sup_dir = Path(run_dir) / "sup"
        sup = SV.start_supervisor(SV.sim_config(ports, sup_dir, bench.link.domain, args.deploy_dir, args.deploy_ld, args.overrun_factor), Path(run_dir), os.environ["ISAAC_PYSH"])
        SUPERVISOR.update(proc=sup, link=bench.deploy.link, port=ports.sonic, dir=sup_dir)
        print(f"SIM_UI_SUPERVISOR pid {sup.pid} control {ports.control_endpoint} gateway {ports.input_endpoint}", flush=True)
    print(f"SIM_UI_READY http://{args.host}:{port}/#token={token}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())              # a stop request ends the loop; the cleanup below runs
    signal.signal(signal.SIGINT, lambda *_: STOP.set())
    t_end, wall0, sim0 = time.time() + args.seconds, time.perf_counter(), bench.sim.t
    while time.time() < t_end and not STOP.is_set():
        if ports:
            bench.sim.render_paused = not bench.deploy.sensors_allowed
        bench.sim.step()
        live.after_step()
    report_run(bench, live, bench.sim.t - sim0, time.perf_counter() - wall0)
    print("SIM_UI_DONE", flush=True)


def report_run(bench, live, sim_s: float, wall_s: float) -> None:
    """Real-time factor (simulated s per wall s of the serving loop), how far the simulator fell behind the wall clock, the sensor frame rate,
    and (supervised) the supervisor's own worst loop period once it has ended."""
    prof = bench.sim.prof_snapshot()
    print(f"SIM_UI_PERF rtf {sim_s / max(wall_s, 1e-9):.3f} sim_s {sim_s:.0f} sensor_frames {live.snap['frame']} sensor_hz {live.snap['frame'] / max(sim_s, 1e-9):.2f} "
          f"lag_max_s {prof['lag_max']:.3f} lag_gt50ms {prof.get('lag_gt50ms', 0)} lag_gt100ms {prof.get('lag_gt100ms', 0)}", flush=True)
    if SUPERVISOR:
        SV.shutdown_supervisor(SUPERVISOR["proc"], SUPERVISOR["link"], lambda: bench.sim.advance(0.05))
        print("SIM_UI_SUPERVISOR_SUMMARY", json.dumps({k: v for k, v in SV.supervisor_summary(SUPERVISOR["dir"]).items() if k in ("loop", "unsafe_writes", "counters", "state")}), flush=True)


FAILED = False
try:
    main()
except Exception:
    print("SIM_UI_TRACEBACK", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    try:
        if SUPERVISOR:                                               # only what this process started: the supervisor group and the deploys it reported
            SV.stop_supervisor(SUPERVISOR["proc"])
            SV.kill_deploys(SUPERVISOR["link"].pids, SUPERVISOR["port"])
        if "bench" in globals() and hasattr(bench.deploy, "close"):
            bench.deploy.close()
    except Exception:  # noqa: BLE001
        pass
    app.close()
if FAILED:
    sys.exit(1)
