"""python -m humanoid_arc_bme.onboard.runtime {observe|serve|preflight} ...

observe    read and publish only (Foxglove / JSONL), never commands:
           observe --io fake|unitree [--iface enp2s0] --camera none|fake|realsense --jsonl out.jsonl --foxglove 8765 --mcap out.mcap --seconds 10
serve      the operator runtime + web UI. Starts DISARMED; nothing moves until an operator arms in the UI:
           serve --io fake|unitree [--iface eth0] [--models DIR] [--shadow DIR] [--port 8080] [--allow-lowcmd]
                 [--limits config/g1_limits_firstwalk.yaml] [--lan --lan-plain-http-ack]
           The UI binds 127.0.0.1: use an SSH tunnel from the laptop (default, recommended). --lan (0.0.0.0, plain
           HTTP: the token can be sniffed and the robot driven) is refused unless --lan-plain-http-ack is also given.
preflight  read-only checks (versions, network, disk, clock, config, models; --listen S subscribes to rt/lowstate):
           preflight [--iface eth0] [--listen 3] [--models DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from .camera import FakeCamera, RealSenseCamera
from .io.fake import FakeRobotIO
from .loop import Runtime
from .telemetry import FoxgloveSink, JsonlSink, MemorySink, MultiSink

ROOT = Path(__file__).resolve().parents[3]


def _map_tilt(rt):
    """() -> (waist angles, roll, pitch, pelvis height) from a fresh robot state, or None (the map then uses the scan as it is)."""
    from .footprint_wiring import STATE_MAX_AGE_S, roll_pitch
    from humanoid_arc_bme.onboard.nav.footprint_guard import WAIST_JOINTS, FootprintConfig

    def tilt():
        st, age = getattr(rt, "state", None), getattr(rt, "state_age", None)
        if st is None or age is None or age > STATE_MAX_AGE_S:
            return None
        joints = dict(zip(st.joint_names, st.joint_pos))
        if not all(n in joints for n in WAIST_JOINTS):
            return None
        return ([float(joints[n]) for n in WAIST_JOINTS], *roll_pitch(st.imu.quat), FootprintConfig().pelvis_height_m)

    return tilt


def default_config_dir() -> Path:
    """G1_RUNTIME_CONFIG, else <repo>/config (checkout or --symlink-install), else share/g1_runtime_ros/config of a colcon
    install (found through AMENT_PREFIX_PATH, which `source install/setup.bash` sets)."""
    env = os.environ.get("G1_RUNTIME_CONFIG")
    if env:
        return Path(env)
    if (ROOT / "config" / "g1_limits.yaml").is_file():
        return ROOT / "config"
    for prefix in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep):
        d = Path(prefix) / "share" / "g1_runtime_ros" / "config"
        if prefix and (d / "g1_limits.yaml").is_file():
            return d
    return ROOT / "config"


def build(args, clock=time.monotonic, sleep=time.sleep) -> Runtime:
    if args.io == "fake":
        io = FakeRobotIO(clock)
    else:
        from .io.unitree import UnitreeG1IO

        io = UnitreeG1IO(args.iface, clock=clock)
    cams = {"none": [], "fake": [FakeCamera(clock)], "realsense": None}[args.camera]
    if cams is None:
        cams = [RealSenseCamera(clock)]
    sinks = []
    if args.jsonl:
        sinks.append(JsonlSink(args.jsonl))
    if args.foxglove is not None or args.mcap:
        sinks.append(FoxgloveSink(port=args.foxglove, mcap_path=args.mcap))
    sink = MultiSink(*sinks) if sinks else MemorySink()
    return Runtime(io, sink, cams, hz=args.hz, clock=clock, sleep=sleep)


def lan_addresses() -> list[str]:
    try:
        out = subprocess.run(["ip", "-4", "-o", "addr"], capture_output=True, text=True, timeout=3).stdout
        return [ln.split()[3].split("/")[0] for ln in out.splitlines() if " inet " in ln and not ln.split()[3].startswith("127.")]
    except Exception:  # noqa: BLE001
        return []


def resolve_bind(args) -> str:
    """Address the UI binds to. Default 127.0.0.1 (SSH tunnel). `--bind tailscale` or `--bind 100.x.y.z` binds a Tailscale
    address (100.64.0.0/10): WireGuard-encrypted and reachable only by your tailnet, so it does not need --lan. Anything else
    must go through --lan / --lan-plain-http-ack."""
    import ipaddress

    want = getattr(args, "bind", None)
    if want == "local" and not args.lan:                  # the robot's own LAN (Wi-Fi) address only; plain HTTP, see check_lan
        robot_net = ipaddress.ip_network("192.168.123.0/24")       # the G1's internal wired network: never the UI
        home = ipaddress.ip_network("192.168.0.0/16")
        found = [a for a in lan_addresses() if ipaddress.ip_address(a) in home and ipaddress.ip_address(a) not in robot_net]
        if not found:
            raise LanRefused("--bind local: no 192.168.x.x address on this host (is the Wi-Fi connected?)")
        return found[0]
    if args.lan or not want:
        return "0.0.0.0" if args.lan else "127.0.0.1"
    cgnat = ipaddress.ip_network("100.64.0.0/10")
    if want == "tailscale":
        cands = []
        try:
            import psutil

            cands = [a.address for addrs in psutil.net_if_addrs().values() for a in addrs if a.family.name == "AF_INET"]
        except ImportError:
            cands = lan_addresses()
        found = [a for a in cands if ipaddress.ip_address(a) in cgnat]
        if not found:
            raise LanRefused("--bind tailscale: no Tailscale address (100.64.0.0/10) on this host")
        return found[0]
    try:
        ok = ipaddress.ip_address(want) in cgnat
    except ValueError:
        ok = False
    if not ok:
        raise LanRefused(f"--bind {want!r} is not a Tailscale address (100.64.0.0/10); use --lan with --lan-plain-http-ack for others")
    return want


def redact_argv(argv) -> list[str]:
    """UI-08: never log the token."""
    out, skip = [], False
    for a in argv:
        if skip:
            out.append("<redacted>")
            skip = False
        elif a == "--token":
            out.append(a)
            skip = True
        elif a.startswith("--token="):
            out.append("--token=<redacted>")
        else:
            out.append(a)
    return out


def refuse_sim_only(acfg, path) -> None:
    """The real-robot `serve --autonomy` must never start from a simulator-only config (top-level `sim_only: true`, written by the sim yaml generator).
    The simulator session (isaac/session.py) does not go through here and loads such files normally."""
    if isinstance(acfg, dict) and acfg.get("sim_only"):
        raise SystemExit(f"serve --autonomy refused to start: {path} is marked sim_only: true (simulator-only settings, unverified on the robot). "
                         f"Use config/autonomy.yaml.")


class LanRefused(SystemExit):
    pass


def check_lan(args) -> None:
    """UI-05: plain HTTP on 0.0.0.0 only with an explicit acknowledgement."""
    if getattr(args, "lan", False) and not getattr(args, "lan_plain_http_ack", False):
        raise LanRefused("--lan serves plain HTTP on 0.0.0.0: anyone on the network path can read the token and drive the "
                         "robot. Use the default 127.0.0.1 with `ssh -L 8080:127.0.0.1:8080 <user>@<jetson>`. If you must, "
                         "add --lan-plain-http-ack (wired robot network only, never Wi-Fi).")
    if getattr(args, "bind", None) == "local" and not getattr(args, "lan_plain_http_ack", False):
        raise LanRefused("--bind local serves plain HTTP on the local network (token readable on the path): add --lan-plain-http-ack")


def build_operator(args, clock=time.monotonic):
    """Everything `serve` needs, without starting threads. Returns (runtime, web app, token)."""
    import yaml

    from humanoid_arc_bme.onboard.api.safety import SafetyLayer, Watchdog, load_limits

    from .controllers import FakeController, FakeLocoClient, PolicyController, ShadowPolicy, VendorLocoController, list_policies, make_loco_client
    from .operator import load_operator_limits
    from .operator_runtime import OperatorRuntime, RuntimeConfig
    from .path_follow import load_nav
    from .runlog import RunLog, new_run_dir
    from .web.server import WebApp

    check_lan(args)
    cfg_dir = Path(args.config_dir) if args.config_dir else default_config_dir()
    rcfg = yaml.safe_load((cfg_dir / "robot_runtime.yaml").read_text())
    lim_arg = getattr(args, "limits", None)
    limits_path = cfg_dir / "g1_limits.yaml"
    if lim_arg:  # a path, or a file name inside the config directory
        limits_path = Path(lim_arg).expanduser()
        if not limits_path.is_file() and (cfg_dir / limits_path.name).is_file():
            limits_path = cfg_dir / limits_path.name
    limits = load_limits(limits_path)
    op = load_operator_limits(limits_path, limits.base_vel_max)
    safety = SafetyLayer(limits, Watchdog(0.1))
    lc = rcfg.get("lowcmd", {})
    if args.io == "fake":
        io = FakeRobotIO(clock)
    else:
        from .io.unitree import UnitreeG1IO

        io = UnitreeG1IO(args.iface, clock=clock, enable_lowcmd=args.allow_lowcmd, hold_kp=lc.get("hold_kp"), hold_kd=lc.get("hold_kd"),
                         damping_kd=float(lc.get("damping_kd", 8.0)))
    v = rcfg.get("vendor", {})
    vkw = dict(send_hz=float(v.get("send_hz", 10.0)), cmd_duration_s=float(v.get("cmd_duration_s", 0.4)),
               max_consecutive_errors=int(v.get("max_consecutive_errors", 3)), clock=clock)
    controllers: dict = {}
    if args.io == "fake":
        controllers["fake"] = FakeController()
        controllers["vendor"] = lambda: VendorLocoController(FakeLocoClient(), **vkw)  # UI dry run: a fake LocoClient
    else:
        controllers["vendor"] = lambda: VendorLocoController(make_loco_client(float(v.get("rpc_timeout_s", 0.25))), **vkw)
    if getattr(args, "groot", False):
        from .groot_controller import FakeTransport, GrootPlannerController, ZmqPubTransport, deploy_start, find_deploy

        endpoint = (rcfg.get("groot") or {}).get("endpoint", "tcp://127.0.0.1:5556")
        sonic_input = (rcfg.get("groot") or {}).get("sonic_input_endpoint")    # set: the behaviour supervisor owns 5556; we connect to its gateway
        ub_order = str((rcfg.get("groot") or {}).get("upper_body_order", "sonic"))   # the SONIC deploy reads its own slot order
        if ub_order not in ("sonic", "ours"):
            raise SystemExit(f"robot_runtime.yaml groot.upper_body_order: sonic | ours, not {ub_order!r}")
        stand = str((rcfg.get("groot") or {}).get("stand_on_disarm", "stream"))       # stream: IDLE until re-arm (the robot keeps standing)
        wm = (rcfg.get("groot") or {}).get("walk_mode", 1)                         # 1 | 2 | auto (SONIC speed ranges: see groot_controller)
        wm = wm if wm == "auto" else int(wm)
        if stand not in ("stream", "burst"):
            raise SystemExit(f"robot_runtime.yaml groot.stand_on_disarm: stream | burst, not {stand!r}")
        gc = rcfg.get("groot") or {}
        # BLOCKER-1: the facing reference survives serve restarts in this file (the robot only; the fake IO has no deploy)
        fpath = None if args.io == "fake" else str(Path(gc.get("facing_state_path", "~/g1_runs/facing_state.json")).expanduser())
        di = str(gc.get("deploy_identity", "proc"))
        if di not in ("proc", "none"):                   # any other value would silently disable the BLOCKER-A check
            raise SystemExit(f"robot_runtime.yaml groot.deploy_identity: proc | none, not {di!r}")
        try:                                    # MEDIUM-5: a wrong limits / walk-mode combination stops serve here, not at every tick
            groot = GrootPlannerController(FakeTransport() if args.io == "fake" else
                                           (ZmqPubTransport(sonic_input, connect=True) if sonic_input else ZmqPubTransport(endpoint)),
                                           enabled=True, limits=limits, upper_body_order=ub_order, stand_on_disarm=stand, walk_mode=wm,
                                           start_control=bool(gc.get("start_control", False)),   # ARM also starts the deploy's policy (robot_runtime.yaml)
                                           min_walk_speed=float(gc.get("min_walk_speed", 0.0)), walk_hysteresis=gc.get("walk_hysteresis"), walk_wz_max=gc.get("walk_wz_max"), steady_upper_body=bool(gc.get("steady_upper_body", False)),
                                           facing_state_path=fpath, allow_walk_mode_2=bool(gc.get("allow_walk_mode_2", False)),
                                           deploy_identity=(find_deploy if args.io != "fake" and di == "proc" else None),
                                           deploy_age=(deploy_start if args.io != "fake" and di == "proc" else None),
                                           identity_off=(args.io != "fake" and di == "none"),
                                           facing_resync=bool(gc.get("facing_resync", False)),
                                           auto_deploy_restart=bool(gc.get("auto_deploy_restart", True)))
        except ValueError as e:
            raise SystemExit(f"serve --groot refused to start: {e} (limits file {limits_path})")
        if groot.identity_off:                           # P6 LOW-3: bench only, and loud about it
            print("WARNING: groot.deploy_identity none: the SONIC deploy identity check is OFF (bench only). A restarted deploy is NOT "
                  "detected; never use this configuration on the robot.", file=sys.stderr, flush=True)
        # P6 MEDIUM-2: the obstacle memory's release-by-motion counts only speeds the robot really walks at (the controller's dead band;
        # with walk_hysteresis the START speed); travel toward a remembered obstacle counts at any speed (obstacle_stage.move_eps_mps)
        walk_min = max(0.3, float(groot.min_walk_speed or 0.0), groot.wh_start if groot.wh_enabled else 0.0)
        if getattr(args, "deploy_restarted", False):
            groot.confirm_deploy_restarted()
        controllers.pop("vendor", None)         # with --groot the vendor controller is not selectable (MEDIUM-5)
        controllers["groot"] = groot
    height = float(rcfg.get("policy_height", 0.78))
    for d in (list_policies(args.models) if args.models else []):
        controllers[f"policy:{d.name}"] = (lambda d=d: PolicyController(d, io, safety, height=height))
    shadow = ShadowPolicy(args.shadow, height=height) if args.shadow else None
    cams = {"none": [], "fake": [FakeCamera(clock)], "realsense": None}[args.camera]
    if cams is None:
        cams = [RealSenseCamera(clock)]
    nav, nav_why = load_nav(rcfg.get("nav_module"), rcfg, clock)
    run_dir = new_run_dir(args.log_root or rcfg.get("log_root", "~/g1_runs"))
    runlog = RunLog(run_dir, state_log_hz=float(rcfg.get("state_log_hz", 10.0)))
    sink = FoxgloveSink(port=args.foxglove) if args.foxglove is not None else None
    # With --groot the deploy owns the motors (debug mode): the vendor controller's motion-service RPCs would only fail, and arming
    # it by mistake is wrong, so groot is the default controller.
    default_ctl = "groot" if getattr(args, "groot", False) else "vendor"
    rt = OperatorRuntime(io, controllers, op, safety, runlog, sink=sink, cameras=cams, cfg=RuntimeConfig.from_dict(rcfg), shadow=shadow,
                         nav=nav, default_controller=default_ctl, clock=clock)
    rt._log_event("startup", {"argv": redact_argv(sys.argv), "io": args.io, "lan": args.lan, "allow_lowcmd": args.allow_lowcmd,
                              "nav": nav_why, "config_dir": str(cfg_dir), "limits_file": str(limits_path),
                              "limits_sha256": hashlib.sha256(limits_path.read_bytes()).hexdigest(),
                              "limits_validated": limits.validated_on_robot})
    rt.limits_path = limits_path
    if getattr(args, "groot", False) and hasattr(rt.obstacle, "walk_min_mps"):
        rt.obstacle.walk_min_mps = walk_min
    if getattr(args, "groot", False) and controllers["groot"].identity_off:
        rt._log_event("deploy_identity_off", {"warning": "groot.deploy_identity none: bench only"})
    if getattr(args, "groot", False):                    # walk start at the controller's start speed, not at the 0.03 m/s ramp tick (2026-11-28)
        g = controllers["groot"]
        start = g.wh_start if g.wh_enabled else float(g.min_walk_speed or 0.0)
        if (rcfg.get("groot") or {}).get("walk_start_floor", True) and start > 0.0:
            rt.sup.ramp.start_floor = start
    if hasattr(rt.obstacle, "cap_flip_ticks"):           # command shaping (2026-11-28): defaults on here; obstacle_stage: in the yaml overrides
        from humanoid_arc_bme.onboard.nav.obstacle_stage import RECOMMENDED_CAP_FLIP_S, RECOMMENDED_CAP_FLIP_TICKS, RECOMMENDED_WALK_HOLD_S
        rt.obstacle.cap_flip_ticks, rt.obstacle.cap_flip_s, rt.obstacle.walk_hold_s = (
            RECOMMENDED_CAP_FLIP_TICKS, RECOMMENDED_CAP_FLIP_S, RECOMMENDED_WALK_HOLD_S)
    if hasattr(rt.obstacle, "memory_confirm_frames"):     # memory glitch debounce (sim c2g 2026-11-28); obstacle_stage: in the yaml overrides
        from humanoid_arc_bme.onboard.nav.obstacle_stage import RECOMMENDED_CONFIRM_FRAMES, RECOMMENDED_CONFIRM_S
        rt.obstacle.memory_confirm_frames, rt.obstacle.memory_confirm_s = RECOMMENDED_CONFIRM_FRAMES, RECOMMENDED_CONFIRM_S
    if rcfg.get("obstacle_stage"):                       # guard mode / turn clearances (default: the ramp mode as before)
        from humanoid_arc_bme.onboard.nav.obstacle_stage import configure
        try:
            configure(rt.obstacle, rcfg["obstacle_stage"])
        except (ValueError, TypeError) as e:
            raise SystemExit(f"robot_runtime.yaml obstacle_stage: {e}")
        rt._log_event("obstacle_stage_config", {"mode": rt.obstacle.mode, **{k: v for k, v in rcfg["obstacle_stage"].items()}})
    if os.environ.get("G1_APPROACH") == "1" and hasattr(rt.obstacle, "d_margin"):
        from humanoid_arc_bme.onboard.nav.obstacle_stage import approach
        approach(rt.obstacle)
        rt._log_event("approach_mode", {"d_margin": rt.obstacle.d_margin, "hard_floor_m": rt.obstacle.hard_floor_m})
        print(f"CLOSE APPROACH: the guard lets the robot walk to about {rt.obstacle.d_margin + 0.15:.2f} m from its centre line", flush=True)
    rt.autonomy = None
    if getattr(args, "autonomy", None):
        from .autonomy_main import build_autonomy, load_config

        acfg = load_config(args.autonomy)
        refuse_sim_only(acfg, args.autonomy)
        extra = {}
        if os.environ.get("G1_FETCH") == "1":
            from .fetch_support import GuardCamera, StandInHands
            if str((acfg.get("obstacle", {}) or {}).get("source")) == "footprint":
                extra["camera"] = GuardCamera(rt)          # the guard's process owns the depth camera
            if os.environ.get("G1_NO_HANDS") != "0":       # no Dex3 hands fitted
                extra["hands"] = StandInHands(limits)
                print("NO HANDS: hand readings are pretended, no hand command is sent", flush=True)
        rt.autonomy = build_autonomy(rt, acfg, controller=None, **extra)
        rt.autonomy_cfg = acfg
        if nav is not None and hasattr(nav, "require_external_pose"):
            nav.require_external_pose = True            # the localizer feeds the follower (autonomy loop); without it: stop, not dead-reckon
    rt.sensors = None
    if getattr(args, "sensors", None):                 # map-and-drive: lidar + DLIO only, no camera / arm / task stack
        from .autonomy_main import build_sensors, load_config

        acfg = load_config(args.sensors)
        refuse_sim_only(acfg, args.sensors)
        rt.sensors, rt.autonomy_cfg = build_sensors(acfg), acfg
    from .mapview import MapService, MapView
    from .resources import ResourceMonitor

    oc = (getattr(rt, "autonomy_cfg", None) or {}).get("obstacle", {}) or {}
    src = rt.autonomy if rt.autonomy is not None else rt.sensors
    if src is not None and oc.get("source", "none") == "footprint":
        # Lidar + depth camera + own-body mask + 2D memory (nav/footprint_guard): sees low objects the lidar alone misses. Same fail-closed contract.
        from .footprint_wiring import build_footprint_worker

        try:
            worker, rt.footprint_closers = build_footprint_worker(rt, src, rt.autonomy_cfg, clock=clock, separate_process=True)
        except (RuntimeError, ValueError) as exc:
            raise SystemExit(f"obstacle guard (footprint) not started: {exc}")
        rt.obstacle.distance = worker
        rt.obstacle_info = None
    elif src is not None and oc.get("source", "none") == "lidar":
        # Every drive mode goes through rt.obstacle (WASD, curvature, waypoints / map goals). With the lidar as its distance
        # source a wall ahead slows and stops the robot, and a silent lidar stops it (fail closed).
        if src.hub.lidar is None:
            raise SystemExit("autonomy.yaml: obstacle.source is 'lidar' but lidar.enabled is false")
        from humanoid_arc_bme.onboard.nav.lidar_distance import LidarDistance

        if os.environ.get("G1_LEVEL", "1") != "0":
            from ..nav.tilt_level import TorsoLeveler

            src.hub.lidar.leveler = rt.leveler = TorsoLeveler(clock)
        rt.obstacle.distance = LidarDistance(src.hub.lidar, clock=clock, **{k: v for k, v in oc.items() if k != "source"})
        rt.obstacle_info = None

    # Someone moving the robot (nav/disturbance_guard): the odometry pose does not match the walking command -> zero and stand (inhibit).
    # The page's Walking card switches it; it STARTS off unless G1_PUSH_GUARD=1: on Isaac click-to-go routes it still stops some walks that nobody touched (docs/ROBOT_MERGE_WEDNESDAY.md section 19).
    # The pose carries DlioSource's own stamp (time.monotonic, the clock used here); the guard ignores a pose older than 0.3 s.
    if src is not None and src.hub.localizer is not None:
        from humanoid_arc_bme.onboard.nav.disturbance_guard import DisturbanceGuard

        _loc = src.hub.localizer

        def _push_pose():
            est = _loc.estimate(clock())
            return None if est is None or not est.healthy else (est.pose.position[0], est.pose.position[1], est.pose.yaw(), est.stamp)

        rt.push_guard, rt.push_pose = DisturbanceGuard(), _push_pose
        rt.push_on = os.environ.get("G1_PUSH_GUARD", "0") == "1"
        print(f"push guard: {'ON' if rt.push_on else 'off'} (switch: Walking card)", file=sys.stderr, flush=True)   # stderr: stdout carries machine-read lines

    rt.resources = ResourceMonitor()
    rt.mapview = rt.mapsvc = None
    if os.environ.get("G1_NO_MAP") == "1":      # the map is advisory; this frees CPU for the 50 Hz control loop
        pass
    elif src is not None and (src.hub.lidar is not None or src.hub.localizer is not None):
        # 60 s: with 15 s the floor seen earlier turned unknown again and routes ended elsewhere; with 10 min (tried 2026-12-11) stale points
        # turned the map red and planning slow. Longer needs erasing what the lidar sees through.
        kw = {"keep_s": float(os.environ.get("G1_MAP_KEEP_S") or 60.0), "level_floor": True, "see_through": True, "confirm_scans": 2, "erase_scans": 4}
        if os.environ.get("G1_MAP_PROCESS", "1") != "0":    # map, costmap and planner away from the control loop's interpreter
            from .map_process import RemoteMapView

            rt.mapview = RemoteMapView(**kw)
        else:
            rt.mapview = MapView(**kw)
        rt.mapview.set_forget_stale(True)       # page switch, on by default (operator, 2026-12-16)
        if rt.nav is not None and hasattr(rt.nav, "plan_goal"):
            from .planner2d import connect
            connect(rt.nav, rt.mapview, rt.obstacle, float((rcfg.get("groot") or {}).get("min_walk_speed", 0.3)), clock,
                    route_clearance_m=(rcfg.get("planner") or {}).get("route_clearance_m"))
            rt.nav.lock = rt.lock
            from humanoid_arc_bme.onboard.runtime.path_follow import TUNE, set_goal_speed, set_walk_floor

            # on unless G1_WALK_FLOOR=0: below 0.3 m/s the robot stands, so a turn must not slow under it (page: Walking card)
            set_walk_floor(os.environ.get("G1_WALK_FLOOR", "") != "0")
            TUNE["start_speed"] = 0.0 if os.environ.get("G1_WALK_START") == "0" else 0.3      # a walk starts at 0.3, not from zero
            TUNE["walk_wz_max"] = (rcfg.get("groot") or {}).get("walk_wz_max")      # the same limit the controller applies
            print(f"click-to-go speed: {set_goal_speed(rt.sup.lim.vx_max, rt.sup.lim.wz_max):.2f} m/s", flush=True)
            if args.io != "fake":       # the page's sliders survive a restart (G1_GOAL_SPEED, when given, wins)
                from humanoid_arc_bme.onboard.runtime.path_follow import restore_walk_speed
                rt.walk_file = Path("~/g1_runs/walk_speed.json").expanduser()
                print(restore_walk_speed(rt.walk_file, rt.sup.lim.vx_max, rt.sup.lim.wz_max), flush=True)
            if rt.sup.lim.vx_max < 0.32:
                print("click-to-go WILL NOT WALK: the limits file allows less than the robot's walking speed (use g1_limits_today.yaml)", flush=True)
            rt.nav.held_fn = lambda: bool(rt.sup.motion_authorised(rt.clock()))      # HOLD accepted, not just pressed
            rt.nav.start_replanner()
        from .nav_log import NavLog

        rt.navlog = NavLog(rt.runlog.dir, rt.mapview)
        if rt.nav is not None and hasattr(rt.nav, "plan_goal"):
            rt.nav.navlog = rt.navlog
        rt.mapsvc = MapService(rt.mapview, src.hub.lidar, src.hub.localizer, nav=rt.nav, nav_lock=rt.lock, tilt_fn=None if getattr(rt, "leveler", None) else _map_tilt(rt))      # the lidar guard levels the scan itself
    token = args.token or os.environ.get("G1_RUNTIME_TOKEN") or secrets.token_urlsafe(18)
    host = resolve_bind(args)
    from humanoid_arc_bme.behaviour.endpoint import resolve
    from humanoid_arc_bme.ui.backend import BehaviourProxy

    sup_ep, sup_err = resolve()                 # config/behaviour.yaml control_endpoint: the supervisor's own file, one source
    print(f"behaviour supervisor: {sup_ep}" if sup_ep else f"behaviour panel OFF ({sup_err}); STOP and the rest of the page work",
          file=sys.stderr, flush=True)        # stderr: stdout's first line is machine-read by launchers (tests/onboard/ui_latency_probe.py)
    app = WebApp(rt, token, host=host, port=args.port if args.port is not None else int(rcfg.get("web_port", 8080)),
                 behaviour=BehaviourProxy(sup_ep, error=sup_err))
    return rt, app, token


def _start_gateway(rt, args) -> str:
    """Start the autonomy loop and the FastAPI command gateway (its own thread). Returns the gateway token."""
    from .command_gateway import StackCommandService, serve as serve_gateway

    loop = rt.autonomy
    gw = rt.autonomy_cfg.get("gateway", {})
    service = StackCommandService(loop.stack, lambda: loop.latest, loop.lock)
    token = secrets.token_urlsafe(24)
    loop.start()
    threading.Thread(target=serve_gateway, kwargs=dict(service=service, token=token, host=gw.get("host", "127.0.0.1"),
                                                       port=int(gw.get("port", 8090))), name="command-gateway", daemon=True).start()
    tok_file = Path(rt.runlog.dir) / "gateway_token"
    try:                                        # review LOW-7: the token goes to a 0600 file in the run dir, not to the console
        tok_file.write_text(token)
        os.chmod(tok_file, 0o600)
        hint = f"token in {tok_file}"
    except OSError:
        hint = f"token ...{token[-4:]} (could not write {tok_file})"
    print(f"  autonomy ON. Arm in the UI, hold the HOLD input while a task runs; commands: command gateway on "
          f"{gw.get('host', '127.0.0.1')}:{gw.get('port', 8090)} ({hint})", flush=True)
    return token


def serve(args) -> int:
    try:
        check_lan(args)
    except LanRefused as e:
        print(f"refused: {e}", file=sys.stderr, flush=True)
        return 2
    rt, app, token = build_operator(args)
    app.make_server()
    hosts = lan_addresses() if args.lan else [app.host]
    print("humanoid_arc_bme.onboard.runtime operator UI (DISARMED; nothing moves until you arm in the UI)", flush=True)
    if args.lan:
        print("  WARNING: --lan, plain HTTP on 0.0.0.0: the token can be sniffed; wired robot network only", flush=True)
    elif app.host == "127.0.0.1":
        print(f"  bound to 127.0.0.1 only: from the laptop use  ssh -L {app.port}:127.0.0.1:{app.port} <user>@<robot-ip>", flush=True)
    elif getattr(args, "bind", None) == "local":
        print(f"  bound to {app.host} only (local network, PLAIN HTTP: the token can be read on this network)", flush=True)
    else:
        print(f"  bound to {app.host} only (Tailscale, WireGuard-encrypted); the token is still required", flush=True)
    print(f"  limits: {rt.limits_path} (validated_on_robot={rt.safety.limits.validated_on_robot})", flush=True)
    print(f"  run log: {rt.runlog.dir}", flush=True)
    done = threading.Event()

    def _sig(*_a):
        done.set()

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    rt.start()
    app.start()
    g = rt._factories.get("groot")                 # an instance for groot (not a factory)
    if getattr(g, "deploy_identity", None) is not None and g.facing_state_path is not None:
        from .deploy_heading import watch            # our heading reference = the one the deploy prints (deploy_heading.py)

        watch(g, Path(g.facing_state_path).parent, rt._safe_log)
    if rt.autonomy is not None:
        if getattr(rt.autonomy, "spinner", None) is not None:
            rt.autonomy.spinner.start()          # the rclpy nodes of the Livox / DLIO sources must be spun
        _start_gateway(rt, args)
    elif getattr(rt, "sensors", None) is not None:
        rt.sensors.spinner.start()
    if getattr(rt, "mapsvc", None) is not None:
        rt.mapsvc.start()
    for h in hosts:                             # last startup lines, so they are what is left on screen (deploy/sonic greps them)
        print(f"  open: http://{h}:{app.port}/#token={token}", flush=True)
    print(f"  port: {app.port}", flush=True)
    print(f"  token: {token}", flush=True)
    from .stall_trace import StallTracer

    tracer = StallTracer(lambda: rt.ticks, rt._safe_log).start()      # names what ran when the loop stalls (run log: loop_stall)
    t_start = time.monotonic()
    try:
        while not done.wait(0.5):
            if args.seconds and time.monotonic() - t_start > args.seconds:
                break
    finally:
        tracer.close()
        if getattr(rt, "mapsvc", None) is not None:
            rt.mapsvc.close()
        if hasattr(getattr(rt, "mapview", None), "close"):
            rt.mapview.close()
        for close in reversed(getattr(rt, "footprint_closers", ()) or ()):
            try:
                close()
            except Exception as e:  # noqa: BLE001 - one failed close must not skip the others, the disarm or the logs
                print(f"shutdown: {type(e).__name__}: {e}")
        if rt.autonomy is not None:
            rt.autonomy.close()
        if getattr(rt, "sensors", None) is not None:
            rt.sensors.close()
        rt.close()  # disarms ("shutdown") -> controller safe state, closes logs
        app.close()
    print(f"stopped; logs in {rt.runlog.dir}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="humanoid_arc_bme.onboard.runtime", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["observe", "serve", "preflight"])
    ap.add_argument("--io", choices=["fake", "unitree"], default="fake")
    ap.add_argument("--iface", default=None, help="network interface to the robot (unitree io), e.g. eth0")
    ap.add_argument("--camera", choices=["none", "fake", "realsense"], default="none")
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="observe: duration (default 10); serve: 0 = until Ctrl-C")
    ap.add_argument("--jsonl")
    ap.add_argument("--foxglove", type=int, default=None, metavar="PORT", help="serve the Foxglove WebSocket on 127.0.0.1:PORT")
    ap.add_argument("--mcap")
    ap.add_argument("--models", default=None, help="serve/preflight: directory of policy dirs (policy.onnx + layout.json)")
    ap.add_argument("--shadow", default=None, help="serve: run this policy dir in shadow mode (computes, logs, never sends)")
    ap.add_argument("--lan", action="store_true", help="serve: bind 0.0.0.0 (default 127.0.0.1; needs --lan-plain-http-ack)")
    ap.add_argument("--lan-plain-http-ack", action="store_true",
                    help="serve: acknowledge that --lan is plain HTTP (token sniffable, anyone on the path can drive)")
    ap.add_argument("--bind", default=None, metavar="tailscale|IP",
                    help="serve: bind the UI to a Tailscale address (100.64.0.0/10) instead of 127.0.0.1; token still required")
    ap.add_argument("--limits", default=None, help="serve: S1 + operator limits file (default <config>/g1_limits.yaml; "
                                                   "first walk: g1_limits_firstwalk.yaml)")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--token", default=None, help="serve: fixed token (default: random, printed)")
    ap.add_argument("--groot", action="store_true", help="serve: register the GR00T planner controller (the deploy runs with --input-type zmq_manager)")
    ap.add_argument("--deploy-restarted", action="store_true", help="serve --groot: the SONIC deploy was (re)started for this session: the next "
                    "ARM starts the policy and fixes a new facing reference (required when ~/g1_runs/facing_state.json is missing)")
    ap.add_argument("--sensors", default=None, metavar="YAML", help="serve: map-and-drive mode: only the lidar + DLIO from this config (no camera, arm or task stack); obstacle.source: lidar then guards every drive mode")
    ap.add_argument("--autonomy", default=None, metavar="YAML", help="serve: run the autonomy stack from this config (config/autonomy.yaml); needs --groot for arm tasks")
    ap.add_argument("--allow-lowcmd", action="store_true", help="serve: create the gated rt/lowcmd path for the policy controller (Hold)")
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--log-root", default=None)
    ap.add_argument("--listen", type=float, default=0.0, help="preflight: subscribe to rt/lowstate for this many seconds")
    args = ap.parse_args(argv)
    if args.mode == "serve":
        return serve(args)
    if args.mode == "preflight":
        from . import preflight

        text, code = preflight.report(preflight.run_all(args.iface, args.listen, args.models, args.config_dir or default_config_dir(),
                                                        args.log_root or "~/g1_runs"))
        print(text)
        return code
    rt = build(args)
    try:
        print(json.dumps(rt.run(args.seconds or 10.0), indent=1))
    finally:
        rt.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
