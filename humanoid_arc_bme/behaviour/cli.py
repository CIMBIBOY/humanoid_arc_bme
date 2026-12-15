"""python -m humanoid_arc_bme.behaviour {check,run,sonic-stop} --config config/behaviour.yaml [overrides]

  check  no robot, no DDS: the deploy binary's patch markers, the plans (sha pins), the fall-guard spec. Exit 0 = the chain may run.
  run    the supervisor: DDS link (rt/lowstate, rt/lowcmd), SONIC gateway, control socket, 50 Hz loop. COMMANDS THE MOTORS after an
         operator `getup` (confirm_clear) on the control socket. Never started by anything else.
  sonic-stop  a deploy left running (after `release` or a crash): its own stop (damping) on SONIC's input port; --kill terminates it.

Refusals at start (exit 2, nothing sent): a patch marker missing ([start-gate] always; [handover] unless handover_hold is false;
[stop-gate] unless fall_guard is false: the explicit overrides, --no-handover-hold / --no-fall-guard), a plan failing its pin, a SONIC
deploy already running on this host, a run folder on a network filesystem, a non-loopback control / gateway endpoint.
Signals: SIGINT / SIGTERM = operator stop (SIGHUP ignored); the process exits only once nothing of ours writes and SONIC does not
write (idle, or after a damp of a lying robot), or after the operator's explicit `release` op (SONIC left running UNSUPERVISED, logged
as a fault). With SONIC balancing a standing robot a signal is POLICY_HOLD, never an exit. A fatal supervisor fault (the runner's
give-up tick counts) ends the loop with getup_runner's last words (lying: damping QUIT_DAMP_S; upright: frozen, then damping) and exit 3;
while SONIC holds the robot such a fault is not an exit: FAULT, still protecting (Supervisor._on_exception).
One supervisor per host: flock on /tmp/g1_behaviour.lock (mode 0666); refused when its ports are taken. getup_layout_overrides and sonic.exclusive_host: false need
sim_loopback.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

import yaml

from .fire_record import FireRecorder
from .standup_core import REPO
from .client import DEFAULT_ENDPOINT
from .stall import StallWatchdog

DEFAULT_CONFIG = REPO / "config" / "behaviour.yaml"


def load_config(path, args) -> dict:
    cfg = yaml.safe_load(Path(path).expanduser().read_text()) or {}
    son = cfg.setdefault("sonic", {})
    sup = cfg.setdefault("supervisor", {})
    for key, val in (("iface", args.iface), ("domain", args.domain), ("run_dir", args.run_dir)):
        if val is not None:
            cfg[key] = val
    for key, val in (("deploy_dir", args.deploy_dir), ("ld_library_path", args.deploy_ld), ("zmq_port", args.sonic_port)):
        if val is not None:
            son[key] = val
    if args.deploy_extra:
        son["extra_args"] = list(son.get("extra_args") or []) + args.deploy_extra.split()
    for key, val in (("control_endpoint", args.control), ("sonic_input_endpoint", args.sonic_input)):
        if val is not None:
            cfg[key] = val
    if args.sim_loopback:
        cfg["sim_loopback"] = True
        sup["vendor_mode_check"] = False                 # the simulator has no vendor motion service
    if args.no_fall_guard:
        sup["fall_guard"] = False
    if args.no_handover_hold:
        sup["handover_hold"] = False
    if args.auto_getup:
        sup["auto_getup"] = True
    return cfg


def sonic_config(cfg: dict):
    from .sonic_process import SonicConfig
    s, sup = dict(cfg["sonic"]), cfg.get("supervisor", {})
    s["deploy_dir"] = os.path.expanduser(str(s["deploy_dir"]))
    s["handover_hold"] = bool(sup.get("handover_hold", True))
    s["stop_gate"] = bool(sup.get("fall_guard", True))
    return SonicConfig(iface=str(cfg["iface"]), **s)


def sonic_port(cfg: dict) -> int:
    """SONIC's ZMQ input port (sonic.zmq_port, SonicConfig's default), without the rest of the deploy config."""
    from .sonic_process import SonicConfig
    return int((cfg.get("sonic") or {}).get("zmq_port", SonicConfig.zmq_port))


def chain_refusal(missing: list[str], sup: dict) -> str | None:
    """Fail closed on the binary: which missing markers stop the chain under this configuration (None = runs)."""
    need = {"start_gate"} | ({"handover"} if sup.get("handover_hold", True) else set()) | ({"stop_gate"} if sup.get("fall_guard", True) else set())
    bad = sorted(need & set(missing))
    if not bad:
        return None
    hint = {"start_gate": "the start gate (patch 1) is required", "handover": "patch 2 (or --no-handover-hold)",
            "stop_gate": "patch 3 (or --no-fall-guard: NO fall reflex)"}
    return "the SONIC deploy binary lacks " + ", ".join(f"[{m.replace('_', '-')}] ({hint[m]})" for m in bad)


def load_guard_spec(cfg: dict) -> dict:
    fg = cfg.get("fall_guard") or {}
    p = Path(str(fg.get("spec", "standup/scripted/fall_guard_spec_v3.json")))
    spec = json.loads((p if p.is_absolute() else REPO / p).read_text())
    spec["cfg"] = dict(spec.get("cfg") or {}, **(fg.get("cfg") or {}))
    return spec


def preflight(cfg: dict) -> tuple[list[str], dict]:
    """Everything checkable without the robot: (refusals, facts)."""
    from . import plans as P
    from .control import is_loopback_endpoint
    from .sonic_process import SonicProcess
    from .standup_core import SS
    bad, facts = [], {}
    sup = cfg.get("supervisor", {})
    if not cfg.get("iface"):
        bad.append("iface is not set (config or --iface)")
        cfg = dict(cfg, iface="unset")
    try:
        sc = sonic_config(cfg)
        missing = SonicProcess(sc, cfg.get("run_dir", "/tmp")).missing_markers()
        facts["binary"] = str(Path(sc.deploy_dir) / sc.binary)
        facts["missing_markers"] = missing
        why = chain_refusal(missing, sup)
        if why:
            bad.append(why)
        sc.argv()
    except Exception as e:  # noqa: BLE001
        bad.append(f"sonic config: {e}")
    try:
        facts["plans"] = {n: p.sha256[:16] for n, p in P.load_all().items()}
    except Exception as e:  # noqa: BLE001
        bad.append(f"plans: {e}")
    try:
        spec = load_guard_spec(cfg)
        facts["fall_guard_cfg_override"] = (cfg.get("fall_guard") or {}).get("cfg")
        facts["fall_guard_poses"] = len(spec.get("poses") or [])
    except Exception as e:  # noqa: BLE001
        bad.append(f"fall guard spec: {e}")
    why = sim_only_refusal(cfg)
    if why:
        bad.append(why)
    for key in ("control_endpoint", "sonic_input_endpoint"):
        ep = cfg.get(key)
        if ep and not is_loopback_endpoint(str(ep)):
            bad.append(f"{key} {ep} is not loopback")
    rd = os.path.expanduser(str(cfg.get("run_dir", "")))
    fs = SS.path_on_network_fs(rd) if rd else None
    if fs:
        bad.append(f"run_dir {rd} is on a network filesystem ({fs})")
    return bad, facts


def sim_only_refusal(cfg: dict) -> str | None:
    """Knobs for Isaac on a loaded shared PC (getup_layout_overrides, sonic.exclusive_host: false): refused without sim_loopback."""
    if cfg.get("sim_loopback"):
        return None
    on = [k for k, v in (("getup_layout_overrides", bool(cfg.get("getup_layout_overrides"))),
                         ("sonic.exclusive_host: false", (cfg.get("sonic") or {}).get("exclusive_host", True) is False)) if v]
    return f"{', '.join(on)}: honoured only with sim_loopback (Isaac); the robot runs the pinned layouts, one deploy per host" if on else None


def install_signals(counter: dict) -> None:
    """SIGINT / SIGTERM count into counter['n'] (the loop turns each into an operator stop); SIGHUP is ignored (a closed terminal
    or ssh session must not end the motor authority)."""
    def on_signal(_sig, _frm):
        counter["n"] += 1
    for sg in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sg, on_signal)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)


LOCK_DIR = Path("/tmp")          # host-wide, independent of user and environment (root and the operator see the same file)


def lock_path(cfg: dict) -> Path:
    """ONE supervisor per host: /tmp/g1_behaviour.lock, whatever run_dir, ports, user or environment. Isaac (sim_loopback)
    instances on one PC each have their own DDS domain: g1_behaviour_sim<domain>.lock."""
    return LOCK_DIR / (f"g1_behaviour_sim{int(cfg.get('domain', 0))}.lock" if cfg.get("sim_loopback") else "g1_behaviour.lock")


def deploy_pid_path(cfg: dict) -> Path:
    """Where the supervisor records the pid of the deploy it spawned (next to the lock): the only pid `sonic-stop --kill` targets."""
    return lock_path(cfg).with_suffix(".deploy_pid")


def acquire_lock(path):
    """Exclusive flock on `path` (created mode 0666, so root and the operator share one lock), held for the process' life (the
    kernel releases it when the process dies). Returns the open file (keep it) or None when another process holds it."""
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    from .sonic_process import open_shared
    f = os.fdopen(open_shared(path, os.O_RDWR), "r+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    f.seek(0)
    f.truncate()
    f.write(str(os.getpid()))
    f.flush()
    return f


def own_deploy(pid: int, proc="/proc") -> str | None:
    """None when `pid` is a g1_deploy* process of this user, else why not (the --kill target check)."""
    from .standup_core import SS
    try:
        argv = [a for a in open(f"{proc}/{pid}/cmdline", "rb").read().decode(errors="replace").split("\0") if a]
        uid = os.stat(f"{proc}/{pid}").st_uid
    except OSError:
        return f"pid {pid} does not exist"
    if not SS._is_deploy_argv(argv):
        return f"pid {pid} is not a g1_deploy process ({' '.join(argv[:2])[:80]})"
    if uid != os.getuid():
        return f"pid {pid} belongs to uid {uid}, not to this user"
    return None


def ports_taken(cfg: dict) -> list[str]:
    """The TCP ports this supervisor binds (SONIC's input zmq_port, the gateway input, the control socket) that something else
    already listens on (a test bind with SO_REUSEADDR, so a TIME_WAIT leftover does not count)."""
    import socket
    from urllib.parse import urlparse
    from .gateway import DEFAULT_INPUT
    want = [("SONIC input (sonic.zmq_port)", "127.0.0.1", sonic_port(cfg))]
    for name, ep in (("gateway input", cfg.get("sonic_input_endpoint", DEFAULT_INPUT)),
                     ("control socket", cfg.get("control_endpoint") or DEFAULT_ENDPOINT)):
        u = urlparse(str(ep))
        if u.scheme == "tcp" and u.port:
            want.append((name, u.hostname or "127.0.0.1", u.port))
    out = []
    for name, host, port in want:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
            except OSError as e:
                out.append(f"{name} {host}:{port} is taken ({e.strerror})")
    return out


def sonic_stop(cfg: dict, kill: bool = False, pid: int | None = None, connect_s: float = 3.0, transport=None, check_pid=own_deploy,
               signal_fn=os.kill, alive_fn=None, sleep=time.sleep, clock=time.monotonic, out=print) -> int:
    """`python -m humanoid_arc_bme.behaviour sonic-stop [--kill] [--pid N]`: stop a deploy NO supervisor owns (after `release`, or
    after a supervisor died). Refused (exit 2, nothing sent, nothing killed) while a supervisor holds the host lock: use its Damp.
    Holding the lock itself, it binds SONIC's ZMQ input (sonic.zmq_port) and sends the deploy's OWN stop (command stop=1 = its 'O'
    key: damping, a standing robot drops), 20 times over 1 s. --kill, the last resort: SIGTERM, SIGKILL after 2 s, to the pid the
    supervisor recorded at spawn (deploy_pid_path) or an explicit --pid, only if it is a g1_deploy process of this user.
    Exit 0 = a stop was delivered to a connected deploy or the deploy is gone; 1 = neither; 2 = refused."""
    from .standup_core import SS
    lock = acquire_lock(lock_path(cfg))
    if lock is None:
        out(f"REFUSED: a behaviour supervisor runs on this host (it holds {lock_path(cfg)}): use its Damp (or release, then this)")
        return 2
    try:
        port = sonic_port(cfg)
        stopped = gone = False
        try:
            tr = transport if transport is not None else SS.ZmqTransport(port)
        except Exception as e:  # noqa: BLE001 - zmq.ZMQError: address in use by something that is not a supervisor
            out(f"cannot bind SONIC's input port {port} ({e}): no stop sent")
            tr = None
        if tr is not None:
            t_end = clock() + connect_s
            while tr.poll_peers() == 0 and clock() < t_end:
                sleep(0.05)
            if tr.poll_peers() > 0:
                sleep(0.2)                                 # the deploy's subscription settles after the connect
                for _ in range(20):
                    tr.send(SS.command_message(False, True, False))
                    sleep(0.05)
                stopped = True
                out(f"stop (damping, its 'O') sent to the deploy on port {port}")
            else:
                out(f"no deploy connected to port {port} within {connect_s} s: no stop sent")
            tr.close()
        if kill:
            if pid is None:
                try:
                    pid = int(deploy_pid_path(cfg).read_text().strip())
                except (OSError, ValueError):
                    out(f"--kill: no deploy pid recorded in {deploy_pid_path(cfg)}: give --pid")
                    return 0 if stopped else 1
            why = check_pid(pid)
            if why:
                out(f"--kill REFUSED: {why}")
                return 0 if stopped else 1
            alive = alive_fn or (lambda q: os.path.exists(f"/proc/{q}"))
            signal_fn(pid, signal.SIGTERM)
            t_end = clock() + 2.0
            while alive(pid) and clock() < t_end:
                sleep(0.05)
            if alive(pid):
                signal_fn(pid, signal.SIGKILL)
                out(f"deploy {pid} SIGKILLed")
            gone = True
            out(f"deploy {pid} terminated")
        return 0 if (stopped or gone) else 1
    finally:
        lock.close()


def last_words(sup, link, dt: float, sleep=time.sleep) -> str:
    """The loop ends while the supervisor is still the writer (fatal fault, crash): getup_runner's rules, as its own give-up. Lying
    (decide_estop 'damp'): QUIT_DAMP_S of damping. Upright ('hold'): the last command stays frozen until the runner's frozen give-up
    time is spent (GIVE_UP_TICKS_FROZEN ticks counting the failing ticks already behind us, 2 s), then QUIT_DAMP_S of damping, as
    getup_runner.run() gives up in ESTOP_HOLD. Nothing while SONIC writes."""
    from .standup_core import G
    if sup.writer not in ("runner", "guard", "damp") or sup.sonic_may_write():
        return "not the writer"
    act = G.decide_estop("exception", sup.posture())
    r = sup.runner
    frozen = r.last_cmd if (sup.writer == "runner" and r is not None and r.last_cmd is not None) else sup.last_cmd
    if act != "damp" and frozen is not None:
        for _ in range(max(0, G.GIVE_UP_TICKS_FROZEN - sup.exc_streak)):
            try:
                link.publish(frozen)
            except Exception:  # noqa: BLE001
                pass
            sleep(dt)
    for _ in range(int(round(G.QUIT_DAMP_S / dt))):
        try:
            s = link.latest()
            link.publish(G.Cmd.damping(s.q if s is not None else None))
        except Exception:  # noqa: BLE001
            pass
        sleep(dt)
    return act


def run(cfg: dict) -> int:
    from . import plans as P
    from .control import ControlServer
    from .dds_io import SupervisorLink
    from .gateway import DEFAULT_INPUT, SonicGateway
    from .sonic_process import SonicProcess
    from .standup_core import G
    from .supervisor import Supervisor, SupervisorConfig, guard_factory, runner_factory, starter_factory

    bad, facts = preflight(cfg)
    if bad:
        print("REFUSED (nothing sent):\n  " + "\n  ".join(bad), flush=True)
        return 2
    base_dir = Path(os.path.expanduser(str(cfg.get("run_dir", "~/g1_runs/behaviour"))))
    lock = acquire_lock(lock_path(cfg))
    if lock is None:
        print(f"REFUSED: another behaviour supervisor runs on this host (it holds {lock_path(cfg)})", flush=True)
        return 2
    taken = ports_taken(cfg)
    if taken:
        print("REFUSED (nothing sent):\n  " + "\n  ".join(taken), flush=True)
        return 2
    if sonic_config(cfg).exclusive_host and G.sonic_running() is not False:
        print("REFUSED: a SONIC deploy already runs on this host (or pgrep failed): the supervisor starts its own; stop it first", flush=True)
        return 2
    run_dir = base_dir / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    sup_cfg = SupervisorConfig(**(cfg.get("supervisor") or {}))
    plans = P.load_all()
    spec = load_guard_spec(cfg)
    link = SupervisorLink(str(cfg["iface"]), int(cfg.get("domain", 0)), sim_loopback=bool(cfg.get("sim_loopback", False)))
    sc = sonic_config(cfg)
    gateway = SonicGateway(sc.zmq_port, str(cfg.get("sonic_input_endpoint", DEFAULT_INPUT)))
    server = ControlServer(str(cfg.get("control_endpoint") or DEFAULT_ENDPOINT))
    sonic = SonicProcess(sc, run_dir, pid_file=deploy_pid_path(cfg))
    logf = open(run_dir / "events.log", "a")
    stall = StallWatchdog(run_dir / "stall.log")       # all-thread stacks when a tick stalls > 0.5 s, and on `kill -USR1 <pid>`
    stall.start()

    def log(line):
        print(line, flush=True)
        logf.write(f"{time.time():.3f} {line}\n")
        logf.flush()

    sup = Supervisor(sup_cfg, link, sonic, gateway, plans, guard_factory(spec, plans[P.BACK_PLAN].traj),
                     runner_factory(run_dir, layout_overrides=cfg.get("getup_layout_overrides")), starter_factory(), log=log,
                     recorder=FireRecorder(run_dir))
    stop_req = {"n": 0}
    install_signals(stop_req)
    (run_dir / "pid").write_text(str(os.getpid()))
    if cfg.get("getup_layout_overrides"):
        log(f"WARNING: get-up layout overrides {cfg['getup_layout_overrides']} (Isaac on a loaded PC only; never on the robot)")
    log(f"supervisor up: run dir {run_dir}, control {server.endpoint}, SONIC port {sc.zmq_port}, gateway input "
        f"{cfg.get('sonic_input_endpoint', DEFAULT_INPUT)}, facts {json.dumps(facts)}")
    dt, handled = sup.dt, 0
    next_t = time.monotonic()
    loop = {"max_period_s": 0.0, "n_over_2dt": 0, "max_tick_s": 0.0, "prev": None}
    code = 0
    try:
        while True:
            t0 = time.monotonic()
            if loop["prev"] is not None:
                per = t0 - loop["prev"]
                loop["max_period_s"] = max(loop["max_period_s"], per)
                loop["n_over_2dt"] += per > 2 * dt
            loop["prev"] = t0
            stall.tick()
            server.poll(sup.handle)
            sup.tick()
            loop["max_tick_s"] = max(loop["max_tick_s"], time.monotonic() - t0)
            if stop_req["n"] > handled:
                handled = stop_req["n"]
                sup.request_exit()
            if sup.released:
                break
            if sup.fatal and not sup.sonic_may_write():
                break
            if sup.exit_requested and sup.safe_to_exit():
                break
            next_t += dt
            now = time.monotonic()
            if now - next_t > dt:
                next_t = now
            time.sleep(max(0.0, next_t - time.monotonic()))
    finally:
        code = 3 if (sup.fatal or sup.degraded) else 0
        log(f"loop ended: state {sup.state}, writer {sup.writer}; last words: {last_words(sup, link, dt)}")
        if sup.runner is not None:
            sup.runner.save_log()
        sup.recorder.flush()                                       # a fire in the last post_s seconds is written as far as it got
        if sonic.alive() and not sup.sonic_may_write():
            sonic.terminate()
            t_end = time.monotonic() + 4.0
            while sonic.alive() and time.monotonic() < t_end:
                sonic.poll()
                time.sleep(0.05)
        elif sonic.alive():
            log(f"EXIT with SONIC writing (released by the operator): deploy pid {sonic.pid} LEFT RUNNING UNSUPERVISED")
        (run_dir / "summary.json").write_text(json.dumps({"counters": sup.counters, "unsafe_writes": sup.unsafe_writes,
                                                          "loop": {k: v for k, v in loop.items() if k != "prev"}, "state": sup.state,
                                                          "publish": {"max_s": getattr(link, "pub_max_s", None), "slow": getattr(link, "pub_slow", None)},
                                                          "released": sup.released, "events": list(sup.events), "faults": list(sup.faults)},
                                                         default=str))
        for c in (server, gateway):
            c.close()
        link.close()
        stall.stop()
        logf.close()
        lock.close()
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m humanoid_arc_bme.behaviour", description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["check", "run", "sonic-stop"])
    ap.add_argument("--kill", action="store_true", help="sonic-stop: also terminate the deploy (SIGTERM, SIGKILL after 2 s)")
    ap.add_argument("--pid", type=int, help="sonic-stop --kill: the deploy's pid (default: the one our supervisor recorded)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--iface")
    ap.add_argument("--domain", type=int)
    ap.add_argument("--run-dir")
    ap.add_argument("--deploy-dir")
    ap.add_argument("--deploy-ld", help="LD_LIBRARY_PATH of the deploy")
    ap.add_argument("--deploy-extra", default="", help="extra deploy arguments (one string), e.g. '--zmq-out-port 5590 --disable-crc-check'")
    ap.add_argument("--sonic-port", type=int)
    ap.add_argument("--control")
    ap.add_argument("--sonic-input")
    ap.add_argument("--sim-loopback", action="store_true", help="Isaac only: the simulator's tagged loopback DDS on $HUMANOID_ARC_DDS_DOMAIN")
    ap.add_argument("--no-fall-guard", action="store_true", help="EXPLICIT OVERRIDE: a deploy without the stop-gate patch; NO fall reflex")
    ap.add_argument("--no-handover-hold", action="store_true", help="EXPLICIT OVERRIDE: a deploy without the v4 hand-over patch")
    ap.add_argument("--auto-getup", action="store_true", help="get up without the operator's confirmation (default off)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a)
    if a.mode == "check":
        bad, facts = preflight(cfg)
        print(json.dumps(facts, indent=1, default=str))
        print("OK: the chain may run" if not bad else "REFUSED:\n  " + "\n  ".join(bad))
        return 0 if not bad else 2
    if a.mode == "sonic-stop":
        return sonic_stop(cfg, kill=a.kill, pid=a.pid)
    return run(cfg)


if __name__ == "__main__":
    sys.exit(main())
