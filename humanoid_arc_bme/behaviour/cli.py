"""python -m humanoid_arc_bme.behaviour {check,run} --config config/behaviour.yaml [overrides]

  check  no robot, no DDS: the deploy binary's patch markers, the plans (sha pins), the fall-guard spec. Exit 0 = the chain may run.
  run    the supervisor: DDS link (rt/lowstate, rt/lowcmd), SONIC gateway, control socket, 50 Hz loop. COMMANDS THE MOTORS after an
         operator `getup` (confirm_clear) on the control socket. Never started by anything else.

Refusals at start (exit 2, nothing sent): a patch marker missing ([start-gate] always; [handover] unless handover_hold is false;
[stop-gate] unless fall_guard is false: the explicit overrides, --no-handover-hold / --no-fall-guard), a plan failing its pin, a SONIC
deploy already running on this host, a run folder on a network filesystem, a non-loopback control / gateway endpoint.
Signals: SIGINT / SIGTERM = operator stop (SIGHUP ignored); the process exits only once nothing of ours writes and SONIC does not
write (idle, or after a damp of a lying robot), or after the operator's explicit `release` op (SONIC left running UNSUPERVISED, logged
as a fault). With SONIC balancing a standing robot a signal is POLICY_HOLD, never an exit. A fatal supervisor fault (the runner's
give-up tick counts) ends the loop with getup_runner's last words (lying: damping QUIT_DAMP_S; upright: frozen, then damping) and exit 3.
One supervisor per run folder: flock on <run_dir>/behaviour.lock. getup_layout_overrides and sonic.exclusive_host: false need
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

from .standup_core import REPO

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


def acquire_lock(base_dir):
    """One supervisor per run folder (= per robot): an exclusive flock on <run_dir>/behaviour.lock, held for the process' life.
    Returns the open file (keep it) or None when another supervisor holds it."""
    import fcntl
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    f = open(base / "behaviour.lock", "a+")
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


def last_words(sup, link, dt: float, sleep=time.sleep) -> str:
    """The loop ends while the supervisor is still the writer (fatal fault, crash): getup_runner's rules, as its own give-up. Lying
    (decide_estop 'damp'): QUIT_DAMP_S of damping. Upright ('hold'): the last command stays frozen until the runner's frozen give-up
    time is spent (GIVE_UP_TICKS_FROZEN ticks counting the failing ticks already behind us, 2 s), then QUIT_DAMP_S of damping, as
    getup_runner.run() gives up in ESTOP_HOLD. Nothing while SONIC writes."""
    from .standup_core import G
    if sup.writer not in ("runner", "guard", "damp") or sup.sonic_may_write():
        return "not the writer"
    act = G.decide_estop("exception", sup.posture())
    if act != "damp" and sup.last_cmd is not None:
        for _ in range(max(0, G.GIVE_UP_TICKS_FROZEN - sup.exc_streak)):
            try:
                link.publish(sup.last_cmd)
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
    lock = acquire_lock(base_dir)
    if lock is None:
        print(f"REFUSED: another behaviour supervisor holds {base_dir / 'behaviour.lock'}", flush=True)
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
    server = ControlServer(str(cfg.get("control_endpoint", "tcp://127.0.0.1:5571")))
    sonic = SonicProcess(sc, run_dir)
    logf = open(run_dir / "events.log", "a")

    def log(line):
        print(line, flush=True)
        logf.write(f"{time.time():.3f} {line}\n")
        logf.flush()

    sup = Supervisor(sup_cfg, link, sonic, gateway, plans, guard_factory(spec, plans[P.BACK_PLAN].traj),
                     runner_factory(run_dir, layout_overrides=cfg.get("getup_layout_overrides")), starter_factory(), log=log)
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
            server.poll(sup.handle)
            sup.tick()
            loop["max_tick_s"] = max(loop["max_tick_s"], time.monotonic() - t0)
            if stop_req["n"] > handled:
                handled = stop_req["n"]
                sup.request_exit()
            if sup.released:
                break
            if sup.fatal and not sup.sonic_may_write():
                code = 3
                break
            if sup.exit_requested and sup.safe_to_exit():
                break
            next_t += dt
            now = time.monotonic()
            if now - next_t > dt:
                next_t = now
            time.sleep(max(0.0, next_t - time.monotonic()))
    finally:
        log(f"loop ended: state {sup.state}, writer {sup.writer}; last words: {last_words(sup, link, dt)}")
        if sup.runner is not None:
            sup.runner.save_log()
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
                                                          "released": sup.released, "events": list(sup.events), "faults": list(sup.faults)},
                                                         default=str))
        for c in (server, gateway):
            c.close()
        link.close()
        logf.close()
        lock.close()
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m humanoid_arc_bme.behaviour", description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["check", "run"])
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
    return run(cfg)


if __name__ == "__main__":
    sys.exit(main())
