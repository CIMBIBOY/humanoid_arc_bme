"""The SONIC deploy as a child process of the supervisor (docs/behaviour_chain.md section 2).

Started as the deploy BINARY itself (never deploy.sh: that runs `just build` and a sudo max-performance step every time), from the
deploy folder, with the patch series' environment:
  SONIC_START_GATE_FILE   fresh per spawn; the get-up runner touches it (patch v3: nothing is written before the touch)
  SONIC_STANDING_START_RAMP_S  (0.5 s, required by v3 with a gate)
  SONIC_HANDOVER_HOLD=1   (patch v4: hold the runner's last rt/lowcmd, shadow 0.3 s, torque fade 1 s)
  SONIC_STOP_GATE_FILE    fresh per spawn; the supervisor touches it when the fall guard fires (stop-gate patch: no rt/lowcmd and no
                          Dex3 command from this process any more, latched, within one 2 ms writer tick)
Fail closed: `missing_markers()` reads the binary for the log markers the three patches print ([start-gate], [handover], [stop-gate]);
the supervisor refuses the chain when one is missing (handover / stop-gate only with an explicit override in the config).

One deploy at a time: spawn() refuses while any g1_deploy* process runs on this host (sonic_start.deploy_pids), ours included
(exclusive_host; off only for Isaac on a shared PC). The
child gets its own session (a Ctrl-C in the supervisor's terminal does not reach it) and is NOT killed with the supervisor: a running
SONIC that writes rt/lowcmd is the only thing balancing a standing robot. terminate() is called only for a deploy that never wrote
(gate not touched) or one whose stop gate was touched; it is non-blocking (SIGTERM, SIGKILL after kill_after_s, reaped by poll()).
"""
from __future__ import annotations

import dataclasses
import os
import signal
import subprocess
import time
from pathlib import Path

from .standup_core import SS

MARKERS = {"start_gate": b"[start-gate]", "handover": b"[handover]", "stop_gate": b"[stop-gate]"}
# deploy.sh's defaults for the release policy (gear_sonic_deploy/deploy.sh: CHECKPOINT, MOTION_DATA, OBS_CONFIG, PLANNER, OUTPUT_TYPE)
RELEASE_ARGS = ["policy/release/model_decoder.onnx", "reference/example/", "--obs-config", "policy/release/observation_config.yaml",
                "--encoder-file", "policy/release/model_encoder.onnx", "--planner-file", "planner/target_vel/V2/planner_sonic.onnx",
                "--output-type", "all"]
_OWNED_ARGS = ("--input-type", "--zmq-host", "--zmq-port")          # set by this module only (the gateway owns the port)
_DROP_ENV = ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD", "HUMANOID_ARC_DDS_PATHS", "HUMANOID_ARC_DDS_LIB")


class SonicError(RuntimeError):
    pass


@dataclasses.dataclass
class SonicConfig:
    deploy_dir: str
    iface: str                                   # robot: the DDS interface (e.g. eth0 / enP8p1s0); Isaac: lo (domain from the environment)
    zmq_port: int = 5556                         # the gateway's PUB port (loopback); the deploy connects to it
    binary: str = "target/release/g1_deploy_onnx_ref"
    model_args: list = dataclasses.field(default_factory=lambda: list(RELEASE_ARGS))
    extra_args: list = dataclasses.field(default_factory=list)   # e.g. ["--zmq-out-port", "5590"], ["--disable-crc-check"] (sim only)
    ld_library_path: str | None = None           # None = inherit
    ramp_s: float = 0.5
    handover_hold: bool = True
    stop_gate: bool = True
    env: dict = dataclasses.field(default_factory=dict)          # further SONIC_* knobs (SONIC_HANDOVER_SHADOW_S, ...)
    kill_after_s: float = 3.0
    exclusive_host: bool = True                  # robot: refuse while ANY deploy runs on the host. Isaac on a shared PC: False (other
                                                 # simulations run their own deploys on their own private DDS domains)

    def argv(self) -> list[str]:
        bad = [a for a in list(self.model_args) + list(self.extra_args) if a in _OWNED_ARGS]
        if bad:
            raise SonicError(f"deploy arguments {bad} are set by the supervisor (gateway port, zmq_manager input), remove them")
        return [str(Path(self.deploy_dir) / self.binary), self.iface, *map(str, self.model_args), "--input-type", "zmq_manager",
                "--zmq-host", "127.0.0.1", "--zmq-port", str(int(self.zmq_port)), *map(str, self.extra_args)]


def binary_markers(path, chunk: int = 1 << 22) -> set[str]:
    """Names of MARKERS whose bytes occur in the file (streamed; a marker split across two chunks is still found)."""
    found, keep = set(), max(len(m) for m in MARKERS.values())
    tail = b""
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return found
            buf = tail + b
            found |= {k for k, m in MARKERS.items() if m in buf}
            tail = buf[-keep:]


def open_shared(path, flags: int) -> int:
    """Open a host-wide file in /tmp that root and the operator share (mode 0666). An EXISTING file is opened WITHOUT O_CREAT: with
    fs.protected_regular (Ubuntu default 2) the kernel refuses an O_CREAT open of another user's file in a sticky directory, even for
    root. A missing file is created with O_EXCL (a creation race falls back to the plain open). Returns the fd."""
    path = str(path)
    for _ in range(2):
        try:
            return os.open(path, flags)
        except FileNotFoundError:
            pass
        try:
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            continue
        os.fchmod(fd, 0o666)                              # our new file: 0666 despite the umask
        return fd
    return os.open(path, flags)


def write_shared(path, text: str) -> None:
    """Write a small host-wide file readable and writable by every user (see open_shared)."""
    fd = open_shared(path, os.O_WRONLY | os.O_TRUNC)
    try:
        os.write(fd, text.encode())
    finally:
        os.close(fd)


class SonicProcess:
    def __init__(self, cfg: SonicConfig, run_dir, clock=time.monotonic, deploy_pids=SS.deploy_pids, pid_file=None):
        """pid_file: where the running deploy's pid is recorded (host-wide, next to the supervisor lock): the one pid
        `sonic-stop --kill` may target."""
        self.cfg, self.run_dir, self.clock, self._deploy_pids = cfg, Path(run_dir), clock, deploy_pids
        self.pid_file = Path(pid_file) if pid_file else None
        self.proc: subprocess.Popen | None = None
        self.k = 0
        self.gate = self.stop_file = self.log = None
        self._logf = None
        self._kill_t: float | None = None
        self.stop_touched_t: float | None = None

    # ------------------------------------------------------------------ checks
    def missing_markers(self) -> list[str]:
        """Patch markers the binary lacks (all three expected); unreadable binary = all missing."""
        try:
            have = binary_markers(Path(self.cfg.deploy_dir) / self.cfg.binary)
        except OSError:
            return sorted(MARKERS)
        return sorted(set(MARKERS) - have)

    # ------------------------------------------------------------------ process
    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.alive() else None

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def prepare(self) -> tuple[str, str]:
        """Paths of the NEXT deploy (gate file, log), stale copies removed; the get-up runner is built with them before spawn()."""
        if self.alive():
            raise SonicError(f"a deploy of this supervisor still runs (pid {self.proc.pid})")
        fs = SS.path_on_network_fs(str(self.run_dir))
        if fs:
            raise SonicError(f"run folder {self.run_dir} is on a network filesystem ({fs}): the gate files must be local")
        self.k += 1
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.gate, self.stop_file = str(self.run_dir / f"sonic_gate_{self.k}"), str(self.run_dir / f"sonic_stop_{self.k}")
        self.log = str(self.run_dir / f"sonic_{self.k}.log")
        for p in (self.gate, self.gate + ".status", self.stop_file, self.log):
            Path(p).unlink(missing_ok=True)
        self.proc = None
        return self.gate, self.log

    def spawn(self) -> None:
        """Start the prepared deploy behind its start gate. Refuses while any deploy process runs on this host."""
        if self.gate is None or self.alive():
            raise SonicError("spawn() needs prepare() first and no running deploy of this supervisor")
        others = self._deploy_pids() if self.cfg.exclusive_host else []
        if others:
            raise SonicError(f"a SONIC deploy already runs on this host (pid {others}): one writer on rt/lowcmd; stop it first")
        env = {k: v for k, v in os.environ.items() if k not in _DROP_ENV and not k.startswith("SONIC_")}
        env.update({str(k): str(v) for k, v in self.cfg.env.items()})
        env["SONIC_START_GATE_FILE"] = self.gate
        env["SONIC_STANDING_START_RAMP_S"] = f"{float(self.cfg.ramp_s):g}"
        if self.cfg.handover_hold:
            env["SONIC_HANDOVER_HOLD"] = "1"
        if self.cfg.stop_gate:
            env["SONIC_STOP_GATE_FILE"] = self.stop_file
        if self.cfg.ld_library_path is not None:
            env["LD_LIBRARY_PATH"] = self.cfg.ld_library_path
        self._logf = open(self.log, "w")
        self.proc = subprocess.Popen(self.cfg.argv(), cwd=self.cfg.deploy_dir, env=env, stdin=subprocess.DEVNULL, stdout=self._logf,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        self._kill_t, self.stop_touched_t = None, None
        if self.pid_file is not None:
            write_shared(self.pid_file, str(self.proc.pid))

    def env_check(self) -> tuple[bool, str]:
        """/proc/<pid>/environ has our gate and a valid ramp (sonic_start.deploy_env_check)."""
        return SS.deploy_env_check(self.gate, pids=[self.proc.pid]) if self.alive() else (False, "deploy not running")

    def touch_stop_gate(self) -> bool:
        if not (self.cfg.stop_gate and self.stop_file):
            return False
        Path(self.stop_file).touch()
        self.stop_touched_t = self.clock()
        return True

    def gate_state(self) -> str | None:
        if not self.alive():
            return None
        if self.stop_touched_t is not None:
            return "stopped"
        return "open" if self.gate and os.path.exists(self.gate) else "waiting"

    def gate_touched(self) -> bool:
        return bool(self.gate and os.path.exists(self.gate))

    def terminate(self) -> None:
        """Non-blocking SIGTERM; poll() escalates to SIGKILL after kill_after_s."""
        if self.alive() and self._kill_t is None:
            try:
                self.proc.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass
            self._kill_t = self.clock() + self.cfg.kill_after_s

    def kill(self) -> None:
        """Immediate SIGKILL (a deploy that ignores its stop gate: no grace)."""
        if self.alive():
            try:
                self.proc.kill()
            except ProcessLookupError:
                pass

    def poll(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is not None:
            if self._logf is not None:
                self._logf.close()
                self._logf = None
                if self.pid_file is not None:              # the recorded deploy has exited: no --kill target any more
                    try:
                        if self.pid_file.read_text().strip() == str(self.proc.pid):
                            self.pid_file.unlink()
                    except OSError:
                        pass
            return
        if self._kill_t is not None and self.clock() >= self._kill_t:
            try:
                self.proc.kill()
            except ProcessLookupError:
                pass
            self._kill_t = None
