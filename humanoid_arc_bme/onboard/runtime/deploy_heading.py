"""The SONIC deploy's own heading reference, read from its console log (~/g1_runs/sonic_console_*.txt, written by `sonic --deploy`).

The runtime used to assume the deploy took the heading the robot had at the first ARM. 2026-12-16 it had taken one 31 deg away: the
robot could not turn right and the facing fault disarmed it, with nothing in the logs to say why. The deploy prints the reference it
uses ("Reset heading state to w, x, y, z", "Delta heading left: r rad"); in the sessions that worked it equals the runtime's to 0.1 deg.
"""
from __future__ import annotations

import math
import os
import re
import threading
from pathlib import Path

_RESET = re.compile(rb"Reset heading state to ([-+\d.eE]+), ([-+\d.eE]+), ([-+\d.eE]+), ([-+\d.eE]+)")
_DELTA = re.compile(rb"Delta heading (?:left|right): ([-+\d.eE]+) rad")
_ZERO = re.compile(rb"Reinitialized base quaternion|Reset delta heading to 0")


def process_start_wall(starttime_ticks: int, proc: str = "/proc") -> float | None:
    """Wall time a process started, from /proc/<pid>/stat field 22."""
    try:
        with open(f"{proc}/stat") as fh:
            btime = next(int(ln.split()[1]) for ln in fh if ln.startswith("btime "))
        return btime + starttime_ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, StopIteration, ValueError, IndexError):
        return None


class ConsoleHeading:
    """Follows the newest console log of the RUNNING deploy, reading only what was added since the last poll."""

    def __init__(self, log_dir):
        self.dir = Path(log_dir)
        self.path, self._pos, self._tail = None, 0, b""
        self._base, self._delta = None, 0.0

    def poll(self, deploy_started: float | None) -> float | None:
        """The deploy's reference heading (rad, IMU yaw frame), or None. A log last written before this deploy started is another
        deploy's: never used."""
        if deploy_started is None:
            return None
        logs = sorted(self.dir.glob("sonic_console_*.txt"))
        if not logs or logs[-1].stat().st_mtime < deploy_started:
            return None
        path = logs[-1]
        if path != self.path or path.stat().st_size < self._pos:
            self.path, self._pos, self._tail, self._base, self._delta = path, 0, b"", None, 0.0
        with open(path, "rb") as fh:
            fh.seek(self._pos)
            data = self._tail + fh.read()
            self._pos = fh.tell()
        cut = data.rfind(b"\n") + 1                 # a half-written line waits for the next poll
        lines, self._tail = data[:cut], data[cut:]
        for line in lines.split(b"\n"):
            if m := _RESET.search(line):
                w, x, y, z = (float(v) for v in m.groups())
                self._base, self._delta = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), 0.0
            elif m := _DELTA.search(line):
                self._delta = float(m.group(1))
            elif _ZERO.search(line):
                self._delta = 0.0
        return None if self._base is None else math.remainder(self._base + self._delta, 2 * math.pi)


def watch(controller, log_dir, log, period_s: float = 0.5) -> threading.Thread:
    """Keep the controller's heading reference equal to the deploy's. `log(kind, dict)` records what was found, once per change."""
    reader = ConsoleHeading(log_dir)

    def run():
        said, dep, n = None, None, 0
        while True:
            try:
                if n % 10 == 0:                           # the /proc scan: every 5 s is enough
                    dep = controller.deploy_identity() if controller.deploy_identity is not None else None
                n += 1
                yaw = None if dep is None else reader.poll(process_start_wall(dep[1]))
                if dep is not None:
                    got = controller.set_deploy_heading(yaw, dep)
                    if got is not None and (got["state"], got.get("deploy_deg")) != said:
                        said = (got["state"], got.get("deploy_deg"))
                        log("heading_ref", got)
                        print(f"heading reference: {got}", flush=True)
            except Exception as e:  # noqa: BLE001 - a broken reader must not stop the runtime; it says so once
                if said != ("error",):
                    said = ("error",)
                    log("heading_ref", {"state": "error", "error": f"{type(e).__name__}: {e}"})
            threading.Event().wait(period_s)

    t = threading.Thread(target=run, name="deploy-heading", daemon=True)
    t.start()
    return t
