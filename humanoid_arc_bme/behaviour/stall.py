"""Stall evidence for the 50 Hz loop (docs/behaviour_runbook.md, "A stalled supervisor").

A blocked C call that holds the GIL (the 2026-12-15 DDS write deadlock, see getup_runner.make_foreign_reader) stops every Python
thread: no log line, no signal handler, no answer on the control socket. Only a C-level watchdog still runs, so the loop is armed
with faulthandler:

  * dump_traceback_later(stall_s, repeat=True): re-armed by tick() every ~stall_s / 5. A tick that does not return within stall_s
    makes faulthandler's own thread write the stacks of ALL threads to <run dir>/stall.log, again every stall_s while it lasts.
  * register(SIGUSR1): `kill -USR1 <pid>` writes the same dump on demand (the pid is in <run dir>/pid), also on a process that is
    deadlocked. Nothing else about the process changes.
"""
from __future__ import annotations

import faulthandler
import signal
import time

STALL_S = 0.5


class StallWatchdog:
    """`fh` is the faulthandler module (a fake in the tests); `clock` is monotonic seconds. tick() is cheap on most calls:
    dump_traceback_later starts a thread, so it is re-armed only every stall_s / REARM_DIV."""
    REARM_DIV = 5

    def __init__(self, path, stall_s: float = STALL_S, fh=faulthandler, clock=time.monotonic, sig: int = signal.SIGUSR1):
        self.path, self.stall_s, self.fh, self.clock, self.sig = path, float(stall_s), fh, clock, sig
        self.file = None
        self.rearmed_t: float | None = None
        self.arms = 0

    def start(self) -> None:
        self.file = open(self.path, "a", buffering=1)
        self.fh.register(self.sig, file=self.file, all_threads=True, chain=False)
        self.tick()

    def tick(self) -> bool:
        """Call once per loop iteration; True when the timer was re-armed this time."""
        if self.file is None:
            return False
        now = self.clock()
        if self.rearmed_t is not None and now - self.rearmed_t < self.stall_s / self.REARM_DIV:
            return False
        self.fh.dump_traceback_later(self.stall_s, repeat=True, file=self.file)
        self.rearmed_t = now
        self.arms += 1
        return True

    def stop(self) -> None:
        if self.file is None:
            return
        self.fh.cancel_dump_traceback_later()
        self.fh.unregister(self.sig)
        self.file.close()
        self.file = None
