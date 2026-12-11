"""Names what the process was doing when the control loop stalled. Read-only: it samples the tick counter, the interpreter's thread stacks and the
garbage collector, and writes `loop_stall` events to the run log. It never touches the control path or the command."""

from __future__ import annotations

import gc
import sys
import threading
import time
import traceback

STALL_S = 0.08          # normal tick period is 0.02 s; the planner stream trips at 0.15 s
MAX_EVENTS = 200


def snapshot_stacks(skip: int, depth: int = 4) -> dict:
    names = {t.ident: t.name for t in threading.enumerate()}
    out = {}
    for ident, frame in sys._current_frames().items():
        if ident == skip:
            continue
        st = traceback.extract_stack(frame, limit=depth)
        out[str(names.get(ident, ident))] = [f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno} {f.name}" for f in st]
    return out


class StallTracer:
    def __init__(self, ticks, log, clock=time.monotonic):
        """`ticks()` -> the control loop's tick counter; `log(name, payload)` writes one run-log event."""
        self.ticks, self.log, self.clock = ticks, log, clock
        self.events = 0
        self._last = (None, clock())
        self._reported = False
        self._gc_t0 = 0.0
        self._gc_ms = 0.0
        self._stop = threading.Event()

    def _gc(self, phase, info):
        if phase == "start":
            self._gc_t0 = time.perf_counter()
        else:
            ms = 1000.0 * (time.perf_counter() - self._gc_t0)
            if ms > self._gc_ms:
                self._gc_ms = ms

    def sample(self) -> bool:
        """One check; True when a stall was logged."""
        now, n = self.clock(), self.ticks()
        if n != self._last[0]:
            self._last, self._reported, self._gc_ms = (n, now), False, 0.0
            return False
        if self._reported or now - self._last[1] < STALL_S or self.events >= MAX_EVENTS:
            return False
        self._reported = True
        self.events += 1
        self.log("loop_stall", {"stalled_ms": round(1000 * (now - self._last[1]), 1), "longest_gc_ms": round(self._gc_ms, 1),
                                "threads": snapshot_stacks(threading.get_ident())})
        return True

    def start(self) -> "StallTracer":
        gc.callbacks.append(self._gc)

        def run():
            while not self._stop.wait(0.02):
                try:
                    self.sample()
                except Exception:  # noqa: BLE001 - diagnostics must never disturb the runtime
                    pass
        threading.Thread(target=run, daemon=True, name="stall-trace").start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._gc in gc.callbacks:
            gc.callbacks.remove(self._gc)
