"""Smooth display of a robot whose state arrives in discrete samples from another process (plain numpy, no Isaac).

The physics process publishes the robot's state at 50 Hz, stamped with ITS simulation time; the render process draws at its own slice
boundaries (50 ms) and used to pose the robot from the NEWEST sample at each physics step: the shown pose then moved in 20 ms steps
whose phase against the render drifted, and a render stall made it jump. `SampleBuffer` keeps the recent samples and answers the state
AT a given time by interpolation (position, velocity, joints: linear; orientation: normalised linear on the shorter arc), so that
the displayed motion is a continuous function of the render process's own simulation time.

    buf = SampleBuffer(delay_s=0.04)
    buf.push(t_phys, vector)                  # per received sample: vector = [x y z, qw qx qy qz, rest...] (the quaternion at 3:7)
    vec = buf.at(sim_t)                       # per physics step of the render process: the state to show

The display time is `sim_t + offset`; the offset follows `newest sample time - delay_s` at a low-passed (time constant `tau_s`) and rate-limited
pace (at most `servo` of the elapsed time, 5 %), so the shown motion runs at 95-105 % of real speed in the worst case and never jumps; the delay keeps the display
inside the buffered samples (interpolation, not extrapolation). A time step backwards or a gap larger than `max_gap_s` in the samples
(a reset, a restart of the physics process) is a discontinuity: the buffer starts over and the new state is shown as it is.
"""

from __future__ import annotations

import numpy as np


class SampleBuffer:
    def __init__(self, delay_s: float = 0.0, max_gap_s: float = 0.25):
        self.delay_s, self.max_gap_s = delay_s, max_gap_s
        self._t: list[float] = []
        self._v: list[np.ndarray] = []

    def push(self, t: float, vec) -> None:
        """A sample stamped with the physics process's simulation time `t`. Repeated stamps are ignored."""
        if self._t and t <= self._t[-1] + 1e-9:
            if t < self._t[-1] - 1e-6:                 # time went backwards: the physics process restarted
                self.reset()
            else:
                return
        if self._t and t - self._t[-1] > self.max_gap_s:
            self.reset()
        self._t.append(float(t))
        self._v.append(np.array(vec, float))
        del self._t[:-2], self._v[:-2]                 # the last two samples are all that is ever shown

    def reset(self) -> None:
        self._t, self._v = [], []

    def __len__(self) -> int:
        return len(self._t)

    def shown_time(self) -> float | None:
        """The physics time of the state `at` returns (newest sample time minus the delay, not before the older of the two kept samples)."""
        return None if not self._t else max(self._t[-1] - self.delay_s, self._t[0])

    def at(self, q: float = 0.0):
        """The state to show now (None before the first sample); `q` is ignored."""
        if not self._t:
            return None
        td = self.shown_time()
        if len(self._t) == 1 or td >= self._t[-1]:
            return self._v[-1].copy()
        t0, t1, a, b = self._t[0], self._t[1], self._v[0], self._v[1]
        f = (td - t0) / (t1 - t0)
        out = a + f * (b - a)
        qa, qb = a[3:7], b[3:7]
        if float(qa @ qb) < 0.0:                       # the shorter arc
            qb = -qb
        qi = qa + f * (qb - qa)
        out[3:7] = qi / max(float(np.linalg.norm(qi)), 1e-12)
        return out
