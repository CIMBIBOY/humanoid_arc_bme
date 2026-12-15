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

import math

import numpy as np


class SampleBuffer:
    def __init__(self, delay_s: float = 0.04, servo: float = 0.05, max_gap_s: float = 0.25, keep_s: float = 4.0, tau_s: float = 1.0):
        self.tau_s = tau_s
        self.delay_s, self.servo, self.max_gap_s, self.keep_s = delay_s, servo, max_gap_s, keep_s
        self._t: list[float] = []
        self._v: list[np.ndarray] = []
        self._off: float | None = None                 # display time = query time + offset
        self._last_q: float | None = None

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
        while len(self._t) > 2 and self._t[-1] - self._t[0] > self.keep_s:
            del self._t[0], self._v[0]

    def reset(self) -> None:
        self._t, self._v, self._off, self._last_q = [], [], None, None

    def __len__(self) -> int:
        return len(self._t)

    def at(self, q: float):
        """The state to show at the caller's simulation time `q` (call with non-decreasing `q`); None before the first sample."""
        if not self._t:
            return None
        want = self._t[-1] - self.delay_s - q
        if self._off is None or self._last_q is None or q < self._last_q - 1e-9:
            self._off = want
        else:
            dq = q - self._last_q
            step = (want - self._off) * (1.0 - math.exp(-dq / self.tau_s))     # low-pass: the 20 ms sawtooth of the newest-sample time averages out
            lim = self.servo * dq
            self._off += max(-lim, min(lim, step))
        self._last_q = q
        td = q + self._off
        if len(self._t) == 1 or td <= self._t[0]:
            return self._v[0].copy()
        if td >= self._t[-1]:
            return self._v[-1].copy()
        k = int(np.searchsorted(self._t, td, side="right"))
        t0, t1, a, b = self._t[k - 1], self._t[k], self._v[k - 1], self._v[k]
        f = (td - t0) / (t1 - t0)
        out = a + f * (b - a)
        qa, qb = a[3:7], b[3:7]
        if float(qa @ qb) < 0.0:                       # the shorter arc
            qb = -qb
        qi = qa + f * (qb - qa)
        out[3:7] = qi / max(float(np.linalg.norm(qi)), 1e-12)
        return out
