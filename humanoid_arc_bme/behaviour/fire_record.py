"""Flight recorder of the fall guard: what the guard saw and what it was given in the seconds around a fire.

A fire of the guard is rare and its cause cannot be reconstructed afterwards from the 10 Hz status. This keeps every guard step of the last
`pre_s` + `post_s` seconds in memory (one row per step: time, measured joints, pelvis quaternion, gyro, the joint targets the standing
controller (SONIC) sent last, the guard's own features, the reflex output). When the supervisor marks a fire, `post_s` seconds later it writes
one npz with the `pre_s` seconds before and the `post_s` after the fire next to the run's other files (`fire_<n>.npz`). Nothing is written
without a fire. Pure numpy; the recorder never raises into the supervisor's tick.

Columns of the npz: t (s, supervisor clock), q (n, 29), quat (n, 4: w x y z), gyro (n, 3), q_cmd (n, 29; NaN when none is given, as in the reflex),
q_reflex (n, 29; NaN while the guard outputs nothing), feat_<name> (n; the guard's `feat` scalars: tilt, sd, sd_com, rate, calib),
stepping (n, bool), state (n, str: the guard's state after the step), t_fire (scalar), reason (str), guard_e0 (2; the guard's auto-zero of the
COM estimate at the fire, NaN if not yet calibrated: with it a replay of the rows through a new FallGuard reproduces the fire exactly).
"""
from __future__ import annotations

import collections
from pathlib import Path

import numpy as np

SCALAR_FEATURES = ("tilt", "sd", "sd_com", "rate", "calib")


class FireRecorder:
    def __init__(self, run_dir, pre_s: float = 3.0, post_s: float = 3.0, hz: float = 50.0):
        self.run_dir, self.pre_s, self.post_s = Path(run_dir), float(pre_s), float(post_s)
        self.rows: collections.deque = collections.deque(maxlen=int((pre_s + post_s) * hz) + 1)   # the window of a fire: pre + post, rolling until a fire
        self.t_fire: float | None = None
        self.reason = ""
        self.guard_e0 = np.full(2, np.nan)
        self.written: list[Path] = []

    def push(self, t: float, q, quat, gyro, q_cmd, guard, out) -> None:
        """One guard step. `guard`: the FallGuard (its feat / stepping / state / reason are read); `out`: what step() returned (or None)."""
        feat = getattr(guard, "feat", None) or {}
        e0 = getattr(guard, "e0", None)
        if self.t_fire is None:                              # the calibration the fire was decided with (a finished reflex re-arms the guard: e0 is dropped)
            self.guard_e0 = np.full(2, np.nan) if e0 is None else np.asarray(e0, float)
        self.rows.append((t, np.asarray(q, float), np.asarray(quat, float), np.asarray(gyro, float),
                          None if q_cmd is None else np.asarray(q_cmd, float), None if out is None else np.asarray(out["q"], float),
                          {k: float(feat[k]) for k in SCALAR_FEATURES if k in feat}, bool(getattr(guard, "stepping", False)),
                          str(getattr(guard, "state", ""))))
        if self.t_fire is not None and t - self.t_fire >= self.post_s:
            self.flush()

    def fired(self, t: float, reason) -> None:
        """The supervisor's `_fire`: the fire time, so that post_s seconds later the file is written."""
        if self.t_fire is None:
            self.t_fire, self.reason = float(t), str(reason)

    def flush(self) -> Path | None:
        """Write what is held now (called by push after post_s, and by the supervisor at its exit while a fire is still being recorded)."""
        if self.t_fire is None:
            return None
        rows = [r for r in self.rows if r[0] >= self.t_fire - self.pre_s]
        if not rows:
            return None
        nan = np.full(29, np.nan)
        cols = list(zip(*rows))
        data = {"t": np.array(cols[0]), "q": np.stack(cols[1]), "quat": np.stack(cols[2]), "gyro": np.stack(cols[3]),
                "q_cmd": np.stack([nan if v is None else v for v in cols[4]]), "q_reflex": np.stack([nan if v is None else v for v in cols[5]]),
                "stepping": np.array(cols[7]), "state": np.array(cols[8]), "t_fire": np.array(self.t_fire), "reason": np.array(self.reason), "guard_e0": self.guard_e0}
        for k in SCALAR_FEATURES:
            data["feat_" + k] = np.array([f.get(k, np.nan) for f in cols[6]])
        path = self.run_dir / f"fire_{len(self.written) + 1}.npz"
        np.savez_compressed(path, **data)
        self.written.append(path)
        self.t_fire = None
        return path
