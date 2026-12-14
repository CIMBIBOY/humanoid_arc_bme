"""Shared helpers of the get-up engine tests: synthetic lowstate traces, fake controllers, fixture paths. No robot, no Isaac.
A plain module (not conftest.py) so that one pytest session can also collect tests/ (whose conftest.py is another module)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNNER_DIR = HERE.parent
sys.path.insert(0, str(RUNNER_DIR))

import getup_runner as g  # noqa: E402

FIXTURES = HERE / "fixtures"                  # test data only: no shipped layout, config or CLI default points here
LAYOUT_FILE = FIXTURES / "layout_standup_g1.yaml"          # base Runner (fake controller) layout
SCR_LAYOUT_FILE = FIXTURES / "layout_scripted_g1.yaml"     # scripted layout of the generic plan fixtures
V8 = FIXTURES / "getup_v8.npz"
V9 = FIXTURES / "getup_v9.npz"                             # the generic plan fixture (no pace / roll-fade keys)


def quat_pitch(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([math.cos(a / 2), 0.0, math.sin(a / 2), 0.0])


SUPINE = quat_pitch(-90.0)   # on the back: gravity along -x of the pelvis frame
PRONE = quat_pitch(90.0)
UPRIGHT = np.array([1.0, 0.0, 0.0, 0.0])


def segment(t0, dur, q, quat, hz=500.0, dq=None, gyro=None, temp=None, err=None, buttons=0, noise=0.0, seed=0):
    n = int(round(dur * hz))
    rng = np.random.default_rng(seed)
    t = t0 + np.arange(n) / hz
    Q = np.tile(np.asarray(q, float), (n, 1)) + noise * rng.standard_normal((n, 29))
    return {"t": t, "q": Q, "dq": np.tile(np.zeros(29) if dq is None else np.asarray(dq, float), (n, 1)),
            "quat": np.tile(np.asarray(quat, float), (n, 1)), "gyro": np.tile(np.zeros(3) if gyro is None else np.asarray(gyro, float), (n, 1)),
            "acc": np.tile([0.0, 0.0, 9.81], (n, 1)), "temp": np.full((n, 29), 40.0 if temp is None else float(temp)),
            "err": np.tile(np.zeros(29, int) if err is None else np.asarray(err, int), (n, 1)), "buttons": np.full(n, buttons, int),
            "mode_pr": np.zeros(n, int)}


def concat(*segs, foreign=None, foreign_until=None):
    """foreign = times at which ANOTHER writer starts to publish rt/lowcmd. A real one (SONIC) keeps publishing at 500 Hz, which the
    post-release watch relies on (a writer that stops is an alarm), so each time becomes a 500 Hz stream until `foreign_until`
    (default: the end of the trace)."""
    out = {k: np.concatenate([s[k] for s in segs]) for k in segs[0]}
    out["tick"] = np.arange(len(out["t"]))
    if foreign is not None:
        end = out["t"][-1] if foreign_until is None else foreign_until
        out["foreign_lowcmd_t"] = np.unique(np.concatenate([np.arange(f, end, 0.002) if f < end else np.array([f]) for f in foreign]))
    return out


LYING_Q = np.zeros(29)
LYING_Q[3] = LYING_Q[9] = 0.05


def lying(t0=0.0, dur=3.0, **kw):
    return segment(t0, dur, LYING_Q, SUPINE, **kw)


def standing(t0, dur, **kw):
    return segment(t0, dur, g.SONIC_DEFAULT, UPRIGHT, **kw)


class ZeroPolicy:
    """Action 0 -> target = default standing pose."""

    def __init__(self, n=29):
        self.n, self.calls, self.last_obs = n, 0, None

    def __call__(self, obs):
        self.calls += 1
        self.last_obs = obs
        return np.zeros(self.n)


class ConstPolicy(ZeroPolicy):
    def __init__(self, value, n=29):
        super().__init__(n)
        self.value = np.asarray(value, float) if np.ndim(value) else np.full(n, float(value))

    def __call__(self, obs):
        super().__call__(obs)
        return self.value.copy()


def run(trace, lay, policy=None, live=True, keys=None, delays=None, handover=True, max_seconds=None):
    link = g.ReplayLink(trace, keys=keys, delays=delays, can_command=live)
    r = g.Runner(lay, policy or ZeroPolicy(lay.n_act), link, live=live, handover=handover, verbose=False, max_seconds=max_seconds)
    code = r.run()
    return r, link, code
