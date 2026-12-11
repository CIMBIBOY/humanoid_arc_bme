"""Contact (force) estimate for the Dex3 from the motor torque the hand reports, without a learned model. numpy + json only.

Idea: the torque a finger motor reports while it closes on AIR is a function of where the finger is (spring, friction, the cable). Close the
hand on air along the same path once, record torque against joint angle (`AirBaseline`), and any torque above that curve is the object:
r_j = |tau_meas_j - tau_free_j(q_j)|, per hand joint (the magnitude: the sign convention of the real tau_est is checked on the robot, gate R4).

Events (`ContactEstimator.update`), in the order a pick goes:
* grasp_confirmed: at least 2 of the 3 fingers (thumb, index, middle) are loaded (r above r_on), and they have stopped short of the command
  (an object, not the end of the finger's range, is in the way), for `confirm_ticks` updates in a row;
* slip: after a confirmed grasp fewer than 2 fingers are loaded (r fell below r_off) while the fingers keep closing: the object is leaving;
* pull: after a confirmed grasp the residual of a loaded finger changes by more than r_pull within `pull_window_s` while the ARM IS STILL:
  somebody takes the object (the handover), or it hits something.

Thresholds are not guessed: `calibrate` takes recorded closes on air and on the object and puts each threshold midway between the two classes;
if the classes overlap (within `margin`) it REFUSES (CalibrationError) and says by how much, instead of returning a threshold that cannot work.
The profile (baseline + thresholds) is stored as one json file (`ContactProfile.save` / `.load`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from ..g1_layout import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS
from .dex3 import Dex3Hand

FINGERS = {"thumb": (0, 1, 2), "middle": (3, 4), "index": (5, 6)}       # joint indices of g1_layout's hand order
N_JOINTS = 7
MIN_TRAVEL_RAD = 0.05                                                    # a joint that moved less than this in the air closes has no path to learn


class CalibrationError(ValueError):
    """The recorded closes do not separate air from object (or are unusable): no threshold is returned."""


@dataclass(frozen=True)
class Close:
    """One recorded close of one hand: time (s, T), measured joints q (T, 7), measured torque tau (T, 7), commanded joints cmd (T, 7)."""

    t: np.ndarray
    q: np.ndarray
    tau: np.ndarray
    cmd: np.ndarray

    def __post_init__(self):
        n = len(self.t)
        for name in ("q", "tau", "cmd"):
            a = np.asarray(getattr(self, name), float)
            if a.shape != (n, N_JOINTS) or not np.all(np.isfinite(a)):
                raise CalibrationError(f"Close.{name}: need ({n}, {N_JOINTS}) finite values, got {a.shape}")
            object.__setattr__(self, name, a)
        object.__setattr__(self, "t", np.asarray(self.t, float))
        if n < 10 or np.any(np.diff(self.t) <= 0.0):
            raise CalibrationError("Close: at least 10 samples with increasing time")


class AirBaseline:
    """tau_free_j(q_j): the torque of each hand joint while the hand closes on air, interpolated in q (clamped to the recorded range)."""

    def __init__(self, q_grid: np.ndarray, tau_grid: np.ndarray):
        self.q_grid, self.tau_grid = np.asarray(q_grid, float), np.asarray(tau_grid, float)         # (7, K) each, q ascending per joint

    @classmethod
    def from_closes(cls, closes: Sequence[Close], bins: int = 40) -> "AirBaseline":
        """Median torque per joint angle bin over all the air closes (a median keeps one bumped close from shaping the curve)."""
        if not closes:
            raise CalibrationError("no air closes")
        q, tau = np.vstack([c.q for c in closes]), np.vstack([c.tau for c in closes])
        qg, tg = np.zeros((N_JOINTS, bins)), np.zeros((N_JOINTS, bins))
        for j in range(N_JOINTS):
            lo, hi = q[:, j].min(), q[:, j].max()
            if hi - lo < MIN_TRAVEL_RAD:
                raise CalibrationError(f"joint {j} did not move in the air closes: no baseline along its path")
            edges = np.linspace(lo, hi, bins + 1)
            idx = np.clip(np.digitize(q[:, j], edges) - 1, 0, bins - 1)
            for b in range(bins):
                m = idx == b
                qg[j, b] = (edges[b] + edges[b + 1]) / 2 if not m.any() else np.median(q[m, j])
                tg[j, b] = np.nan if not m.any() else np.median(tau[m, j])
            good = np.isfinite(tg[j])
            tg[j] = np.interp(qg[j], qg[j][good], tg[j][good])                                     # an empty bin takes its neighbours' value
        return cls(qg, tg)

    def tau_free(self, q) -> np.ndarray:
        q = np.asarray(q, float)
        return np.array([np.interp(q[j], self.q_grid[j], self.tau_grid[j]) for j in range(N_JOINTS)])

    def residual(self, q, tau) -> np.ndarray:
        """(7,) |tau - tau_free(q)| for one sample, or (T, 7) for T samples."""
        q, tau = np.asarray(q, float), np.asarray(tau, float)
        if q.ndim == 1:
            return np.abs(tau - self.tau_free(q))
        return np.abs(tau - np.stack([self.tau_free(r) for r in q]))


@dataclass(frozen=True)
class ContactThresholds:
    r_on: float                          # N m: a finger is loaded above this residual
    r_off: float                         # N m: a loaded finger is unloaded below this (hysteresis: r_off < r_on)
    short_rad: float                     # rad: fingers are "stopped short" when measured is this far from the command
    r_pull: float                        # N m: a change of a loaded finger's residual within pull_window_s that is a pull
    pull_window_s: float = 0.3           # s: the window of that change
    stop_dq: float = 0.15                # rad/s: a finger slower than this has stopped (a closing finger of the Dex3 moves at about 1 rad/s)
    arm_still_mps: float = 0.03          # m/s: the arm (hand speed) counts as still below this (pull needs it: a swinging arm moves the load)
    confirm_ticks: int = 3               # updates in a row that grasp_confirmed must hold (debounce of single noisy samples)


@dataclass(frozen=True)
class ContactState:
    residual: np.ndarray                 # (7,) per joint
    loaded: dict                         # finger -> bool
    confirmed: bool                      # a grasp is confirmed and still held
    events: tuple = ()                   # "grasp_confirmed" | "slip" | "pull": new in THIS update


def _finger_values(res: np.ndarray) -> dict:
    return {f: float(np.max(res[list(idx)])) for f, idx in FINGERS.items()}


def _hold_window(c: Close, frac: float) -> slice:
    return slice(int(len(c.t) * (1.0 - frac)), len(c.t))


def _second_largest(values) -> float:
    return float(sorted(values, reverse=True)[1])                  # at least two fingers must reach it


def _midpoint(name: str, low: float, high: float, margin: float, unit: str) -> float:
    """Halfway between the worst case of the "no contact" class (low) and the weakest case of the "contact" class (high); refuses without a
    margin (high >= (1 + margin) * low) and without any gap."""
    if not high > low or high < (1.0 + margin) * low:
        raise CalibrationError(f"{name}: the classes overlap: air up to {low:.4f} {unit}, object from {high:.4f} {unit} "
                               f"(need object >= {1.0 + margin:.2f} x air). Record again, or the signal cannot tell them apart")
    return 0.5 * (low + high)


def calibrate(air: Sequence[Close], obj: Sequence[Close], baseline: AirBaseline | None = None, margin: float = 0.5, hold_frac: float = 0.3,
              pulls: Sequence[Close] = (), **fixed) -> "ContactProfile":
    """Thresholds from recorded closes. `air`: closes on air along the path (they also make the baseline unless one is given); `obj`: closes
    on the object, held at the end (`hold_frac` of each close is the hold); `pulls` (optional): closes on the object where the hold was
    pulled. `margin`: object must exceed air by this fraction (0.5: 50 %). `fixed`: ContactThresholds fields that are not data (stop_dq,
    arm_still_mps, pull_window_s, confirm_ticks). Raises CalibrationError instead of returning a threshold the data cannot support."""
    if len(air) < 3 or len(obj) < 3:
        raise CalibrationError(f"need at least 3 closes of each class, got {len(air)} on air and {len(obj)} on the object")
    base = baseline if baseline is not None else AirBaseline.from_closes(air)
    window = float(fixed.get("pull_window_s", ContactThresholds.pull_window_s))
    holds = [_hold_window(c, hold_frac) for c in obj]
    res_air = [_finger_values_series(base, c) for c in air]
    res_obj = [_finger_values_series(base, c)[h] for c, h in zip(obj, holds)]
    air_max = max(float(r.max()) for r in res_air)                                          # the worst false load in air, any finger, any time
    obj_min = min(_second_largest([float(np.median(r[:, k])) for k in range(3)]) for r in res_obj)   # the weakest grasp: its second finger
    r_on = _midpoint("r_on", air_max, obj_min, margin, "N m")
    r_off = 0.5 * (air_max + r_on)                                                           # between air and r_on: hysteresis
    short_air = max(max(_shortfall(c, slice(None))) for c in air)
    short_obj = min(_second_largest(_shortfall(c, h)) for c, h in zip(obj, holds))
    short = _midpoint("short_rad", short_air, short_obj, margin, "rad")
    jitter = max(_max_change(r, c.t[h], window) for r, c, h in zip(res_obj, obj, holds))     # how much a held residual moves by itself
    if pulls:
        swing = min(_max_change(_finger_values_series(base, c), c.t, window) for c in pulls)
    else:
        swing = 0.5 * (obj_min - air_max)                                                    # a pull that unloads half of the weakest grasp
    r_pull = _midpoint("r_pull", jitter, swing, margin, "N m")
    return ContactProfile(base, ContactThresholds(r_on=r_on, r_off=r_off, short_rad=short, r_pull=r_pull, **fixed))


def _finger_values_series(base: AirBaseline, c: Close) -> np.ndarray:
    """(T, 3) residual per finger (thumb, middle, index) over a close."""
    r = base.residual(c.q, c.tau)
    return np.stack([r[:, list(idx)].max(axis=1) for idx in FINGERS.values()], axis=1)


def _shortfall(c: Close, s: slice) -> list:
    """Median distance (rad) between command and measurement per finger (max over its joints) over the samples `s`."""
    d = np.abs(c.cmd - c.q)[s]
    return [float(np.median(d[:, list(idx)].max(axis=1))) for idx in FINGERS.values()]


def _max_change(series: np.ndarray, t: np.ndarray, window: float) -> float:
    """Largest change of any finger's value between two samples `window` apart."""
    best = 0.0
    for i in range(len(t)):
        j = int(np.searchsorted(t, t[i] - window, side="right")) - 1
        if j >= 0:
            best = max(best, float(np.max(np.abs(series[i] - series[j]))))
    return best


@dataclass(frozen=True)
class ContactProfile:
    baseline: AirBaseline
    thresholds: ContactThresholds

    def save(self, path) -> None:
        with open(path, "w") as f:
            json.dump({"baseline": {"q": self.baseline.q_grid.tolist(), "tau": self.baseline.tau_grid.tolist()},
                       "thresholds": asdict(self.thresholds)}, f)

    @classmethod
    def load(cls, path) -> "ContactProfile":
        d = json.load(open(path))
        return cls(AirBaseline(np.array(d["baseline"]["q"]), np.array(d["baseline"]["tau"])), ContactThresholds(**d["thresholds"]))


class ContactEstimator:
    """One hand's contact state over time. Call `update` at every hand-state sample while the hand closes, holds and hands over; `reset()`
    when the object is released. Never raises on a bad sample (NaN, wrong shape): it reports nothing for that sample."""

    def __init__(self, side: str, profile: ContactProfile):
        self.hand, self.profile = Dex3Hand(side), profile
        self.joint_names = LEFT_HAND_JOINTS if side == "left" else RIGHT_HAND_JOINTS
        self._closing = np.sign(self.hand.closed_pose - self.hand.open_pose)       # +1 where the joint's closing direction is positive
        self.reset()

    def reset(self) -> None:
        self._prev: tuple | None = None            # (t, q)
        self._streak = 0
        self._confirmed = False
        self._pulled = False
        self._loaded = {f: False for f in FINGERS}
        self._history: list = []                   # (t, per-finger residual) over the last pull window

    def update(self, t: float, q, tau, cmd, hand_speed_mps: float = 0.0) -> ContactState:
        """One sample: time t (s), measured joints q, measured torque tau, commanded joints cmd (all 7), and the speed of the hand in the
        world (m/s: from the arm's forward kinematics) for the pull test."""
        th = self.profile.thresholds
        try:
            q, tau, cmd = (np.asarray(v, float).reshape(N_JOINTS) for v in (q, tau, cmd))
        except ValueError:
            return ContactState(np.zeros(N_JOINTS), dict(self._loaded), self._confirmed)
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(tau)) and np.all(np.isfinite(cmd)) and np.isfinite(t)):
            return ContactState(np.zeros(N_JOINTS), dict(self._loaded), self._confirmed)
        res = self.profile.baseline.residual(q, tau)
        fres = _finger_values(res)
        dq = np.zeros(N_JOINTS) if self._prev is None or t <= self._prev[0] else (q - self._prev[1]) / (t - self._prev[0])
        self._prev = (t, q)
        for f, v in fres.items():                                                       # hysteresis per finger
            self._loaded[f] = v > th.r_on or (self._loaded[f] and v > th.r_off)
        n_loaded = sum(self._loaded.values())
        speed = {f: float(np.max(np.abs(dq[list(idx)]))) for f, idx in FINGERS.items()}
        short = {f: float(np.max(np.abs(cmd - q)[list(idx)])) > th.short_rad for f, idx in FINGERS.items()}
        stopped_short = sum(self._loaded[f] and speed[f] < th.stop_dq and short[f] for f in FINGERS)
        closing = float(np.mean(dq * self._closing)) > th.stop_dq                         # the fingers as a whole still move toward closed
        events = []
        if not self._confirmed:
            self._streak = self._streak + 1 if (n_loaded >= 2 and stopped_short >= 2) else 0
            if self._streak >= th.confirm_ticks:
                self._confirmed, self._pulled, self._history = True, False, []
                events.append("grasp_confirmed")
        elif not self._pulled:
            self._history = [(ts, v) for ts, v in self._history if t - ts <= th.pull_window_s] + [(t, fres)]
            first_t, old = self._history[0]
            change = max(abs(fres[f] - old[f]) for f in FINGERS if self._loaded[f] or old[f] > th.r_off)
            if t - first_t >= 0.5 * th.pull_window_s and change > th.r_pull and hand_speed_mps < th.arm_still_mps:
                events.append("pull")                                                    # first: a pulled-out object also lets the fingers close on
                self._pulled = True
            elif n_loaded < 2 and closing:
                events.append("slip")
                self._confirmed, self._streak = False, 0
        return ContactState(res, dict(self._loaded), self._confirmed, tuple(events))
