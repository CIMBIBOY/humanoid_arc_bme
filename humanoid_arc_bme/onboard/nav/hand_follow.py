"""Follow hand: the robot offers one hand, a person takes it and leads. Pure logic: arm joint angles and torques in; out come the arm
reference the policy should hold (`ref`, 17 upper-body values) and a wished (vx, wz). The runtime decides whether it moves.

Compliance ("clutch"): every arm reference joint is kept within `hold_rad` of where the arm really is. A pull therefore meets a spring of
bounded strength and then slides along with the hand; on release the arm settles and returns SLOWLY to the offered pose.

Pull: after a grab the arm is held still for tare_s; that position is the zero (the grip's own weight is not a command). Then the shoulder
(and elbow) moving from the zero AND being held away from its reference is a command. Let go: the reference error vanishes, so it stops.

Signs (G1): shoulder pitch NEGATIVE = forward; roll POSITIVE = to the robot's left; elbow POSITIVE = forearm further down/out.
All thresholds are first guesses, to be set from a "measure" run (events.jsonl `follow`).
"""
from __future__ import annotations

from dataclasses import dataclass

ARMS = ("left", "right")
_PARTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
JOINTS = tuple(f"{a}_{p}_joint" for a in ARMS for p in _PARTS)          # the order of the arms in UPPER_BODY_JOINTS
OFFERED = {"left": (-0.45, 0.30, 0.0, 0.7, 0.0, 0.0, 0.0), "right": (-0.45, -0.30, 0.0, 0.7, 0.0, 0.0, 0.0)}
HANG = {"left": (-0.037, 0.373, -0.642, 1.071, -0.114, 0.006, 0.063), "right": (0.023, -0.369, 0.671, 1.164, -0.231, 0.144, -0.126)}
# The guided recording of measure mode: (what the person is told to do, seconds). "left" / "right" are the ROBOT's.
RECORDING = (("do not touch the arm", 6.0), ("take the hand and hold it still", 6.0), ("pull FORWARD and hold", 5.0),
             ("bring it back, keep holding", 4.0), ("pull to the robot's LEFT and hold", 5.0), ("bring it back, keep holding", 4.0),
             ("pull to the robot's RIGHT and hold", 5.0), ("bring it back, keep holding", 4.0), ("push BACK toward the robot and hold", 5.0),
             ("let go and do not touch", 8.0))
MODES = ("off", "measure", "hold", "free")   # measure: never moves; hold: moves only while HOLD is pressed; free: the pull alone
FIRMNESS = {"soft": 0.10, "normal": 0.15, "firm": 0.25}                 # hold_rad


@dataclass(frozen=True)
class FollowConfig:
    settle_s: float = 2.0         # arm and reference quiet this long at the start: "nobody touches it"
    settle_hold_rad: float = 0.4  # the clutch while first raising the arm (its sag is not known yet)
    wrist_hold_rad: float = 0.05
    quiet_rad: float = 0.04
    contact_rad: float = 0.05     # reference error of the offered arm that means "somebody took it"
    release_rad: float = 0.03
    still_push_rad: float = 0.07  # lying still (still_s) below this error = nobody holds it (it rests up to 0.06 off after a move)
    still_s: float = 2.0
    tare_s: float = 1.0
    enter_rad: float = 0.12       # a pull starts counting
    exit_rad: float = 0.06
    force_rad: float = 0.04       # the arm must also be held this far from its reference, the same way
    yank_rad: float = 0.9
    tau_s: float = 0.3            # low-pass
    return_rate: float = 0.15     # rad/s back to the offered pose when free
    held_rate: float = 0.05       # ...while held
    tau_shoulder: float = 6.0     # Nm above the untouched torque (shoulder, elbow) for trip_s: switch off
    tau_wrist: float = 2.0
    tau_abs: float = 18.0         # while raising, before the untouched torque is known
    trip_s: float = 1.5
    vx: float = 0.3               # the robot does not step below 0.3 m/s
    wz: float = 0.3


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


class HandFollow:
    def __init__(self, cfg: FollowConfig | None = None):
        self.cfg = cfg or FollowConfig()
        self.arm, self.hold_rad = "left", FIRMNESS["normal"]
        self.reset()

    def reset(self) -> None:
        self.ref, self.trip, self.info = None, None, {"ready": False, "state": "settling"}
        self._arm_ref, self._free, self._rest, self._tau_free = None, None, None, None
        self.state = "settling"
        self.zero = None
        self._t, self._e, self._d = None, None, None
        self._quiet = self._win = self._release_since = self._over_since = None
        self._fwd = self._turn = 0
        self.prompt, self._rec_t0, self._still = "", None, None

    def _record(self, now: float) -> None:
        self._rec_t0 = now if self._rec_t0 is None else self._rec_t0
        left = now - self._rec_t0
        for i, (text, seconds) in enumerate(RECORDING):
            if left < seconds:
                self.prompt = f"{i + 1}/{len(RECORDING)}: {text} ({seconds - left:.0f} s)"
                return
            left -= seconds
        self.prompt = "recording done"

    def sample(self, q: dict, tau: dict | None) -> dict:
        """One row of the recording: the offered arm's seven joints."""
        base = 0 if self.arm == "left" else 7
        names = JOINTS[base:base + 7]
        return {"step": self.prompt, "arm": self.arm, "q": [round(float(q.get(n, 0.0)), 4) for n in names],
                "ref": None if self.ref is None else [round(x, 4) for x in self.ref[3 + base:10 + base]],
                "tau": None if not tau else [round(float(tau.get(n, 0.0)), 2) for n in names]}

    def rezero(self) -> None:
        if self.state in ("tare", "lead"):
            self.state, self.zero, self._win, self._d, self._fwd, self._turn = "tare", None, None, None, 0, 0

    def update(self, now: float, q: dict, standing: bool, tau: dict | None = None) -> tuple[float, float]:
        """q / tau = joint name -> measured rad / Nm; standing = nothing is commanded. Returns (vx, wz)."""
        c = self.cfg
        v = [q.get(n) for n in JOINTS]
        if any(x is None for x in v):
            self.reset()
            return (0.0, 0.0)
        dt = 0.0 if self._t is None else max(0.0, min(0.1, now - self._t))
        self._t = now
        base = 0 if self.arm == "left" else 7
        goal = list(OFFERED["left"] if self.arm == "left" else HANG["left"]) + list(OFFERED["right"] if self.arm == "right" else HANG["right"])
        if self._arm_ref is None:
            self._arm_ref = list(v)
        ref = self._arm_ref
        free = self._free or [0.0] * 14
        rate = c.held_rate if self.state in ("tare", "lead") else c.return_rate
        for i in range(14):
            hold = c.wrist_hold_rad if i % 7 >= 4 else self.hold_rad
            if self._free is None:
                hold = c.settle_hold_rad
            ref[i] += _clip(goal[i] - ref[i], -rate * dt, rate * dt)
            ref[i] = _clip(ref[i], v[i] - free[i] - hold, v[i] - free[i] + hold)
        self.ref = [0.0, 0.0, 0.0] + list(ref)
        t = None if tau is None else [tau.get(n) for n in JOINTS]
        t = None if t is None or any(x is None for x in t) else t
        self._watch_torque(now, t, base)
        if self.state == "settling":
            return self._settle(now, v, t)
        self._record(now)
        e = [v[base + i] - ref[base + i] - free[base + i] for i in range(7)]
        a = 1.0 if self._e is None else dt / (c.tau_s + dt)
        self._e = e if self._e is None else [f + a * (x - f) for f, x in zip(self._e, e)]
        now3 = [v[base], v[base + 1], v[base + 3]]                        # shoulder pitch, shoulder roll, elbow
        push = max(abs(x) for x in e[:4])
        if self.state != "ready":
            self._release_since = None if push >= c.release_rad else (now if self._release_since is None else self._release_since)
            if self._release_since is not None and now - self._release_since >= 0.5:
                self.state, self.zero, self._d, self._fwd, self._turn = "ready", None, None, 0, 0
        arm = v[base:base + 4]
        if self._still is None or max(abs(x - y) for x, y in zip(arm, self._still[1])) > 0.01:
            self._still = (now, arm)
        if self.state == "lead" and push < c.still_push_rad and now - self._still[0] >= c.still_s:
            self.state, self.zero, self._d, self._fwd, self._turn = "ready", None, None, 0, 0
        if self.state == "ready" and push > max(c.contact_rad, c.still_push_rad):
            self.state, self._win, self._release_since = "tare", None, None
        forward = left = 0.0
        if self.state == "tare":
            if not standing or self._win is None or max(abs(x - y) for x, y in zip(now3, self._win[1])) > c.quiet_rad:
                self._win = (now, now3, [0.0, 0.0, 0.0], 0)
            start, first, total, n = self._win
            self._win = (start, first, [s + x for s, x in zip(total, now3)], n + 1)
            if now - start >= c.tare_s:
                self.zero = [s / self._win[3] for s in self._win[2]]
                self.state = "lead"
        elif self.state == "lead":
            d = [x - z for x, z in zip(now3, self.zero)]
            self._d = d if self._d is None else [f + a * (x - f) for f, x in zip(self._d, d)]
            dp, dr, de = self._d
            forward, left = -dp + 0.5 * de, dr
            f_force = -self._e[0] + 0.5 * self._e[3]
            self._fwd = self._step(self._fwd, forward, f_force)
            self._turn = self._step(self._turn, left, self._e[1])
            self._fwd = max(0, self._fwd)         # NEVER backwards (operator, 2026-12-16)
            if max(abs(x) for x in d) > c.yank_rad or push < c.release_rad:          # fall / snag, or let go: stand now
                self._fwd = self._turn = 0
        vx, wz = self._fwd * c.vx, self._turn * c.wz
        self.info = {"ready": True, "state": self.state, "forward": round(forward, 3), "left": round(left, 3), "vx": vx, "wz": wz,
                     "e": [round(x, 3) for x in e[:4]], "q": [round(x, 3) for x in now3],
                     "tau": None if t is None else [round(x, 1) for x in t[base:base + 7]], "prompt": self.prompt}
        return (vx, wz)

    def _settle(self, now, v, t) -> tuple[float, float]:
        c, ref = self.cfg, list(self._arm_ref)
        if (self._quiet is None or max(abs(a - b) for a, b in zip(v, self._quiet[1])) > c.quiet_rad
                or max(abs(a - b) for a, b in zip(ref, self._quiet[2])) > 0.02):
            self._quiet = (now, list(v), ref)
        elif now - self._quiet[0] >= c.settle_s:
            self._free, self._rest, self._tau_free = [a - b for a, b in zip(v, ref)], list(v), None if t is None else list(t)
            self.state = "ready"
        self.info = {"ready": False, "state": "settling", "why": "raising the hand: stand still, do not touch the arms"}
        return (0.0, 0.0)

    def _watch_torque(self, now, t, base) -> None:
        c = self.cfg
        if t is None:
            return
        over = None
        for i in range(base, base + 7):
            wrist = i % 7 >= 4
            x = abs(t[i] - self._tau_free[i]) if self._tau_free is not None else abs(t[i])
            lim = (c.tau_wrist if wrist else c.tau_shoulder) if self._tau_free is not None else (c.tau_abs / 4 if wrist else c.tau_abs)
            # only MORE effort than holding itself takes: a hand carrying the arm's weight drops the torque from -6 Nm to 0, which is
            # help, not force (robot, 2026-12-16: a measure run switched off like that)
            harder = self._tau_free is None or abs(t[i]) > abs(self._tau_free[i])
            if x > lim and (harder or x > 2 * lim + abs(self._tau_free[i])):
                over = f"{JOINTS[i]}: {x:.1f} Nm"
        self._over_since = None if over is None else (now if self._over_since is None else self._over_since)
        if self._over_since is not None and now - self._over_since >= c.trip_s:
            self.trip = over

    def _step(self, state: int, x: float, force: float) -> int:
        c = self.cfg
        if state and x * state > c.exit_rad and force * state > c.release_rad:
            return state
        for s in (1, -1):
            if x * s > c.enter_rad and force * s > c.force_rad:
                return s
        return 0
