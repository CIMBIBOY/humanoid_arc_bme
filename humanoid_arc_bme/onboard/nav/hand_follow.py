"""Follow hand: grab the robot's forearm and walk with it. The arms are held in a fixed pose while this is on, so a pull shows up as
the shoulder moving away from where it rests. Pure logic: joint angles in, a wished (vx, wz) out; the runtime decides whether it moves.

Signs (G1 shoulder joints): pitch NEGATIVE = that arm was pulled forward; roll POSITIVE = that arm was pulled to the robot's left.
The thresholds are first guesses, to be set from a "measure" run on the robot (events.jsonl `follow`).
"""
from __future__ import annotations

from dataclasses import dataclass

ARMS = ("left", "right")
JOINTS = tuple(f"{a}_shoulder_{j}_joint" for a in ARMS for j in ("pitch", "roll"))
MODES = ("off", "measure", "hold", "free")   # measure: never moves; hold: moves only while HOLD is pressed; free: the pull alone


@dataclass(frozen=True)
class FollowConfig:
    settle_s: float = 3.0        # standing and arms quiet this long: that pose is "nobody pulls"
    quiet_rad: float = 0.04
    enter_rad: float = 0.12      # a pull starts counting
    exit_rad: float = 0.06       # ...and stops counting below this
    yank_rad: float = 0.9        # more than this: not a pull (fall, snag): stand until it is back
    tau_s: float = 0.3           # low-pass, so one step's jolt is no command
    vx: float = 0.3              # the robot does not step below 0.3 m/s
    wz: float = 0.3


class HandFollow:
    def __init__(self, cfg: FollowConfig | None = None):
        self.cfg = cfg or FollowConfig()
        self.reset()

    def reset(self) -> None:
        self.rest, self.info = None, {"ready": False}
        self._quiet_since, self._quiet_from, self._sum, self._n = None, None, None, 0
        self._d, self._t = None, None
        self._fwd, self._turn, self._yank = 0, 0, False

    def update(self, now: float, q: dict, standing: bool) -> tuple[float, float]:
        """q = joint name -> measured rad; standing = nothing is commanded. Returns (vx, wz)."""
        c = self.cfg
        v = [q.get(n) for n in JOINTS]
        if any(x is None for x in v):
            self.reset()
            return (0.0, 0.0)
        if self.rest is None:
            moved = self._quiet_from is None or max(abs(a - b) for a, b in zip(v, self._quiet_from)) > c.quiet_rad
            if not standing or moved:
                self._quiet_since, self._quiet_from, self._sum, self._n = now, v, [0.0] * len(v), 0
            elif now - self._quiet_since >= c.settle_s - 1.0:
                self._sum, self._n = [s + x for s, x in zip(self._sum, v)], self._n + 1
                if now - self._quiet_since >= c.settle_s:
                    self.rest = [s / self._n for s in self._sum]
            self.info = {"ready": False, "why": "stand still and leave the arms alone"}
            return (0.0, 0.0)
        d = [x - r for x, r in zip(v, self.rest)]
        dt = 0.0 if self._t is None else max(0.0, min(0.2, now - self._t))
        self._t = now
        a = 1.0 if self._d is None else dt / (c.tau_s + dt)
        self._d = d if self._d is None else [f + a * (x - f) for f, x in zip(self._d, d)]
        lp, lr, rp, rr = self._d
        forward = -max((lp, rp), key=abs)            # the arm that is pulled harder
        left = max((lr, rr), key=abs)
        big = max(abs(x) for x in d)
        self._yank = big > c.yank_rad or (self._yank and big > c.exit_rad)
        self._fwd = self._step(self._fwd, forward)
        self._turn = self._step(self._turn, left)
        if self._yank:
            self._fwd, self._turn = 0, 0
        vx, wz = self._fwd * c.vx, self._turn * c.wz
        self.info = {"ready": True, "forward": round(forward, 3), "left": round(left, 3), "vx": vx, "wz": wz, "yank": self._yank,
                     "d": [round(x, 3) for x in d]}
        return (vx, wz)

    def _step(self, state: int, x: float) -> int:
        if state and x * state > self.cfg.exit_rad:
            return state
        return 1 if x > self.cfg.enter_rad else -1 if x < -self.cfg.enter_rad else 0
