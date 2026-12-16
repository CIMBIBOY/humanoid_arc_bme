"""Where the person leading stands, from the head lidar. Pure logic: floor-levelled body points (N, 3) in, (x ahead, y left) out.

Only returns at upper-body height count, so the robot's own offered arm and most furniture stay out; things wider than a person (walls)
are not one. Picked up beside the offered hand, then followed by position. UNTRIED on the robot: measure mode only logs it."""
from __future__ import annotations

import numpy as np

Z = (1.0, 1.5)             # m above the floor (the lidar hangs upside down at 1.24 m: little is seen above 1.35 near by)
OWN_M = 0.35               # closer to the body axis than this is the robot itself
CELL_M, MIN_POINTS, MAX_WIDTH_M = 0.1, 8, 0.8
ACQUIRE_X, ACQUIRE_Y = (-0.3, 1.2), (0.15, 1.0)     # y: on the side of the offered hand
FRONT_X, FRONT_Y = (0.4, 2.5), 0.6                  # "follow person" (side 0): picked up in front of the robot
GATE_M, LOST_S = 0.5, 1.0
# VX_MIN / BACK_V: below 0.3 m/s the controller sends IDLE; asked for 0.2 it froze mid-stride ("jumped", 2026-12-16)
# following: start walking beyond START_M, stop inside STOP_M. Never backwards, never sideways.
START_M, STOP_M, VX_MIN, VX_MAX = 0.7, 0.5, 0.31, 0.4   # 0.5 m: operator, 2026-12-16
TURN_ON, TURN_OFF, WZ_MIN, WZ_MAX = 0.12, 0.06, 0.2, 0.5
FACE_RAD, KEEP_RAD = 0.15, 0.35                      # turn to face first; step only once within FACE, keep stepping within KEEP (operator)
BACK_ON_M, BACK_V = 0.4, 0.31                        # the person closer than this: step back (only with room behind), until STOP_M
RESTART_S = 0.8                                      # after stopping, stand at least this long: stop-go made it bounce on its legs
VIA_SAME_RAD, VIA_HOLD_S = 0.4, 2.0                 # the detour point flipped side every tick in a tight space: keep it this long
VIA_GIVE_UP_S, VIA_PAUSE_S = 5.0, 5.0                 # turning after detours this long without a step: face the person and stand
SETTLE_AFTER_RAD, SETTLE_S = 0.5, 0.6                 # turned this far on the spot: stand this long before the first step (operator)
FRONT_LOST_S = 8.0                                   # "follow person": how long it stands and looks where the person was last


def clusters(points: np.ndarray) -> list:
    """[(x, y, n)] of the person-sized groups of returns (cells that touch are one group)."""
    p = np.asarray(points, float).reshape(-1, 3)
    r = np.hypot(p[:, 0], p[:, 1])
    p = p[(p[:, 2] >= Z[0]) & (p[:, 2] <= Z[1]) & (r >= OWN_M) & (r <= 3.0)]
    if not len(p):
        return []
    # work on the occupied cells, not on the points: a scan has thousands of returns (a Python loop over them held the interpreter)
    keys, inv, count = np.unique(np.floor(p[:, :2] / CELL_M).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    total, lo, hi = np.zeros((len(keys), 2)), np.full((len(keys), 2), np.inf), np.full((len(keys), 2), -np.inf)
    np.add.at(total, inv, p[:, :2])
    np.minimum.at(lo, inv, p[:, :2])
    np.maximum.at(hi, inv, p[:, :2])
    cells = {key: i for i, key in enumerate(map(tuple, keys.tolist()))}
    out, seen = [], set()
    for start in cells:
        if start in seen:
            continue
        stack, group = [start], []
        seen.add(start)
        while stack:
            cx, cy = stack.pop()
            group.append(cells[(cx, cy)])
            for n in ((cx + i, cy + j) for i in (-1, 0, 1) for j in (-1, 0, 1)):
                if n in cells and n not in seen:
                    seen.add(n)
                    stack.append(n)
        n = int(count[group].sum())
        if n >= MIN_POINTS and float((hi[group].max(axis=0) - lo[group].min(axis=0)).max()) <= MAX_WIDTH_M:
            x, y = total[group].sum(axis=0) / n
            out.append((float(x), float(y), n))
    return out


class PersonTrack:
    def __init__(self):
        self.stop_m = STOP_M                          # page: follow distance; survives reset()
        self.reset()

    def reset(self) -> None:
        self.at, self._seen, self._near, self.lost = None, 0.0, -1e9, False
        self._walk = self._turning = self._aligned = self._back = False
        self._yaw, self._walked, self._rest_until = None, False, -1e9
        self._via, self._via_t, self._stuck_since, self._no_via_until = None, 0.0, None, -1e9
        self._turned, self._drive_t = 0.0, None

    def _detour(self, now: float, via):
        """The bearing to walk round something, or None. Held for VIA_HOLD_S so it cannot swing from side to side."""
        if via is None or now < self._no_via_until:
            self._via = self._stuck_since = None
            return None
        new = float(np.arctan2(via[1], via[0]))
        if self._via is None or abs(new - self._via) <= VIA_SAME_RAD or now - self._via_t >= VIA_HOLD_S:
            if self._via is None or abs(new - self._via) > VIA_SAME_RAD:
                self._via_t = now
            self._via = new
        return self._via

    def age(self, now: float) -> float:
        """Seconds since the person was last really seen (inf = not picked up)."""
        return float("inf") if self.at is None else now - max(self._seen, self._near)

    def drive(self, now: float, via=None, room_behind: bool = False) -> tuple[float, float]:
        """(vx, wz) towards the followed person; zero unless seen in the last 0.5 s. via = the point to walk to on the way round
        something (nav/local_route): while walking it is what the robot heads for; once close it faces the person again."""
        if self.age(now) > 0.5:
            self._walk = self._turning = self._aligned = self._back = False
            return (0.0, 0.0)
        x, y = self.at
        dist, bearing = float(np.hypot(x, y)), float(np.arctan2(y, x))
        self._walk = dist > (self.stop_m if self._walk else self.stop_m + START_M - STOP_M)
        dt, self._drive_t = (0.0 if self._drive_t is None else min(0.2, max(0.0, now - self._drive_t))), now
        detour = self._detour(now, via) if self._walk else None
        self._back = room_behind and dist < (STOP_M if self._back else BACK_ON_M) and abs(bearing) < 1.0
        if detour is not None:
            bearing = detour
        self._turning = abs(bearing) > (TURN_OFF if self._turning else TURN_ON)
        wz = float(np.sign(bearing)) * min(WZ_MAX, max(WZ_MIN, abs(bearing))) if self._turning else 0.0
        self._aligned = abs(bearing) <= (KEEP_RAD if self._aligned else FACE_RAD)
        vx = min(VX_MAX, max(VX_MIN, 0.6 * (dist - STOP_M))) if self._walk and self._aligned else 0.0
        if self._walked and vx == 0.0:
            self._rest_until = now + RESTART_S
        self._walked = vx > 0.0
        if vx > 0.0 and self._turned >= SETTLE_AFTER_RAD:          # let the turn finish before the first step
            self._rest_until, self._turned = max(self._rest_until, now + SETTLE_S), 0.0
        if now < self._rest_until:                  # only ever delays a start, never a stop
            vx, self._walked = 0.0, False
        if vx > 0.0:
            self._turned, self._stuck_since = 0.0, None
        else:
            self._turned += abs(wz) * dt
            if detour is not None and self._walk:
                self._stuck_since = now if self._stuck_since is None else self._stuck_since
                if now - self._stuck_since >= VIA_GIVE_UP_S:
                    self._no_via_until, self._via, self._stuck_since = now + VIA_PAUSE_S, None, None
        return (-BACK_V if self._back else vx, wz)

    def update(self, now: float, points, side: int, yaw: float | None = None):
        """side = +1 / -1: beside the left / right hand; 0: in front of the robot. Returns (x, y) or None.
        In front (0) a lost person is NOT picked up again: it would follow whoever came next."""
        if yaw is not None and self.at is not None and self._yaw is not None:      # the robot turned: the last spot turns with it
            d = self._yaw - yaw
            c, s_ = np.cos(d), np.sin(d)
            self.at = (float(c * self.at[0] - s_ * self.at[1]), float(s_ * self.at[0] + c * self.at[1]))
            if self._via is not None:
                self._via += d
        self._yaw = yaw
        if self.at is not None and now - self._seen > (FRONT_LOST_S if side == 0 else LOST_S):
            self.at, self.lost = None, side == 0
        if self.lost:
            return None
        found = clusters(points)
        if self.at is None:
            box = (ACQUIRE_X, lambda y: ACQUIRE_Y[0] <= y * side <= ACQUIRE_Y[1]) if side else (FRONT_X, lambda y: abs(y) <= FRONT_Y)
            near = [c for c in found if box[0][0] <= c[0] <= box[0][1] and box[1](c[1])]
            pick = min(near, key=lambda c: c[0] ** 2 + c[1] ** 2, default=None)
        else:
            d = lambda c: (c[0] - self.at[0]) ** 2 + (c[1] - self.at[1]) ** 2
            pick = min((c for c in found if d(c) <= GATE_M ** 2), key=d, default=None)
        if pick is None and self.at is not None and now - self._seen <= 1.0:
            # no person-sized group there (merged with a wall, or few returns close by): the returns at the last spot itself
            p = np.asarray(points, float).reshape(-1, 3)
            p = p[(p[:, 2] >= Z[0]) & (p[:, 2] <= Z[1]) & (np.hypot(p[:, 0], p[:, 1]) >= OWN_M)]
            p = p[np.hypot(p[:, 0] - self.at[0], p[:, 1] - self.at[1]) <= 0.3]
            if len(p) >= 4:
                self.at, self._near = (float(p[:, 0].mean()), float(p[:, 1].mean())), now
                return self.at
        if pick is not None:
            self.at, self._seen = (pick[0], pick[1]), now
        return self.at
