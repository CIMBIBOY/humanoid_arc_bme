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
GATE_GROW_MPS, GATE_MAX_M, VEL_MAX = 1.2, 2.0, 1.5      # unseen: the search circle grows with the time, around where it should be now
RANGE_M = 4.0                                             # person-sized groups are looked for up to here (was 3.0)
STATIC_S, STATIC_RADIUS_M, STATIC_KEEP_S = 2.0, 0.35, 1.5   # a group that stays put this long, and is not the person, is a chair or a post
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
    p = p[(p[:, 2] >= Z[0]) & (p[:, 2] <= Z[1]) & (r >= OWN_M) & (r <= RANGE_M)]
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
        self._vel, self._static = (0.0, 0.0), []         # velocity of the person (robot frame); [[x, y, since, last]] of groups that stay put (world)

    def _is_static(self, wxy, now: float) -> bool:
        return any(now - s[3] <= STATIC_KEEP_S and now - s[2] >= STATIC_S and np.hypot(s[0] - wxy[0], s[1] - wxy[1]) <= STATIC_RADIUS_M
                   for s in self._static)

    def _note_static(self, now: float, others, picked_w) -> None:
        """Remember the groups that are not the person (world frame); drop the memory where the person stands."""
        keep = [s for s in self._static if now - s[3] <= STATIC_KEEP_S + 4.0]
        for w in others:
            for s in keep:
                if np.hypot(s[0] - w[0], s[1] - w[1]) <= STATIC_RADIUS_M:
                    if now - s[3] > STATIC_KEEP_S:
                        s[2] = now                           # gone for a while and back: counts from now
                    s[3] = now
                    break
            else:
                keep.append([w[0], w[1], now, now])
        if picked_w is not None:
            keep = [s for s in keep if np.hypot(s[0] - picked_w[0], s[1] - picked_w[1]) > STATIC_RADIUS_M]
        self._static = keep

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

    def update(self, now: float, points, side: int, yaw: float | None = None, pose=None):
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
        if pose is not None:                           # (x, y, yaw) of the robot in the map frame: groups that stay put are not the person
            c, s_ = np.cos(pose[2]), np.sin(pose[2])
            world = lambda g: (pose[0] + c * g[0] - s_ * g[1], pose[1] + s_ * g[0] + c * g[1])
            keep_found = [g for g in found if not self._is_static(world(g), now)]
        else:
            world, keep_found = None, found
        if self.at is None:
            box = (ACQUIRE_X, lambda y: ACQUIRE_Y[0] <= y * side <= ACQUIRE_Y[1]) if side else (FRONT_X, lambda y: abs(y) <= FRONT_Y)
            near = [c for c in keep_found if box[0][0] <= c[0] <= box[0][1] and box[1](c[1])]
            pick = min(near, key=lambda c: c[0] ** 2 + c[1] ** 2, default=None)
        else:
            unseen = max(0.0, now - self._seen)
            ahead = (self.at[0] + self._vel[0] * min(unseen, 1.0), self.at[1] + self._vel[1] * min(unseen, 1.0))
            gate = min(GATE_MAX_M, GATE_M + GATE_GROW_MPS * unseen)
            # near where the person was seen last OR where walking on would have taken them: one who stopped is found as well
            d = lambda c: min((c[0] - ahead[0]) ** 2 + (c[1] - ahead[1]) ** 2, (c[0] - self.at[0]) ** 2 + (c[1] - self.at[1]) ** 2)
            pick = min((c for c in keep_found if d(c) <= gate ** 2), key=d, default=None)
        if pick is None and self.at is not None and now - self._seen <= 1.0:
            # no person-sized group there (merged with a wall, or few returns close by): the returns at the last spot itself
            p = np.asarray(points, float).reshape(-1, 3)
            p = p[(p[:, 2] >= Z[0]) & (p[:, 2] <= Z[1]) & (np.hypot(p[:, 0], p[:, 1]) >= OWN_M)]
            p = p[np.hypot(p[:, 0] - self.at[0], p[:, 1] - self.at[1]) <= 0.3]
            if len(p) >= 4 and not (world is not None and self._is_static(world((float(p[:, 0].mean()), float(p[:, 1].mean()))), now)):
                self.at, self._near = (float(p[:, 0].mean()), float(p[:, 1].mean())), now
                return self.at
        if pick is not None:
            if self.at is not None and 0.0 < now - self._seen <= 1.0:
                k = 0.4                                   # the person's own velocity, smoothed, in the robot frame
                dt = now - self._seen
                v = ((pick[0] - self.at[0]) / dt, (pick[1] - self.at[1]) / dt)
                v = tuple(float(np.clip(x, -VEL_MAX, VEL_MAX)) for x in v)
                self._vel = (self._vel[0] + k * (v[0] - self._vel[0]), self._vel[1] + k * (v[1] - self._vel[1]))
            self.at, self._seen = (pick[0], pick[1]), now
        if world is not None:
            self._note_static(now, [world(g) for g in found if g is not pick], None if pick is None else world(pick))
        return self.at
