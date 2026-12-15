"""A* route on the 2D grid of the accumulated lidar voxel map (runtime/mapview.py) for click-to-go. numpy + heapq.

A goal with no route through mapped space, but maybe one through unseen space, gets a PARTIAL route through mapped space only: to the EDGE of the mapped area from which the way
onward looks shortest (path to the edge + straight line on to the goal), extended as the map grows (path_follow.maintain).

Blocked: a cell within `inflate_m` of an occupied cell (voxels z_min..z_max above the floor), or never seen by the map (except within
`blind_m` of the robot). NOT detected: drop-offs, glass, objects lower than about 0.2 m. Returns waypoints in the odom frame, or raises ValueError with a reason the operator can read.
The route is a plan from the map NOW: the obstacle stage still stops the robot for anything that appears later.
"""

from __future__ import annotations

import heapq
import logging
import math
import os
import time

import numpy as np

log = logging.getLogger(__name__)


def _grow(mask: np.ndarray, radius_cells: float) -> np.ndarray:
    k = int(math.floor(radius_cells + 1e-9))
    out = np.zeros_like(mask)
    n, m = mask.shape
    for dx in range(-k, k + 1):
        for dy in range(-k, k + 1):
            if dx * dx + dy * dy <= radius_cells * radius_cells + 1e-9:
                out[max(0, dx):n + min(0, dx), max(0, dy):m + min(0, dy)] |= mask[max(0, -dx):n + min(0, -dx), max(0, -dy):m + min(0, -dy)]
    return out


def floor_height(z: np.ndarray, near: np.ndarray, voxel: float) -> float:
    """The voxel layer holding most voxels among the lowest ones near the robot. A floor lying on a layer boundary fills two layers;
    taking the fuller one keeps the other within one layer, below the obstacle threshold."""
    zz = z[near] if near.sum() >= 50 else z
    low = zz[zz <= np.percentile(zz, 5) + 2.5 * voxel]
    layers, n = np.unique(np.round(low / voxel * 2).astype(np.int64), return_counts=True)
    # (2026-12-14: the floor sits ON a boundary; "the fuller layer" swapped every few scans and the obstacle band jumped with it)
    best = int(np.argmax(n))
    above = np.count_nonzero(np.round(zz / voxel * 2) == layers[best] + 2)         # (counted over all points: `low` may cut it off)
    return float((layers[best] + (2 if above >= 0.5 * n[best] else 0)) * voxel / 2)


def supported(idx: np.ndarray, band: np.ndarray) -> np.ndarray:
    """`band` without its lone voxels: one counts only when another obstacle voxel touches it (26 neighbours). Lone returns came and
    went and painted the costmap red (robot, 2026-12-14). A single thin return is left to the depth guard."""
    at = np.flatnonzero(band)
    if len(at) == 0:
        return band
    v = idx[at, :3].astype(np.int64) + (1 << 20)
    key = lambda a: (a[:, 0] << 42) | (a[:, 1] << 21) | a[:, 2]
    keys = np.sort(key(v))
    has = np.zeros(len(v), dtype=bool)
    for d in np.ndindex(3, 3, 3):
        if d == (1, 1, 1):
            continue
        k = key(v + (np.array(d) - 1))
        has |= keys[np.minimum(np.searchsorted(keys, k), len(keys) - 1)] == k
    out = np.zeros_like(band)
    out[at[has]] = True
    return out


def grid_from_voxels(idx: np.ndarray, voxel: float, start, goal, stamps=None, now=None, recent_s: float = float("inf"), z_min: float = 0.15,
                     z_max: float = 1.30, margin_m: float = 3.0, pits: bool = False):
    """(occupied, known, origin cell) of a window holding start and goal. With stamps, only voxels seen in the last `recent_s`
    are obstacles; the default keeps every voxel (a wall hidden for a while must not become free): clear the map after people walked by."""
    lo = np.floor((np.minimum(start, goal) - margin_m) / voxel).astype(np.int64)
    hi = np.floor((np.maximum(start, goal) + margin_m) / voxel).astype(np.int64)
    shape = tuple((hi - lo + 1).tolist())
    ij = idx[:, :2].astype(np.int64) - lo
    inside = np.all((ij >= 0) & (ij < shape), axis=1)
    if inside.sum() < 50:
        raise ValueError("the map around the robot and the goal is empty")
    ij, z = ij[inside], (idx[inside, 2] + 0.5) * voxel
    near = np.hypot(*(ij - (np.floor(np.asarray(start) / voxel) - lo)).T) * voxel <= 3.0
    floor = floor_height(z, near, voxel)
    occ = np.zeros(shape, dtype=bool)
    seen = np.zeros(shape, dtype=bool)
    ground = np.abs(z - floor) < z_min
    seen[ij[ground, 0], ij[ground, 1]] = True
    band = supported(idx[inside], (z - floor >= z_min) & (z - floor <= z_max))
    if stamps is not None:
        band &= now - np.asarray(stamps)[inside] <= recent_s
    occ[ij[band, 0], ij[band, 1]] = True
    # gaps up to about 0.5 m between returns are floor; the boundary of what was seen does not move outwards
    r = 0.25 / voxel
    known = ~_grow(~_grow(seen | occ, r), r)
    below = np.zeros(shape, dtype=bool)                  # returns under the floor (a pit, a step down): never bridged over
    low = z - floor <= -z_min
    below[ij[low, 0], ij[low, 1]] = True
    known &= ~below | seen
    return (occ, known, lo, below & ~seen) if pits else (occ, known, lo)


def _mark(occ: np.ndarray, lo, voxel: float, extra_xy) -> None:
    """Obstacles the guard reported that the map does not hold."""
    if extra_xy is None or len(extra_xy) == 0:
        return
    e = (np.floor(np.asarray(extra_xy, float) / voxel) - lo).astype(np.int64)
    e = e[np.all((e >= 0) & (e < occ.shape), axis=1)]
    occ[e[:, 0], e[:, 1]] = True


def fallback_inflate_m() -> float:
    """The padding where nothing fits at the preferred width (a door). 0.30 m; G1_PLAN_DOOR=1 (2026-12-15, user request, simulation only so far)
    makes it 0.28 m: at the map's 0.10 m voxel a 0.30 m padding (3 cells) passes a gap from 0.75 m, 0.28 m (2 cells + diagonal) from 0.50 m, nothing in between (tests/onboard/test_door_padding.py)."""
    return DOOR_INFLATE_M if os.environ.get("G1_PLAN_DOOR") == "1" else 0.30


def route_clear_m() -> float:
    """A route is dropped when the map has an obstacle this close to it. 0.25 m; G1_PLAN_DOOR=1: 0.20 m, so the route is not thrown away in a door frame."""
    return DOOR_ROUTE_CLEAR_M if os.environ.get("G1_PLAN_DOOR") == "1" else 0.25


DOOR_INFLATE_M, DOOR_ROUTE_CLEAR_M = 0.28, 0.20


def route_clear(idx: np.ndarray, voxel: float, path, stamps=None, now=None, extra_xy=None, clear_m: float | None = None) -> bool:
    """False when the map NOW holds an obstacle within clear_m of the remaining route. path[0] is the robot: the first 0.3 m are not
    judged (standing close to something must not condemn every route that leads away from it)."""
    pts = np.asarray(path, float)
    if len(pts) < 2:
        return True
    dense = np.vstack([a + (b - a) * np.linspace(0, 1, int(np.linalg.norm(b - a) / (voxel / 2)) + 2)[:, None]
                       for a, b in zip(pts[:-1], pts[1:])])
    try:
        occ, _known, lo = grid_from_voxels(idx, voxel, dense.min(axis=0), dense.max(axis=0), stamps, now, margin_m=1.0)
    except ValueError:
        return True
    _mark(occ, lo, voxel, extra_xy)
    dense = dense[np.linalg.norm(dense - pts[0], axis=1) > 0.3]
    c = (np.floor(dense / voxel) - lo).astype(np.int64)
    return not _grow(occ, (route_clear_m() if clear_m is None else clear_m) / voxel)[c[:, 0], c[:, 1]].any()


class Points(list):
    """A route; `partial` = it ends short of the goal, at an edge of the mapped area."""
    partial = False


def _onward(occ: np.ndarray, g: tuple, f: int = 2) -> np.ndarray:
    """Distance (in cells) from every cell to g AROUND the known obstacles, unseen space counted as free. On an f-times coarser grid."""
    n, m = occ.shape
    small = occ[:n // f * f, :m // f * f].reshape(n // f, f, m // f, f).any(axis=(1, 3))
    h, w = small.shape
    walls = small.ravel().tolist()
    dist = [math.inf] * (h * w)
    start = min(g[0] // f, h - 1) * w + min(g[1] // f, w - 1)
    dist[start] = 0.0
    q = [(0.0, start)]
    steps = [(dx, dy, dx * w + dy, math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    while q:
        d, c = heapq.heappop(q)
        if d > dist[c]:
            continue
        x, y = divmod(c, w)
        for dx, dy, off, step in steps:
            if 0 <= x + dx < h and 0 <= y + dy < w and not walls[c + off] and d + step < dist[c + off]:
                dist[c + off] = d + step
                heapq.heappush(q, (d + step, c + off))
    out = np.array(dist).reshape(h, w).repeat(f, axis=0).repeat(f, axis=1) * f
    return np.pad(out, ((0, n - out.shape[0]), (0, m - out.shape[1])), mode="edge")


PREFER_COST, PREFER_WIDTH_M = 1.5, 0.3
CLOSER_BY_M = 0.3                  # closest_ok: the route must end at least this much nearer the goal than the robot stands
WALKED_M = 0.3                    # floor within this of where the robot has been is known floor
NEAR_UNSEEN_M = 1.0                # unseen floor this near the robot is passable (the lidar's blind area)
NEAR_GOAL_M = 0.6                  # how far from an accepted goal a replan may end when the goal itself is too close to something


def _astar(blocked: np.ndarray, cost: np.ndarray, s: tuple, g: tuple, edge: np.ndarray | None = None, onward: np.ndarray | None = None, min_cells: float = 10.0,
           max_expand: int = 200000) -> tuple:
    """(cells to g, True); else (cells to the best reached `edge` cell, False), or (None, False) when there is none."""
    n, m = blocked.shape
    best = {s: 0.0}
    parent = {}
    q = [(0.0, s)]
    steps = [(dx, dy, math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    done = set()
    near, near_d = None, math.inf

    def back(c):
        path = [c]
        while path[-1] in parent:
            path.append(parent[path[-1]])
        return path[::-1]
    while q and len(done) < max_expand:
        _, c = heapq.heappop(q)
        if c in done:
            continue
        if c == g:
            return back(c), True
        done.add(c)
        if edge is not None and edge[c] and math.hypot(c[0] - s[0], c[1] - s[1]) >= min_cells:
            score = best[c] + (onward[c] if onward is not None else math.hypot(c[0] - g[0], c[1] - g[1]))
            if score < near_d:
                near, near_d = c, score
        for dx, dy, d in steps:
            x, y = c[0] + dx, c[1] + dy
            if not (0 <= x < n and 0 <= y < m) or blocked[x, y]:
                continue
            nd = best[c] + d * cost[x, y]
            if nd < best.get((x, y), math.inf):
                best[(x, y)], parent[(x, y)] = nd, c
                heapq.heappush(q, (nd + math.hypot(x - g[0], y - g[1]), (x, y)))
    return (None if near is None else back(near)), False


def _clear_line(blocked, cost, a, b) -> bool:
    """A straight shortcut is allowed only over free, known cells. (One array operation: many small ones held the GIL for 0.17 s.)"""
    t = np.linspace(0.0, 1.0, int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2) + 1)
    x = np.round(a[0] + (b[0] - a[0]) * t).astype(np.int64)
    y = np.round(a[1] + (b[1] - a[1]) * t).astype(np.int64)
    return not blocked[x, y].any()


def _blind_patch(known: np.ndarray, at: tuple, radius_cells: float) -> np.ndarray:
    """The unseen patch the robot standing at `at` is IN (the lidar's blind disc), out to radius_cells. A gap elsewhere, with seen floor
    between it and the robot, is not part of it."""
    out = np.zeros_like(known)
    r = int(math.ceil(radius_cells))
    x0, y0 = max(0, at[0] - r), max(0, at[1] - r)
    sub = ~known[x0:at[0] + r + 1, y0:at[1] + r + 1]
    xx, yy = np.ogrid[:sub.shape[0], :sub.shape[1]]
    d = np.hypot(xx - (at[0] - x0), yy - (at[1] - y0))
    sub = sub & (d <= radius_cells)
    if sub[d <= 4.0].sum() <= 0.6 * (d <= 4.0).sum():       # the feet are mostly on SEEN floor: no exemption (e.g. standing at a lip)
        return out
    patch = sub & (d <= 1.0)
    while True:
        more = _grow(patch, 1.5) & sub
        if (more == patch).all():
            break
        patch = more
    out[x0:x0 + sub.shape[0], y0:y0 + sub.shape[1]] = patch
    return out


def _plan(idx: np.ndarray, voxel: float, start, goal, inflate_m: float | None = None, max_goal_m: float = 30.0, stamps=None, now=None,
         extra_xy=None, blind_m: float = 1.2, partial: bool = False, origin=None, edge_m: float = 0.45,
          prefer=None, closest: bool = False, walked=None) -> list:
    """[(x, y), ...] from start to goal (odom metres)."""
    if inflate_m is None:
        inflate_m = fallback_inflate_m()
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    dist = float(np.linalg.norm(goal - start))
    if dist < 0.3:
        raise ValueError("the goal is closer than 0.3 m")
    if dist > max_goal_m:
        raise ValueError(f"the goal is farther than {max_goal_m:.0f} m")
    # a part route may have to go round something: look further to the sides
    occ, known, lo, pit = grid_from_voxels(idx, voxel, start, goal, stamps, now, margin_m=6.0 if partial else 3.0, pits=True)
    if walked is not None and len(walked):
        # Floor the robot has walked over is floor, even where the lidar never saw it (its blind area at the feet): 2026-12-15 the planner
        # looped away from the goal round a patch the robot had just crossed. Never over an obstacle cell.
        w = np.floor(np.asarray(walked, float).reshape(-1, 2) / voxel).astype(np.int64) - lo
        r = int(math.ceil(WALKED_M / voxel))
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if math.hypot(dx, dy) * voxel <= WALKED_M:
                    c = w + (dx, dy)
                    ok = (c[:, 0] >= 0) & (c[:, 0] < known.shape[0]) & (c[:, 1] >= 0) & (c[:, 1] < known.shape[1])
                    c = c[ok]
                    known[c[:, 0], c[:, 1]] = True
    _mark(occ, lo, voxel, extra_xy)
    s = tuple((np.floor(start / voxel).astype(np.int64) - lo).tolist())
    g = tuple((np.floor(goal / voxel).astype(np.int64) - lo).tolist())
    blocked = _grow(occ, inflate_m / voxel)
    if not known[g] and not partial and not closest:
        raise ValueError("the map has never seen the goal")
    moved = False
    if blocked[g] and not closest:
        # A goal already accepted (a replan: origin is set) that turns out to have something beside it: walk as close as there is room
        # for, instead of standing and asking forever (robot, 2026-12-14). A NEW goal there is still refused.
        free = np.argwhere(~blocked & known) if origin is not None else np.zeros((0, 2), int)
        away = np.hypot(*(free - g).T) * voxel if len(free) else np.zeros(0)
        if not len(away) or away.min() > NEAR_GOAL_M:
            raise ValueError(f"the goal is within {inflate_m} m of an obstacle")
        g, moved = tuple(int(v) for v in free[int(np.argmin(away))]), True
    xx, yy = np.ogrid[:occ.shape[0], :occ.shape[1]]
    from_start = np.hypot(xx - s[0], yy - s[1]) * voxel
    # standing close to something: allow leaving, never closer than 0.25 m to it
    blocked &= ~((from_start <= inflate_m + 0.1) & ~_grow(occ, 0.25 / voxel))
    # Never over floor the map has not seen, and edge_m back from it (it may be a drop). Exception: the lidar is blind at the feet, so the
    # unseen patch the robot stands in is allowed (where the goal was SENT from; on later replans 0.5 m around the robot too).
    o = s if origin is None else tuple((np.floor(np.asarray(origin, float) / voxel) - lo).astype(np.int64).tolist())
    blind = _blind_patch(known, o, blind_m / voxel)
    if origin is not None:
        blind |= _blind_patch(known, s, 0.5 / voxel)
    blind &= ~pit
    # ... and any unseen floor CLOSE to the robot: the lidar cannot see the floor near its own feet, and standing just BESIDE that
    # patch (not in it) sealed the robot in: "no route" on open floor (robot, 2026-12-14). The depth guard watches this ground.
    # OFF unless G1_PLAN_NEAR_UNSEEN=1: a hole or a step down looks the same as the blind area, so this lets a route cross one.
    if os.environ.get("G1_PLAN_NEAR_UNSEEN") == "1":
        blind = blind | (~known & (from_start <= NEAR_UNSEEN_M))
    # the margin is measured from unseen floor OUTSIDE the blind patch; the patch itself is passable
    blocked |= _grow(~known & ~blind, edge_m / voxel)
    blocked &= ~(from_start <= 0.25) | _grow(occ, 0.25 / voxel)
    blocked[s] = False
    cost = np.ones(occ.shape)
    if prefer is not None and len(prefer) > 1:
        # a replan stays near the route being walked unless another is clearly shorter: it swapped sides and the robot turned back and
        # forth (robot, 2026-12-14). Cells away from the old route cost PREFER_COST.
        pts = np.asarray(prefer, float)
        dense = np.vstack([a + (b - a) * np.linspace(0.0, 1.0, int(np.linalg.norm(b - a) / (voxel / 2)) + 2)[:, None]
                           for a, b in zip(pts[:-1], pts[1:])])
        c = (np.floor(dense / voxel) - lo).astype(np.int64)
        c = c[np.all((c >= 0) & (c < occ.shape), axis=1)]
        old = np.zeros_like(occ)
        old[c[:, 0], c[:, 1]] = True
        cost[~_grow(old, PREFER_WIDTH_M / voxel)] = PREFER_COST
    edge = onward = None
    if partial:
        # a part route only when a way MAY exist through unseen space: known walls that seal the goal off still refuse it
        onward = _onward(_grow(occ, 0.2 / voxel), g)
        r = int(0.4 / voxel)
        way = np.isfinite(onward[max(0, s[0] - r):s[0] + r + 1, max(0, s[1] - r):s[1] + r + 1]).any()
    if partial and way:
        unseen = ~known & ~blind & ~_grow(occ, 0.4 / voxel)                # (the strip right behind a seen wall is not a way on)
        edge = known & ~blocked & _grow(unseen, (edge_m + 0.3) / voxel)    # ENDS on seen floor, never creeps on into the unseen
    if closest:
        # as near the goal as the floor seen and free allows: any reachable cell, the nearest to the goal wins (then the shortest way)
        xx, yy = np.ogrid[:occ.shape[0], :occ.shape[1]]
        away = np.hypot(xx - g[0], yy - g[1]) * voxel
        cells, _ = _astar(blocked, cost, s, (-1, -1), known & ~blocked, away * 100.0 / voxel, min_cells=0.3 / voxel)
        if cells is None or away[s] - away[cells[-1]] < CLOSER_BY_M:
            raise ValueError("no way any closer to the goal than here (something is in the way, or that floor is unseen)")
        complete, moved = True, True
    else:
        cells, complete = _astar(blocked, cost, s, g, edge, onward, min_cells=1.0 / voxel)
    if not complete:
        if cells is None:
            raise ValueError("no route to the goal in the map" if known[g] else "the map has not seen a way toward the goal yet")
    keep = [0]
    checks = 0
    while keep[-1] < len(cells) - 1:
        i = keep[-1]
        j = len(cells) - 1
        while j > i + 1 and not _clear_line(blocked, cost, cells[i], cells[j]):
            j -= 1
            checks += 1
            if checks % 20 == 0:
                time.sleep(0.001)                   # let the 50 Hz control loop run
        keep.append(j)
    pts = [((np.asarray(cells[k]) + lo + 0.5) * voxel).tolist() for k in keep]
    pts[0] = start.tolist()
    if complete and not moved:
        pts[-1] = goal.tolist()
    out = [pts[0]]
    for p in pts[1:]:
        if math.dist(p, out[-1]) > 0.15:
            out.append(p)
    if len(out) < 2:
        out.append(pts[-1])
    out[-1] = pts[-1]
    route = Points((float(x), float(y)) for x, y in out)
    route.partial = not complete
    return route


def plan(idx, voxel, start, goal, wide_m: float = None, closest_ok: bool = False, **kw) -> list:
    """A route that stays `wide_m` from obstacles; where none does (a door, a gap between boxes), _plan's own 0.35 m. closest_ok: where
    there is no route to the goal (or only one leading away), go as near to it as there is room for instead of refusing."""
    if closest_ok:
        try:
            route = plan(idx, voxel, start, goal, wide_m, **kw)
            if not route.partial or math.dist(route[-1], goal) <= math.dist(route[0], goal) - CLOSER_BY_M:
                return route
        except ValueError as refused:
            try:
                return _plan(idx, voxel, start, goal, **{**kw, "closest": True})
            except ValueError:
                raise refused from None
        try:
            return _plan(idx, voxel, start, goal, **{**kw, "closest": True})
        except ValueError:
            return route
    if wide_m is None:                  # more room first when the walking message is held (turns reach the robot later), then the usual
        widths = (0.55, 0.45) if os.environ.get("G1_MESSAGE_HOLD") == "1" else (0.35,)   # preferred; where nothing fits, _plan's own 0.30 (operator, 2026-12-14). Guard corridor: 0.25 each side
    else:
        widths = (wide_m,)
    for width in widths:
        try:
            route = _plan(idx, voxel, start, goal, **{**kw, "inflate_m": width})
            if not route.partial:
                return route
        except ValueError:
            pass
    return _plan(idx, voxel, start, goal, **kw)


def connect(nav, mapview, stage, min_walk_speed: float, clock) -> None:
    """Give the follower adapter its planner, route check and "what is stopping me" from the map and the obstacle stage."""
    def guard_points() -> list:
        """What the guard sees right now (depth camera included), so routes go round it before it stops the robot."""
        fn = getattr(getattr(stage, "distance", None), "obstacle_points", None)
        if fn is None or os.environ.get("G1_PLAN_GUARD") == "0":
            return []
        try:
            return list(fn())
        except Exception:  # noqa: BLE001 - planning goes on with the map alone
            return []

    walked: list = []

    def note_walk():
        fix = getattr(nav, "fix", None)
        if fix is not None and (not walked or math.hypot(fix[1] - walked[-1][0], fix[2] - walked[-1][1]) >= 0.15):
            walked.append((float(fix[1]), float(fix[2])))
            del walked[:-400]

    def planner(a, b, extra=(), origin=None, prefer=None):
        note_walk()
        gp = guard_points()
        try:
            return _planner(a, b, list(extra) + gp, origin, prefer)
        except ValueError as e:
            if not gp:
                raise
            # the guard's live cells may be what seals the plan (and the log does not keep them): try the map alone once
            log.warning("plan failed with %d guard cells (x %.2f..%.2f, y %.2f..%.2f): %s; retrying without them", len(gp),
                        min(p[0] for p in gp), max(p[0] for p in gp), min(p[1] for p in gp), max(p[1] for p in gp), e)
            return _planner(a, b, list(extra), origin, prefer)

    def _planner(a, b, extra, origin, prefer):
        # the 30 m limit is for the operator's goal; a replan may be a little farther than that from it
        kw = {"extra_xy": list(extra), "partial": True, "origin": origin, "max_goal_m": 30.0 if origin is None else 60.0, "walked": list(walked)}
        kw["closest_ok"] = os.environ.get("G1_PLAN_CLOSEST") != "0"      # operator: get as close as possible, do not refuse
        if prefer is not None:
            kw["prefer"] = list(prefer)
        if hasattr(mapview, "plan"):            # map_process.RemoteMapView: planned in its own process
            return mapview.plan(a, b, **kw)
        idx, stamps, _pose = mapview.arrays()
        return plan(idx, mapview.voxel, a, b, stamps=stamps, now=clock(), **kw)

    def clear(path, extra=()):
        extra = list(extra) + guard_points()
        if hasattr(mapview, "route_clear"):
            return mapview.route_clear(path, extra_xy=list(extra))
        idx, stamps, _pose = mapview.arrays()
        return route_clear(idx, mapview.voxel, path, stamps=stamps, now=clock(), extra_xy=extra)

    def blocked():
        note_walk()
        r = stage.last
        if r is None or r.direction != 1 or r.cap is None or r.distance is None or r.cap >= min_walk_speed:
            return None                         # a cap below the walking speed is a stop on this robot
        return float(r.distance)

    nav.planner, nav.route_clear, nav.blocked_fn = planner, clear, blocked
