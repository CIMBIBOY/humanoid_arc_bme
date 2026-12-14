"""What the sim page shows of the obstacle stage ("safety gate") and of the points the guard flagged.

Pure functions over the runtime's objects, so they are testable without Kit. Read-only: nothing here changes a command.

stage_view(rt): the stage's last answer (distance, cap, scale, reason, direction, warning), its short-term memory per direction and the
distance source's own status (the footprint guard's `info`).
guard_view(rt, ses, pose): the points the guard sees, in WORLD centimetres for the page ([x, y, z, ...]): the thinned scan, the points
the reading used (the flagged ones), the own-body returns that were ignored, the obstacle cells (incl. remembered ones) and the guard's
corridor. The footprint guard supplies them (G1_SIM_GUARD=footprint); the default runner clearance has no point view, so the page gets the
runner's own occupied cells instead (what the planner avoids) and `source` says so.
"""

from __future__ import annotations

import math

import numpy as np


def _memory(stage) -> dict:
    out = {}
    mem = getattr(stage, "_mem", None)
    if isinstance(mem, dict):
        for d, m in list(mem.items()):
            try:
                out["fwd" if d >= 0 else "rear"] = round(max(0.0, float(m["d0"]) - float(m["travel"])), 3)
            except (KeyError, TypeError, ValueError):
                continue
    return out


def source_name(stage) -> str:
    src = getattr(stage, "distance", None)
    return getattr(src, "label", None) or type(src).__name__


def stage_view(rt) -> dict:
    """The safety gate as one JSON-able dict (values the page prints)."""
    info = dict(getattr(rt, "obstacle_info", None) or {})
    stage = getattr(rt, "obstacle", None)
    src = getattr(stage, "distance", None)
    guard = getattr(src, "guard", None)
    ginfo = dict(getattr(guard, "info", None) or {}) if guard is not None else {}
    clean = lambda v: None if isinstance(v, float) and not math.isfinite(v) else v  # noqa: E731 - JSON has no infinity
    return {"source": source_name(stage), "mode": getattr(stage, "mode", None), "has_points": hasattr(src, "view3d"),
            "distance": clean(info.get("distance")), "cap": clean(info.get("cap")), "scale": clean(info.get("scale")),
            "reason": info.get("reason"), "direction": info.get("direction"), "warning": info.get("warning"),
            "held": info.get("held"), "hard": info.get("hard"), "d_stop": info.get("d_stop"),
            "memory": _memory(stage), "guard": {k: clean(v) if not isinstance(v, (dict, list)) else None for k, v in ginfo.items()},
            "floor_plane": bool(getattr(getattr(guard, "cfg", None), "floor_plane", False)) if guard is not None else None}


def to_world(cm_xyz: list, pose, stride: int = 3) -> list:
    """Body-frame centimetres [x, y, z, ...] (ground referenced) -> world centimetres with the estimated pose."""
    if pose is None or not cm_xyz:
        return []
    a = np.asarray(cm_xyz, dtype=float).reshape(-1, stride)
    c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    x, y = pose["x"] * 100.0 + c * a[:, 0] - s * a[:, 1], pose["y"] * 100.0 + s * a[:, 0] + c * a[:, 1]
    z = a[:, 2] if stride >= 3 else np.zeros(len(a))
    return np.round(np.stack([x, y, z], axis=1)).astype(int).ravel().tolist()


def _flat(v) -> list:
    """view3d's lists: either flat ints or [[x, y, z], ...]."""
    a = np.asarray(v if v else [], dtype=float)
    return a.reshape(-1).tolist() if a.size else []


def runner_points(runner, max_points: int = 4000) -> dict | None:
    """The default (runner) clearance has no point view: rebuild one from what the runner's costmap was just fed. Body frame, centimetres.
    scan = the thinned cloud (gravity aligned, z = height above the floor); hits = the points inside an occupied costmap cell of the gate's
    corridor ahead (the ones that can stop the robot). Read-only, races with the control thread are tolerated (a bad frame is skipped)."""
    try:
        cm, c = runner.costmap, runner.cfg
        cloud = np.array(getattr(runner, "_cm_cloud", None), dtype=float, copy=True)
        if cloud.ndim != 2 or len(cloud) == 0:
            return None
        res = cm.cfg.resolution
        hw = runner.footprint_half_width() if c.costmap_corridor == "footprint" else c.corridor_half_width + cm.cfg.inflation_radius
        occ = cm.occupied()
        ix = np.floor((cloud[:, 0] - cm._cx[0]) / res + 0.5).astype(int)
        iy = np.floor((cloud[:, 1] - cm._cy[0]) / res + 0.5).astype(int)
        ok = (ix >= 0) & (ix < occ.shape[0]) & (iy >= 0) & (iy < occ.shape[1])
        in_occ = np.zeros(len(cloud), bool)
        in_occ[ok] = occ[ix[ok], iy[ok]]
        ahead = (cloud[:, 0] > 0.0) & (cloud[:, 0] <= c.max_range) & (np.abs(cloud[:, 1]) <= hw)
        hit = in_occ & ahead
        step = max(1, len(cloud) // max_points)
        cm_ = lambda a: np.round(a * 100.0).astype(int).ravel().tolist()  # noqa: E731
        return {"scan": cm_(cloud[::step]), "hits": cm_(cloud[hit][:max_points]), "half_width": float(hw), "max_range": float(c.max_range),
                "n_hits": int(hit.sum())}
    except Exception:  # noqa: BLE001
        return None


def guard_view(rt, runner_cells=None, pose=None, max_points: int = 8000, runner=None) -> dict:
    """The flagged points for the page. `runner_cells`: callable -> [(x, y), ...] world metres (the default source's fallback)."""
    stage = getattr(rt, "obstacle", None)
    src = getattr(stage, "distance", None)
    if src is not None and hasattr(src, "view3d"):
        try:
            v = src.view3d(max_points=max_points)
        except Exception as exc:  # noqa: BLE001 - a view that fails is reported, the robot is unaffected
            return {"available": False, "error": f"{type(exc).__name__}: {exc}"[:160]}
        zone = v.get("zone") or {}
        return {"available": True, "source": source_name(stage), "age_s": v.get("age_s"), "stale": v.get("stale"),
                "points": to_world(_flat(v.get("points")), pose), "hits": to_world(_flat((v.get("fwd") or {}).get("hits")), pose) +
                to_world(_flat((v.get("rear") or {}).get("hits")), pose), "own": to_world(_flat(v.get("ignored_near")), pose),
                "cells": to_world(_flat(v.get("cells")), pose), "fwd": (v.get("fwd") or {}).get("distance"),
                "rear": (v.get("rear") or {}).get("distance"), "zone": {k: zone.get(k) for k in ("half_width", "max_range", "z_min", "z_max")},
                "pose": pose}
    cells = []
    if runner_cells is not None:
        try:
            cells = [[round(x * 100), round(y * 100), 10] for x, y in runner_cells()[:4000]]
        except Exception as exc:  # noqa: BLE001
            return {"available": False, "error": f"{type(exc).__name__}: {exc}"[:160]}
    rp = runner_points(runner() if callable(runner) else runner) if runner is not None else None
    zone = {"half_width": rp["half_width"], "max_range": rp["max_range"]} if rp else {"half_width": 0.35, "max_range": 3.0}
    return {"available": bool(cells) or runner_cells is not None or rp is not None, "source": source_name(stage),
            "points": to_world(rp["scan"], pose) if rp else [], "hits": to_world(rp["hits"], pose) if rp else [], "own": [],
            "cells": [v for c in cells for v in c], "fwd": None, "rear": None, "zone": zone, "pose": pose,
            "note": "the runner's costmap view: scan = what the costmap was fed, hits = its points in occupied cells of the gate corridor (red); the lidar own-body mask is applied before"}
