"""Adapter from implementer A's `Planner(trav)` (INTERFACES.md) to the shape the GoalService and nav_api use (implementer B).

GoalService wants: plan(start_xy, goal_xyz, dynamic_cells, profile) -> ok/reason/code/path (INCLUDING start)/length_m/unseen_frac,
turn_clear(x, y, r) -> (bool, why), map_status(), layers(). Hold one adapter per process; `set_trav` swaps the map (caller checks idle first).
Assumption (unverified until A's planner.py lands): `Planner(trav, cfg)` signature and `PlanResult` fields exactly as in INTERFACES.md.
The service's `profile` (min leg 0.5 SONIC / 0.2 WBC) is not forwarded: A's cfg.min_leg_m is fixed per Planner. Request for A: accept it.
"""

from __future__ import annotations

import math
from types import SimpleNamespace as NS

import numpy as np


class MapPlanner:
    def __init__(self, planner_cls=None, cfg=None, name: str = "") -> None:
        self._planner_cls, self._cfg = planner_cls, cfg
        self.trav, self.planner, self.name = None, None, name

    def set_trav(self, trav, name: str = "") -> None:
        if self._planner_cls is None:
            from humanoid_arc_bme.navmap.planner import Planner   # lazy: A's module
            self._planner_cls = Planner
        planner = self._planner_cls(trav, self._cfg) if self._cfg is not None else self._planner_cls(trav)
        self.trav, self.planner, self.name = trav, planner, name or getattr(trav, "meta", {}).get("name", "")

    def map_status(self) -> dict:
        if self.trav is None:
            return {"loaded": False}
        meta = dict(getattr(self.trav, "meta", {}) or {})
        h, w = self.trav.cls.shape
        return {"loaded": True, "name": self.name, "map_id": meta.get("map_id"), "mount": meta.get("mount"), "source": meta.get("source", "sensors"),
                "size": [int(w), int(h)], "res": float(self.trav.res), "origin": [float(self.trav.origin_x), float(self.trav.origin_y)]}

    def plan(self, start, goal, dynamic_cells=(), profile=None):
        pts = [(float(c[0]), float(c[1])) for c in dynamic_cells] or None
        r = self.planner.plan(tuple(start), tuple(goal), pts)
        if not r.ok:
            return NS(ok=False, reason=r.reason, code=getattr(r, "code", ""), path=[], length_m=0.0, unseen_frac=0.0)
        path = [tuple(start), *[tuple(p) for p in r.waypoints]]
        length = float(r.length_m) if getattr(r, "length_m", None) else sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        unseen = float(getattr(r, "carved_fraction", 0.0) or 0.0)
        return NS(ok=True, reason="", code=getattr(r, "code", "ok"), path=path, length_m=length, unseen_frac=unseen, relaxations=[],
                  narrow=list(getattr(r, "narrow", [])))

    def segment_free(self, p, q):
        return bool(self.planner.segment_free(p, q))

    def turn_clear(self, x, y, radius_m):
        ok, clearance = self.planner.turn_ok(x, y, radius_m)
        return bool(ok), ("" if ok else f"only {clearance:.2f} m clear of the map's obstacles")

    def layers(self) -> dict:
        t = self.trav
        names = getattr(__import__("humanoid_arc_bme.navmap.trav", fromlist=["CLASS_NAMES"]), "CLASS_NAMES", None)
        if isinstance(names, dict):
            legend = {int(k): str(v).lower() for k, v in names.items()}
        elif names is not None:
            legend = {i: str(v).lower() for i, v in enumerate(names)}
        else:
            legend = {0: "unknown", 1: "floor", 2: "obstacle", 3: "carved", 4: "ramp", 5: "step", 6: "stair", 7: "drop", 8: "raised", 9: "steep"}
        return {"origin": (t.origin_x, t.origin_y), "res": t.res, "cls": np.asarray(t.cls), "floor_z": np.asarray(t.floor_z), "legend": legend}
