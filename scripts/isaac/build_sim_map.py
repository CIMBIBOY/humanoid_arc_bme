"""Fresh SENSOR map of the CURRENT scene for sim_ui.py --nav-map (stop-and-scan, robot teleported, the robot's own lidar; door leaves are in it as
whatever the scene's doors are at build time). NEEDS Kit (about 6-9 min, about 14 GB): not for unit tests.

    python.sh scripts/isaac/build_sim_map.py --scene <scene dir> --out <nav_maps/NAME> [--door obj_000=1.57 ...] [--stations 30]
    python.sh scripts/isaac/sim_ui.py --scene <scene dir> --nav-map <nav_maps/NAME> ...

Door states: the scene's own (usda joint start positions; the manifest says open / closed / ajar). `--door ID=ANGLE_RAD` forces a door joint to
that angle before scanning (Bench.apply_door, kinematic). Stations avoid closed doors by the MANIFEST state, so only force a door to the state
the manifest names (or edit the manifest copy). Writes <out>/map, frames/, report.json and door_states.json; prints the number of occupied
cells around each door and whether the planner finds a route through each open door.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--stations", type=int, default=30)
ap.add_argument("--headings", type=int, default=2)
ap.add_argument("--frames", type=int, default=2, help="lidar frames per heading")
ap.add_argument("--door", action="append", default=[], help="ID=ANGLE_RAD, force a door joint before scanning (repeatable)")
ap.add_argument("--lidar-mount", default=os.environ.get("HUMANOID_ARC_LIDAR_MOUNT", "inverted"), choices=("inverted", "upright"))
ap.add_argument("--seed", type=int, default=0)
args, _ = ap.parse_known_args()
os.environ["HUMANOID_ARC_LIDAR_MOUNT"] = args.lidar_mount
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def door_report(man: dict, out: Path) -> dict:
    """Pure python (no Kit): occupied map cells in a 1 m box around each door centre, and a planner route across each open / ajar door."""
    from humanoid_arc_bme.navmap.adapter import MapPlanner

    mp = MapPlanner()
    mp.set_map_dir(out / "map")
    t, rep = mp.trav, {}
    for o in man["objects"]:
        if o["class"] != "door":
            continue
        cx, cy = o["pose"][0], o["pose"][1]
        n = o["door"]["swing_normal"]
        occ = int(sum(1 for dx in range(-10, 11) for dy in range(-10, 11)
                      if (lambda c: 0 <= c[1] < t.cls.shape[0] and 0 <= c[0] < t.cls.shape[1] and t.cls[c[1], c[0]] == 2)(t.world_to_cell(cx + dx * 0.05, cy + dy * 0.05))))
        r = {"state": o["door"]["state"], "occupied_cells_1m_box": occ}
        if o["door"]["state"] in ("open", "ajar"):
            ux, uy = (1.0, 0.0) if abs(n[0]) >= abs(n[1]) else (0.0, 1.0)        # across the wall = along the swing normal
            a, b = (cx - 1.5 * ux, cy - 1.5 * uy), (cx + 1.5 * ux, cy + 1.5 * uy)
            p = mp.plan(a, (b[0], b[1], 0.0))
            r["route_across"] = {"ok": bool(p.ok), "reason": p.reason, "length_m": round(float(p.length_m), 2)}
        rep[o["id"]] = r
    (out / "door_states.json").write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
        sys.path.insert(0, _p)
    from humanoid_arc_bme.isaac.app import make_app

    app = make_app("build_sim_map", lidar=True)
    FAILED = False
    try:
        from humanoid_arc_bme.isaac.map_builder import build_map
        from humanoid_arc_bme.isaac.scenarios import Bench

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        bench = Bench(args.scene, (out / "runlog").as_posix(), seed=args.seed, controller="standin", realtime=False)
        for spec in args.door:
            did, ang = spec.split("=")
            bench.apply_door(did, float(ang))
            print("DOOR forced", did, ang, flush=True)
        print("DOORS", {o["id"]: o["door"]["state"] for o in bench.man["objects"] if o["class"] == "door"}, flush=True)
        rep = build_map(bench, out, n_stations=args.stations, headings=args.headings, frames_per_heading=args.frames, mount=args.lidar_mount,
                        log=lambda s: print(s, flush=True))
        print("MAP_DONE", json.dumps({k: rep[k] for k in ("frames", "wall_s", "summary")}, default=float), flush=True)
        print("DOOR_REPORT", json.dumps(door_report(bench.man, out)), flush=True)
    except Exception:
        print("MAP_TRACEBACK", traceback.format_exc(), flush=True)
        FAILED = True
    finally:
        app.close()
    if FAILED:
        sys.exit(1)
