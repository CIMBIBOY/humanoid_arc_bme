"""Build the global map for click-to-go in the sim (navmap M1): teleport the robot to ~30 stations of house3, 2 headings each (no walking), integrate the
inverted Mid-360 body-frame points + the D435 depth with the robot's own pose, save raw frames + map + report. Stand-in controller by default (the robot only
has to stand; teleports restart it cheaply).

    python.sh scripts/isaac/build_map_sim.py --scene <scene dir> --out <map dir> [--stations 30] [--headings 2]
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
ap.add_argument("--lidar-mount", default=os.environ.get("HUMANOID_ARC_LIDAR_MOUNT", "inverted"), choices=("inverted", "upright"))
ap.add_argument("--seed", type=int, default=0)
args, _ = ap.parse_known_args()
os.environ["HUMANOID_ARC_LIDAR_MOUNT"] = args.lidar_mount
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("build_map_sim", lidar=True)
FAILED = False
try:
    from humanoid_arc_bme.isaac.map_builder import build_map, scene_fallback_trav
    from humanoid_arc_bme.isaac.scenarios import Bench

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bench = Bench(args.scene, (out / "runlog").as_posix(), seed=args.seed, controller="standin", realtime=False)
    rep = build_map(bench, out, n_stations=args.stations, headings=args.headings, frames_per_heading=args.frames, mount=args.lidar_mount, log=lambda s: print(s, flush=True))
    scene_fallback_trav(bench.man, bench.obstacles).save(out / "scene_fallback.npz")
    print("MAP_DONE", json.dumps({k: rep[k] for k in ("frames", "wall_s", "summary")}, default=float), flush=True)
except Exception:
    print("MAP_TRACEBACK", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
