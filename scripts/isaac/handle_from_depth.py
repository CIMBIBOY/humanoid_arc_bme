"""Rendered depth (render_depth.py .npz) -> handle estimate JSON for door_plan.py --handle-json. Plain Python (numpy), no simulator.

    python3 scripts/isaac/handle_from_depth.py depth.npz handle.json [--noise] [--seed 0]

Runs onboard/perception/handle_detect.py exactly as the robot would: depth -> world points with the camera pose -> detect_handle. The region of
interest is a point 1 m straight ahead of the camera at handle height (what the robot knows: it is looking at a door), NOT the true handle.
--noise adds handle_detect.add_depth_noise (a stand-in noise model, not measured on a D435). The true centre saved by render_depth.py is only
used to print the error.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from humanoid_arc_bme.onboard.perception import handle_detect as HD  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("out")
ap.add_argument("--noise", action="store_true")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
d = np.load(a.npz)
depth = d["depth"].astype(float)
if a.noise:
    depth = HD.add_depth_noise(depth, np.random.default_rng(a.seed))
pts = HD.depth_to_world(depth, float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"]), d["cam_R"], d["cam_pos"])
face = np.asarray(d["face"], float)
roi = np.asarray(d["cam_pos"], float) + face * 1.0
roi[2] = 1.0
h = HD.detect_handle(pts, roi, camera_pos=d["cam_pos"], seed=a.seed)
if h is None:
    print("HANDLE_NONE")
    sys.exit(2)
out = {"center": h.center.tolist(), "axis": h.axis.tolist(), "normal": h.plane_normal.tolist(), "kind": h.kind, "orientation": h.orientation,
       "length_m": h.length_m, "confidence": h.confidence, "source": a.npz, "noise": a.noise}
if "truth_center" in d:
    out["err_vs_truth_cm"] = round(float(np.linalg.norm(h.center - d["truth_center"])) * 100, 2)
Path(a.out).write_text(json.dumps(out, indent=1))
print("HANDLE", json.dumps(out))
