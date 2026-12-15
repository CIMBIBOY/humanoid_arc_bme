"""Does the D435 see the robot itself? Plain Python over Bench --record frames (frame_*.npz with d435_depth, d435_seg, d435_seg_labels).

    python3 scripts/isaac/selfview_check.py <record dir> [--max-depth 0.8]

Per frame: how many depth pixels nearer than --max-depth belong to which segmentation label (the robot's own links vs scene objects vs unlabelled).
Unlabelled near pixels are reported too (the robot may carry no semantic label). Prints a per-label summary over all frames.
"""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--max-depth", type=float, default=0.8)
a = ap.parse_args()
files = sorted(glob.glob(os.path.join(a.dir, "frame_*.npz")))
tot, per_frame = {}, []
for f in files:
    d = np.load(f, allow_pickle=True)
    if "d435_depth" not in d:
        continue
    dep = d["d435_depth"].astype(float)
    near = (dep > 0) & (dep < a.max_depth)
    labels = {}
    if "d435_seg_labels" in d:
        for s in d["d435_seg_labels"]:
            k, v = str(s).split("=", 1)
            labels[int(k)] = v
    row = {"t": float(d["t"]), "near_px": int(near.sum()), "min_depth": float(dep[dep > 0].min()) if (dep > 0).any() else None}
    if "d435_seg" in d:
        seg = d["d435_seg"]
        ids, cnt = np.unique(seg[near], return_counts=True)
        row["by_label"] = {labels.get(int(i), f"id{int(i)}"): int(c) for i, c in zip(ids, cnt)}
        for k, c in row["by_label"].items():
            tot[k] = tot.get(k, 0) + c
    per_frame.append(row)
print(json.dumps({"frames": len(per_frame), "near_depth_m": a.max_depth, "near_pixels_by_label_total": tot,
                  "frames_with_near_pixels": sum(r["near_px"] > 0 for r in per_frame)}, indent=1))
for r in per_frame[:: max(1, len(per_frame) // 25)]:
    print(r)
