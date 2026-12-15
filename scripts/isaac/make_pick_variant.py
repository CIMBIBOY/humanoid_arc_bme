"""SIM ONLY: the pick-test variant of a worldgen house scene (default: wg0.2.0-house3-003404), the scene of the showcase take.

    python3 scripts/isaac/make_pick_variant.py --src $ARC_DATA_DIR/datasets/worldgen/scenes/wg0.2.0-house3-003404 --out <same folder>-pt

Same house, same furniture. Three changes, all named in the scene's own files and in the take's "targets" step:
  - the robot's first spawn pose is moved to (2.1, 1.1) in the first room (the get-up then ends within reach of the desk);
  - the mug obj_019 is scaled 1.25x ("mug scaled 1.25x": the stock YOLO scores the plain 7 cm mug below the robot's 0.35 cup threshold from the
    approach distance, the larger one passes) and put at the east edge of the desk obj_007, where the pick's standing point is free;
  - nothing else moves.
The object is still found by the real detector and grasped by the real pick path (plus the labelled SIM-ONLY grasp assist)."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

SPAWN_XY = (2.1, 1.1)
MUG, MUG_XY, MUG_SCALE = "obj_019", (0.62, 1.95), 1.25


def make(src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for f in ("scene.json", "scene.usda"):
        shutil.copy2(src / f, out / f)
    sj = json.loads((out / "scene.json").read_text())
    sj["spawn_poses"][0]["floor_pose"][:2] = list(SPAWN_XY)
    sj["scene_id"] = sj["scene_id"] + "-pt"
    mug = next(o for o in sj["objects"] if o["id"] == MUG)
    old_xy = (mug["pose"][0], mug["pose"][1], mug["pose"][2])
    mug["pose"][:2] = list(MUG_XY)
    mug["scale"] = MUG_SCALE
    mug["aabb"] = [[v * MUG_SCALE for v in corner] for corner in mug["aabb"]]
    (out / "scene.json").write_text(json.dumps(sj, indent=1))
    usd = (out / "scene.usda").read_text()
    start = usd.index(f'Xform "{MUG}"')
    end = usd.index("def ", start + 20) if "def " in usd[start + 20:] else len(usd)
    block = usd[start:end]
    new = re.sub(r"double3 xformOp:translate = \([^)]*\)", f"double3 xformOp:translate = ({MUG_XY[0]}, {MUG_XY[1]}, {old_xy[2]})", block, count=1)
    new = new.replace('uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
                      f'float3 xformOp:scale = ({MUG_SCALE}, {MUG_SCALE}, {MUG_SCALE})\n            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]', 1)
    assert new != block, "the mug's transform was not found in scene.usda"
    (out / "scene.usda").write_text(usd[:start] + new + usd[end:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    make(a.src, a.out)
    print(a.out)
