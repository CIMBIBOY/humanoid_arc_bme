"""SIM ONLY: the pick-test variant of a worldgen house scene (default: wg0.2.0-house3-003404), the scene of the showcase take.

    python3 scripts/isaac/make_pick_variant.py --src $ARC_DATA_DIR/datasets/worldgen/scenes/wg0.2.0-house3-003404 --out <same folder>-pt

Same house, same furniture. The changes, named in the take's "targets" step:
  - the robot's first spawn pose is moved to (2.1, 1.1) in the first room (the get-up then ends within reach of the desk);
  - the take object (--object mug|bottle|bowl, default mug) is put on the desk obj_007 at its east edge, 0.4 kg, the mug scaled 2x ("mug scaled 2x"):
    the stock YOLO does not report the plain 7 cm mug as a cup from the approach distance (conf < 0.35), the 2x one at about 0.8; the bottle on the
    cabinet is out of the camera's view from any stand;
  - the other clutter that sat on that desk (bowl obj_015, pot obj_017, can obj_018) is put on the floor of the east end of the first room: the black
    pot had been taken for the cup (the pick drove to the wrong object);
  - nothing else moves.
The object is still found by the real detector and grasped by the real pick path (plus the labelled SIM-ONLY grasp assist)."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

SPAWN_XY = (2.1, 1.1)
OBJECTS = {"bottle": "obj_016", "bowl": "obj_015", "mug": "obj_019"}                       # the take object: moved onto the desk, 0.4 kg
SCALES = {"mug": 2.0}                      # "mug scaled 2x": the stock YOLO scores the plain 7 cm mug under the 0.35 cup threshold, the 2x one at 0.8
BOTTLE_XY, BOTTLE_Z, BOTTLE_KG, DESK = (0.62, 1.95), 0.752, 0.4, "obj_007"
CLEARED = {"obj_015": (3.9, 0.45), "obj_017": (3.9, 0.95), "obj_018": (3.5, 0.45)}      # off the desk, onto the floor (the take object stays)


def make(src: Path, out: Path, obj: str = "bottle") -> None:
    BOTTLE = OBJECTS[obj]
    cleared = {k: v for k, v in CLEARED.items() if k != BOTTLE}
    out.mkdir(parents=True, exist_ok=True)
    for f in ("scene.json", "scene.usda"):
        shutil.copy2(src / f, out / f)
    sj = json.loads((out / "scene.json").read_text())
    sj["spawn_poses"][0]["floor_pose"][:2] = list(SPAWN_XY)
    sj["scene_id"] = sj["scene_id"] + "-pt"
    bottle = next(o for o in sj["objects"] if o["id"] == BOTTLE)
    bottle["pose"][:3] = [*BOTTLE_XY, BOTTLE_Z]
    bottle["support"], bottle["mass"] = DESK, BOTTLE_KG
    scale = SCALES.get(obj, 1.0)
    bottle["scale"] = scale
    bottle["aabb"] = [[v * scale for v in corner] for corner in bottle["aabb"]]
    for o in sj["objects"]:
        if o["id"] in cleared:
            o["pose"][:2] = list(cleared[o["id"]])
            o["pose"][2] = 0.0
            o["support"] = None
            o["room"] = "r0"
    (out / "scene.json").write_text(json.dumps(sj, indent=1))
    usd = (out / "scene.usda").read_text()
    for oid, (cx, cy) in cleared.items():
        a = usd.index(f'Xform "{oid}"')
        b = usd.index("def ", a + 20) if "def " in usd[a + 20:] else len(usd)
        blk = re.sub(r"double3 xformOp:translate = \([^)]*\)", f"double3 xformOp:translate = ({cx}, {cy}, 0.0)", usd[a:b], count=1)
        usd = usd[:a] + blk + usd[b:]
    a = usd.index(f'Xform "{BOTTLE}"')
    b = usd.index('def Xform "', a + 20) if 'def Xform "' in usd[a + 20:] else len(usd)      # the object's own block (its asset sits below)
    blk = re.sub(r"double3 xformOp:translate = \([^)]*\)", f"double3 xformOp:translate = ({BOTTLE_XY[0]}, {BOTTLE_XY[1]}, {BOTTLE_Z})", usd[a:b], count=1)
    if scale != 1.0:
        blk = blk.replace('uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
                          f'float3 xformOp:scale = ({scale}, {scale}, {scale})\n            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]', 1)
    blk = re.sub(r"(float physics:mass = )[0-9.]+", rf"\g<1>{BOTTLE_KG}", blk, count=1)
    (out / "scene.usda").write_text(usd[:a] + blk + usd[b:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--object", choices=sorted(OBJECTS), default="mug", help="the take object put on the desk")
    a = ap.parse_args()
    make(a.src, a.out, a.object)
    print(a.out)
