"""Depth image of the door from where the robot's head camera would be (scene only, no robot), saved for the handle detector.

    python.sh scripts/isaac/render_depth.py --scene <scene dir> --door obj_001 --dist 1.0 --out depth.npz [--lateral 0.0] [--door-deg 0]

The camera is the head_rgbd mount of config/sensor_mounts.yaml (pelvis + [0.07, 0, 0.50], 5 deg down, 424x240, 87 deg horizontal field of view),
for a robot whose pelvis stands `--dist` metres from the handle's approach point, facing the door. The file holds the depth (m, along the optical
axis), the intrinsics and the camera pose in the world (OpenCV convention: x right, y down, z forward). No noise is added here.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--door", default="obj_001")
ap.add_argument("--dist", type=float, default=1.0, help="pelvis distance from the handle's approach point (m)")
ap.add_argument("--lateral", type=float, default=0.0, help="pelvis offset to the side of the handle (m, + = robot's left)")
ap.add_argument("--door-deg", type=float, default=0.0)
ap.add_argument("--yaw-deg", type=float, default=0.0, help="extra heading error (deg)")
ap.add_argument("--grasp", default="grasp_0", help="which handle's approach zone the camera stands in (grasp_0 = pull side, grasp_1 = push side)")
ap.add_argument("--handle-dz", type=float, default=0.0, help="move the handles by this much in z (door_vary.py), to match a varied door_plan run")
ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("render_depth", lidar=False)


def main() -> dict:
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation
    from pxr import Gf, UsdGeom

    from humanoid_arc_bme.isaac import scene as SC
    from humanoid_arc_bme.isaac.rates import PHYSICS_HZ

    W, H, HFOV = 424, 240, 87.0
    world = World(physics_dt=1.0 / PHYSICS_HZ, rendering_dt=1.0 / PHYSICS_HZ, stage_units_in_meters=1.0)
    man = SC.load_scene(args.scene)
    obj = next(o for o in man["objects"] if o["id"] == args.door)
    aff = next(a for a in obj["affordances"] if a["name"] == args.grasp)
    zone = next(z for z in obj["approach_zones"] if z["affordance"] == args.grasp)
    applied = None
    if args.handle_dz:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import door_vary as DV
        applied = DV.apply_door_variation(omni.usd.get_context().get_stage(), f"/World/Scene{obj['prim_path'][len('/World'):]}/asset", {"handle_dz": args.handle_dz})
    yaw = float(zone["facing_yaw"]) + math.radians(args.yaw_deg)
    face = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    handle_pt = np.array(aff["pose_world"][:3], float)                   # camera placement only (where the robot would stand); the detector does not get it
    pelvis = handle_pt - face * args.dist + left * args.lateral
    pelvis[2] = 0.788
    pitch = math.radians(5.0)
    cam_pos = pelvis + face * 0.07 + np.array([0.0, 0.0, 0.50])
    fwd = math.cos(pitch) * face - math.sin(pitch) * np.array([0.0, 0.0, 1.0])
    stage = omni.usd.get_context().get_stage()
    cam = UsdGeom.Camera.Define(stage, "/World/DepthCam")
    ap_h = 20.955
    fx = (W / 2) / math.tan(math.radians(HFOV / 2))
    cam.CreateHorizontalApertureAttr(ap_h)
    cam.CreateVerticalApertureAttr(ap_h * H / W)
    cam.CreateFocalLengthAttr(fx * ap_h / W)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 20.0))
    xf = UsdGeom.Xformable(cam.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(Gf.Matrix4d(1.0).SetLookAt(Gf.Vec3d(*cam_pos), Gf.Vec3d(*(cam_pos + fwd)), Gf.Vec3d(0, 0, 1)).GetInverse())
    world.reset()
    darts = Articulation(prim_paths_expr=f"/World/Scene{obj['prim_path'][len('/World'):]}/asset", name="depth_door")
    darts.initialize()
    rp = rep.create.render_product(str(cam.GetPath()), (W, H))
    ann = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    ann.attach([rp])
    for _ in range(40):
        darts.set_joint_positions(np.array([[math.radians(args.door_deg)]]))
        darts.set_joint_velocities(np.zeros((1, 1)))
        world.step(render=True)
    d = ann.get_data()
    depth = np.asarray(d["data"] if isinstance(d, dict) else d, float).reshape(H, W)
    depth[~np.isfinite(depth)] = 0.0
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], 1)                                     # camera (x right, y down, z forward) to world
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, depth=depth, fx=fx, fy=fx, cx=W / 2, cy=H / 2, cam_pos=cam_pos, cam_R=R, pelvis=pelvis, face=face,
             truth_center=handle_pt + np.array([0.0, 0.0, args.handle_dz]))
    return {"out": args.out, "applied": applied, "valid_px": int((depth > 0).sum()), "min": float(depth[depth > 0].min()) if (depth > 0).any() else None}


FAILED = False
try:
    print("RENDER_DEPTH_DONE", main(), flush=True)
except Exception:
    print("RENDER_DEPTH_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
