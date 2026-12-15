"""Third-person video of a recorded door run (offline, so rendering never stalls the controller).

    python.sh scripts/isaac/render_replay.py --scene <scene dir> --npy run.npy --out run.mp4 [--eye x,y,z --look x,y,z] [--label "text"]

`run.npy` comes from door_reach.py / door_push.py `--record`: one row per 0.05 s, [t, pelvis xyz, pelvis quat wxyz, all joints..., door angle].
This script rebuilds the scene and the G1 (no controller, no gravity on the robot), poses the robot and the door from each row, renders a camera
that looks at the scene and pipes the frames to ffmpeg (H.264). The video shows what the physics run recorded; nothing is simulated here.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--npy", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--door", default="obj_001")
ap.add_argument("--eye", default="-0.5,1.1,1.7", help="camera position (world, m)")
ap.add_argument("--look", default="1.2,2.1,0.85", help="camera target (world, m)")
ap.add_argument("--size", default="960,540")
ap.add_argument("--fps", type=float, default=20.0)
ap.add_argument("--label", default="")
ap.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = all); --png-at writes a still instead")
ap.add_argument("--handle-dz", type=float, default=0.0, help="the varied run's handle height offset (door_plan JSON variation.handle_dz)")
ap.add_argument("--png-at", type=int, default=-1, help="write frame N as a png next to --out and stop (camera placement check)")
args, _ = ap.parse_known_args()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

app = make_app("render_replay", lidar=False)


def main() -> dict:
    import cv2
    import imageio_ffmpeg
    import numpy as np
    import omni.replicator.core as rep
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation
    from pxr import Gf, UsdGeom
    import omni.usd

    from humanoid_arc_bme.isaac import scene as SC
    from humanoid_arc_bme.isaac.rates import PHYSICS_HZ
    from humanoid_arc_bme.isaac.robot import SimG1
    from humanoid_arc_bme.robots.assets import G1_29DOF_USD

    W, H = (int(v) for v in args.size.split(","))
    rec = np.load(args.npy)
    world = World(physics_dt=1.0 / PHYSICS_HZ, rendering_dt=1.0 / PHYSICS_HZ, stage_units_in_meters=1.0)
    man = SC.load_scene(args.scene)
    robot = SimG1(str(G1_29DOF_USD), floor_pose=(0.0, 0.0, 0.0))
    stage = omni.usd.get_context().get_stage()
    if args.handle_dz:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import door_vary as DV
        o_ = next(o for o in man["objects"] if o["id"] == args.door)
        DV.apply_door_variation(stage, f"/World/Scene{o_['prim_path'][len('/World'):]}/asset", {"handle_dz": args.handle_dz})
    cam = UsdGeom.Camera.Define(stage, "/World/ReplayCam")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 60.0))
    cam.CreateFocalLengthAttr(14.0)
    eye = np.array([float(v) for v in args.eye.split(",")])
    look = np.array([float(v) for v in args.look.split(",")])
    m = Gf.Matrix4d(1.0).SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse()
    xf = UsdGeom.Xformable(cam.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(m)
    world.reset()
    robot.start()
    art = robot.art
    n = len(robot.dof_names)
    try:
        art.set_body_disable_gravities(np.ones((1, len(art.body_names)), dtype=bool))
    except Exception:  # noqa: BLE001
        pass
    obj = next(o for o in man["objects"] if o["id"] == args.door)
    darts = Articulation(prim_paths_expr=f"/World/Scene{obj['prim_path'][len('/World'):]}/asset", name="replay_door")
    darts.initialize()
    rp = rep.create.render_product(str(cam.GetPath()), (W, H))
    ann = rep.AnnotatorRegistry.get_annotator("rgb")
    ann.attach([rp])

    def pose(row):
        art.set_world_poses(row[1:4][None], row[4:8][None])
        art.set_velocities(np.zeros((1, 6)))
        art.set_joint_positions(row[8:8 + n][None])
        art.set_joint_velocities(np.zeros((1, n)))
        darts.set_joint_positions(np.array([[row[8 + n]]]))
        darts.set_joint_velocities(np.zeros((1, 1)))

    def grab():
        d = ann.get_data()
        a = np.asarray(d["data"] if isinstance(d, dict) else d)
        return None if a.size == 0 else a[:, :, :3].copy()

    for _ in range(30):                                                     # lights, textures, first frames
        pose(rec[0])
        world.step(render=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    proc = None
    if args.png_at < 0:
        proc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(args.fps),
                                 "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "fast", "-movflags", "+faststart", args.out], stdin=subprocess.PIPE)
    t0 = rec[0, 0]
    count = 0
    for i, row in enumerate(rec):
        if args.png_at >= 0 and i != args.png_at:
            continue
        pose(row)
        world.step(render=True)
        world.step(render=True)                                              # the annotator returns the previous frame; the second step makes it this one
        img = grab()
        if img is None:
            continue
        img = np.ascontiguousarray(img)
        cv2.rectangle(img, (0, 0), (W, 34), (20, 24, 30), -1)
        cv2.putText(img, f"{args.label}   t={row[0] - t0:5.1f}s   door {np.degrees(abs(row[8 + n])):5.1f} deg", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 238, 242), 1, cv2.LINE_AA)
        if args.png_at >= 0:
            cv2.imwrite(args.out, img[:, :, ::-1])
            return {"png": args.out}
        proc.stdin.write(img.tobytes())
        count += 1
        if args.max_frames and count >= args.max_frames:
            break
    proc.stdin.close()
    proc.wait()
    return {"frames": count, "out": args.out}


FAILED = False
try:
    print("RENDER_REPLAY_DONE", main(), flush=True)
except Exception:
    print("RENDER_REPLAY_TRACE", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
