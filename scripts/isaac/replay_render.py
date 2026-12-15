"""Offline renderer of a supervised session's demo video (Isaac python, NOT real time).

    standup/sim/py.sh scripts/isaac/replay_render.py --run $ARC_DATA_DIR/pipe_runs/NAME [--out $ARC_DATA_DIR/renders/replay_NAME.mp4]

The session (scripts/isaac/e2e.sh NAME --record X.mp4) logged, without rendering its main view: the robot's pose and joint positions at 100 Hz (physics
process), the movable objects and door angles at 50 Hz and the panel column at the sensor rate (UI process) into `$OUT/replay` (isaac/replay_log.py).
Here the same scene is loaded, the robot is posed KINEMATICALLY from the log (no controller, no deploy), and the main view is rendered on an exact grid
of simulation time (`--fps`, default 30): frame k at t0 + k / fps, the state interpolated between the logged rows (linear, slerp for orientations).
The camera, lights, white balance and overlay are the live recorder's own (isaac/recorder.py: OrbitCamera with the scene's view blockers, create_camera,
_grade, _draw); the panel column of each frame is the logged one stamped at or before the frame time (the last one is held). Output: one 1920x1080
H.264 MP4 and `<out>.json` with the run's numbers: seconds per frame, the robot's screen displacement per frame (px, from the camera maths) and the
eye's closest distance to a wall.

The camera / lighting flags of the live recorder are accepted (`--record-cam`, `--record-light`, `--record-orbit-deg-s`, ...). Not real time: a frame is one RTX render.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _p in filter(None, os.environ.get("HUMANOID_ARC_DDS_PATHS", "").split(os.pathsep)):
    sys.path.insert(0, _p)
from humanoid_arc_bme.isaac import recorder as REC  # noqa: E402  (stdlib only at import time)
from humanoid_arc_bme.isaac import scene as SC  # noqa: E402
from humanoid_arc_bme.isaac.app import make_app  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--run", required=True, help="the e2e.sh run folder (its replay/ folder holds the logs)")
ap.add_argument("--out", default=None, help="output MP4 (default $ARC_DATA_DIR/renders/replay_<run name>.mp4)")
ap.add_argument("--scene", default=None, help="scene folder (default: the one the session logged in replay/meta.json)")
ap.add_argument("--fps", type=int, default=30, help="video frames per second of SIMULATION time")
ap.add_argument("--t0", type=float, default=None, help="first frame's simulation time (default: the first logged panel / robot row)")
ap.add_argument("--t1", type=float, default=None, help="last frame's simulation time (default: the end of the robot log)")
ap.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (a test render)")
ap.add_argument("--no-panels", action="store_true", help="main view only (1280x1080 -> the size of --record-size)")
ap.add_argument("--sync", default="step", choices=("step", "update"), help="how a posed stage reaches the renderer: step = one physics step of the posed world (gravity off, "
                "zero velocities; known to work, the way remote.RemoteG1Sim shows the robot), update = write the physics transforms to the renderer without a step")
ap.add_argument("--warmup", type=int, default=24, help="renders at the first pose before frame 0 (shaders, textures, the first-frame exposure); discarded")
REC.add_args(ap)
args, _ = ap.parse_known_args()
app = make_app("replay_render", sync_render=True)


def project(eye, look, p, hfov_deg: float, w: int, h: int):
    """Pixel (u, v) of the world point `p` for the pinhole camera at `eye` looking at `look` (up = +Z), None behind the camera."""
    f = [look[i] - eye[i] for i in range(3)]
    n = math.sqrt(sum(c * c for c in f))
    f = [c / n for c in f]
    r = REC._norm(REC._cross(f, (0.0, 0.0, 1.0)))
    u = REC._cross(r, f)
    d = [p[i] - eye[i] for i in range(3)]
    zc = sum(d[i] * f[i] for i in range(3))
    if zc <= 1e-6:
        return None
    fx = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return (w / 2.0 + fx * sum(d[i] * r[i] for i in range(3)) / zc, h / 2.0 - fx * sum(d[i] * u[i] for i in range(3)) / zc)


def main() -> dict:
    import numpy as np
    from isaacsim.core.api import World

    from humanoid_arc_bme.isaac import replay as RP
    from humanoid_arc_bme.isaac import replay_log as RL
    from humanoid_arc_bme.isaac.rates import PHYSICS_HZ
    from humanoid_arc_bme.isaac.robot import SimG1
    from humanoid_arc_bme.robots.assets import G1_29DOF_USD

    run = Path(args.run)
    folder = run / RL.REPLAY_DIR
    meta = json.loads((folder / "meta.json").read_text())
    out = args.out or str(Path(os.environ.get("ARC_DATA_DIR", ".")) / "renders" / f"replay_{run.name}.mp4")
    robot_track = RL.Track.load(folder, "robot")
    try:
        scene_track = RL.Track.load(folder, "scene")
    except FileNotFoundError:
        scene_track = None
    panels = None
    if not args.no_panels and (folder / "panels.mp4").exists():
        panels = RL.PanelReader(folder, *meta["panel_size"])
    args.record_fps, args.record_panels = args.fps, panels is not None
    cfg = REC.config_from_args(args)
    cfg.warmup_frames = max(cfg.warmup_frames, args.warmup)
    t0 = max(float(robot_track.t[0]), args.t0 if args.t0 is not None else (panels.index.t[0] if panels else float(robot_track.t[0])))
    t1 = min(float(robot_track.t[-1]), args.t1 if args.t1 is not None else float(robot_track.t[-1]))
    grid = RL.frame_times(t0, t1, args.fps)
    if args.max_frames:
        grid = grid[:args.max_frames]

    world = World(physics_dt=1.0 / PHYSICS_HZ, rendering_dt=1.0 / args.fps, stage_units_in_meters=1.0)
    man = SC.load_scene(args.scene or meta["scene"])
    x, y, _ = SC.spawn_pose(man)
    robot = SimG1(str(G1_29DOF_USD), floor_pose=(x, y, 0.0))
    world.reset()
    robot.start()
    poser = RP.ScenePoser(man, robot, robot_track, scene_track)
    rec = REC.Recorder(out, cfg, status_cb=None, blockers=SC.view_blockers(man))
    rec.create_camera()
    rec.panels_cb = (lambda w, h: panels.frame_at(cur[0])) if panels else None
    cur = [float(grid[0])]

    def sync() -> None:
        if args.sync == "step":
            world.step(render=True)
        else:
            import omni.physx
            omni.physx.get_physx_interface().update_transformations(True, False, False, False)
            world.render()

    pos, quat = poser.pose(cur[0])
    rec._warm = cfg.warmup_frames                                      # shader / texture load: renders at the first pose, discarded
    for _ in range(cfg.warmup_frames * 3):                              # (the camera is posed from the first frame's view)
        if rec._warm == cfg.warmup_frames:
            rec._pose(rec.next_view(pos, quat, 1.0 / args.fps))
        rec._t_render = time.perf_counter()
        sync()
        rec.after_render(SimpleNamespace(t=cur[0]))
        if not rec._warm:
            break
    rec._warm = 0
    rec._t0 = rec._next = cur[0]
    rec._open_ffmpeg()
    dt_frame = 1.0 / args.fps
    uv, min_clear, wall0, step_s = [], math.inf, time.perf_counter(), []
    for k, t in enumerate(grid):
        a = time.perf_counter()
        cur[0] = float(t)
        pos, quat = poser.pose(t)
        eye, look = rec.next_view(pos, quat, dt_frame)
        rec._pose((eye, look))
        if rec.blockers:
            min_clear = min(min_clear, SC.clearance(rec.blockers, eye[0], eye[1]))
        uv.append(project(eye, look, pos, cfg.hfov_deg, cfg.width, cfg.height))
        rec._t_render = time.perf_counter()
        sync()
        rec.after_render(SimpleNamespace(t=float(t)))
        step_s.append(time.perf_counter() - a)
        if k % 100 == 0:
            print(f"REPLAY frame {k}/{len(grid)} t={t:.2f} {np.mean(step_s[-100:]):.3f} s/frame", flush=True)
    wall = time.perf_counter() - wall0
    st = rec.close()
    if panels:
        panels.close()
    u = np.array([p if p is not None else (np.nan, np.nan) for p in uv], float)
    d1 = np.linalg.norm(np.diff(u, axis=0), axis=1)
    d2 = np.linalg.norm(np.diff(u, 2, axis=0), axis=1)
    res = {"out": out, "frames": len(grid), "sim_s": round(float(grid[-1] - grid[0]), 2), "wall_s": round(wall, 1), "s_per_frame": round(wall / max(len(grid), 1), 3),
           "screen_px_per_frame": {"mean": round(float(np.nanmean(d1)), 2), "max": round(float(np.nanmax(d1)), 2), "p99": round(float(np.nanpercentile(d1, 99)), 2)},
           "screen_px_second_diff_max": round(float(np.nanmax(d2)), 2), "eye_min_clearance_m": round(min_clear, 3), "recorder": st,
           "panel_frames": 0 if panels is None else len(panels.index), "t0": float(grid[0]), "t1": float(grid[-1])}
    Path(out).with_suffix(".json").write_text(json.dumps(res, indent=1))
    return res


FAILED = False
try:
    print("REPLAY_DONE", json.dumps(main()), flush=True)
except Exception:
    import traceback
    print("REPLAY_TRACEBACK", traceback.format_exc(), flush=True)
    FAILED = True
finally:
    app.close()
if FAILED:
    sys.exit(1)
