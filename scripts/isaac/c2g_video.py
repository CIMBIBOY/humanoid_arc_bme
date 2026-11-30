"""Optional video recording for the click-to-go sim harness (NEW module; c2g_sim.py only calls it when --video is given).

Pure-python part (tested without Kit, tests/test_c2g_video.py): FramePacer, overlay_lines, follow_cam_pose, topdown_cam_pose, lookat_quat_wxyz.
Kit part (VideoRecorder): one extra USD camera + Replicator render product + "rgb" annotator per view, read at `fps` (default 10 Hz sim time),
frames get a text overlay (PIL) and are piped to ffmpeg (the imageio_ffmpeg binary that ships with Isaac's python) -> mp4; if no ffmpeg a gif
(PIL) is written. Nothing here touches physics: the camera prims are not collidable, nothing is read back into the robot.

Cost: one more render product renders on EVERY app render (Kit cannot cheaply switch a product off, see sensors.py), so the sim gets slower by
about one camera render per slice. Only create the recorder when --video is set. 640x360 / 10 fps keeps the frame work small.

Use from c2g_sim.py (4 lines, see /var/lib/sim-cache/work/notes_sim.md):
    ap.add_argument("--video", default="", help="directory: record follow + topdown mp4 there")                       # 1 (arg parsing)
    from c2g_video import VideoRecorder; vid = VideoRecorder(args.video, bench, views=("follow", "topdown")) if args.video else None   # 2 (after bench is built)
    if vid: bench.sim.every(0.02, lambda s: vid.tick(s.t, stage_cap=bench.ses.rt.obstacle_info.get("cap")))                          # 3 (next to the other bench.sim.every)
    if vid: print("VIDEO", vid.stop(), flush=True)                                                                                 # 4 (before C2G_DONE / app close)
(per trial: vid.start(name) at the start of trial() and vid.stop() at its end if one file per trial is wanted; otherwise one file per job.)
"""
from __future__ import annotations

import math
import os
import subprocess
import threading
from pathlib import Path


# ============================================================ pure python (no Kit, no numpy needed)
class FramePacer:
    """Decides on sim time which ticks become video frames: one per 1/fps of sim time, never two for the same instant, and it
    reports how many frames a long gap (a paused/slow sim) skipped so the video can duplicate or just count them."""

    def __init__(self, fps: float = 10.0):
        if fps <= 0:
            raise ValueError("fps must be > 0")
        self.dt = 1.0 / fps
        self.next_t: float | None = None
        self.taken = 0
        self.skipped = 0

    def due(self, t: float) -> bool:
        if self.next_t is None:
            self.next_t = t + self.dt
            self.taken += 1
            return True
        if t + 1e-9 < self.next_t:
            return False
        missed = int((t - self.next_t) / self.dt)
        self.skipped += missed
        self.next_t += (missed + 1) * self.dt
        self.taken += 1
        return True

    def reset(self) -> None:
        self.next_t = None


def _f(v, fmt: str, none: str = "--") -> str:
    return none if v is None or (isinstance(v, float) and not math.isfinite(v)) else format(v, fmt)


def overlay_lines(sim_t, cmd=None, stage_cap=None, tilt_deg=None, label: str = "", pos=None) -> list[str]:
    """The text burned into each frame. cmd = (vx, vy, wz) as commanded by the runtime; stage_cap in m/s (None = no cap)."""
    vx, vy, wz = (tuple(cmd) + (None, None, None))[:3] if cmd is not None else (None, None, None)
    out = []
    if label:
        out.append(str(label))
    out.append(f"t={_f(sim_t, '7.2f')} s (sim)")
    out.append(f"cmd vx={_f(vx, '+.2f')} wz={_f(wz, '+.2f')}" + (f" vy={_f(vy, '+.2f')}" if vy not in (None, 0.0) else ""))
    out.append(f"stage cap={_f(stage_cap, '.2f', 'none')} m/s")
    out.append(f"tilt={_f(tilt_deg, '.1f')} deg")
    if pos is not None:
        out.append(f"x={_f(pos[0], '.2f')} y={_f(pos[1], '.2f')}")
    return out


def lookat_quat_wxyz(eye, target, up=(0.0, 0.0, 1.0)):
    """Quaternion (w,x,y,z) of a USD camera (looks down its -Z, +Y up) at `eye` looking at `target`; world Z up by default."""
    f = [target[i] - eye[i] for i in range(3)]
    n = math.sqrt(sum(c * c for c in f)) or 1.0
    f = [c / n for c in f]
    s = [f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]]       # right = f x up
    n = math.sqrt(sum(c * c for c in s))
    if n < 1e-6:                                                  # looking straight along `up` (top-down): choose right = world +X rotated by nothing
        s, n = [1.0, 0.0, 0.0], 1.0
    s = [c / n for c in s]
    u = [s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]]               # true up = right x f
    # columns of the rotation: camera X = s, camera Y = u, camera Z = -f
    m = [[s[0], u[0], -f[0]], [s[1], u[1], -f[1]], [s[2], u[2], -f[2]]]
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        r = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * r, (m[2][1] - m[1][2]) / r, (m[0][2] - m[2][0]) / r, (m[1][0] - m[0][1]) / r
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        r = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        w, x, y, z = (m[2][1] - m[1][2]) / r, 0.25 * r, (m[0][1] + m[1][0]) / r, (m[0][2] + m[2][0]) / r
    elif m[1][1] > m[2][2]:
        r = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        w, x, y, z = (m[0][2] - m[2][0]) / r, (m[0][1] + m[1][0]) / r, 0.25 * r, (m[1][2] + m[2][1]) / r
    else:
        r = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        w, x, y, z = (m[1][0] - m[0][1]) / r, (m[0][2] + m[2][0]) / r, (m[1][2] + m[2][1]) / r, 0.25 * r
    q = (w, x, y, z)
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q)


def follow_cam_pose(pos, yaw, back: float = 1.6, up: float = 3.8, look_h: float = 0.9):
    """(eye, target) for the follow camera: `back` m behind the robot along its heading, `up` m above the floor, looking at the pelvis/torso."""
    x, y = pos[0], pos[1]
    return (x - back * math.cos(yaw), y - back * math.sin(yaw), up), (x, y, look_h)


def topdown_cam_pose(pos, yaw, height: float = 5.0):
    """(eye, target) of the top-down camera: above the robot, looking straight down (image up = robot heading is NOT forced: world-aligned, so the plan reads the same every frame)."""
    return (pos[0], pos[1], height), (pos[0], pos[1], 0.0)


CAM_RULES = {"follow": follow_cam_pose, "topdown": topdown_cam_pose}
CLIP_NEAR = {"follow": 2.4, "topdown": 2.8}      # follow: ~3.3 m from the robot, topdown: 5 m (house ceiling_z 2.55 m: the near plane removes everything above ~z 2.3 on the view axis)


# ============================================================ Kit part (imports are lazy; never imported by the unit test)
def _ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        import shutil
        return shutil.which("ffmpeg")


class _View:
    def __init__(self, name: str, size, fps: float):
        self.name, self.size, self.fps = name, size, fps
        self.prim = None
        self.annot = None
        self.proc: subprocess.Popen | None = None
        self.gif: list = []
        self.path: str | None = None
        self.frames = 0


class VideoRecorder:
    """start(name) / tick(sim_time, ...) / stop() -> list of file paths. Create after the Bench exists (needs the stage + Replicator)."""

    def __init__(self, out_dir: str, bench, views=("follow",), fps: float = 10.0, size=(640, 360), name: str = "c2g", gif_ok: bool = True, render_fn=None, gain: float = 1.0):
        self.gain = gain                                 # brightness multiplier (the cut-away house interior is dark: 2.5)
        self.render_fn = render_fn                       # called once per frame before the annotators are read (runs without a sensor rig never render on their own)
        self._lock = threading.RLock()
        self.dir, self.bench, self.fps, self.size, self.name, self.gif_ok = Path(out_dir), bench, fps, tuple(size), name, gif_ok
        self.dir.mkdir(parents=True, exist_ok=True)
        self.pacer = FramePacer(fps)
        self.views = [_View(v, self.size, fps) for v in views]
        self.on = False
        self.errors: list[str] = []
        self._ffmpeg = _ffmpeg_exe()
        self._label = ""
        self._built = False

    # ---- scene objects (USD camera + render product + rgb annotator), built once on the first start()
    def _build(self) -> None:
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom
        stage = omni.usd.get_context().get_stage()
        for v in self.views:
            path = f"/World/c2g_video_{v.name}"
            cam = UsdGeom.Camera.Define(stage, path)
            ap = 20.955
            cam.CreateHorizontalApertureAttr(ap)
            cam.CreateVerticalApertureAttr(ap * self.size[1] / self.size[0])
            cam.CreateFocalLengthAttr(14.0 if v.name == "follow" else 18.0)          # ~73 / ~60 deg horizontal fov
            cam.CreateClippingRangeAttr(Gf.Vec2f(CLIP_NEAR[v.name], 60.0))      # near plane = cut-away: the house ceiling (z 2.55) and wall tops are clipped, the robot is not
            xf = UsdGeom.Xformable(cam.GetPrim())
            xf.ClearXformOpOrder()
            v.t_op = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
            v.q_op = xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
            rp = rep.create.render_product(path, self.size)
            v.annot = rep.AnnotatorRegistry.get_annotator("rgb")
            v.annot.attach([rp])
            v.prim = path
        self._built = True

    def build(self) -> None:
        """Create cameras + render products. Call it ONCE from the thread that steps the simulator, before start() is used from any other thread."""
        with self._lock:
            if not self._built:
                self._build()

    def _place(self, v: _View, pos, yaw) -> None:
        from pxr import Gf
        eye, tgt = CAM_RULES[v.name](pos, yaw)
        v.t_op.Set(Gf.Vec3d(*eye))
        w, x, y, z = lookat_quat_wxyz(eye, tgt)
        v.q_op.Set(Gf.Quatd(w, x, y, z))

    def start(self, label: str = "") -> None:
        """Begin a file per view: <dir>/<name>[_<label>]_<view>.mp4 (a trial label such as 'C1_0'). Calling it while on stops the previous files first."""
        with self._lock:
            self._start(label)

    def _start(self, label: str) -> None:
        if self.on:
            self.stop()
        if not self._built:
            self._build()
        self._label = label
        self.pacer.reset()
        tag = f"{self.name}_{label}" if label else self.name
        for v in self.views:
            base = self.dir / f"{tag}_{v.name}"
            v.frames, v.gif = 0, []
            if self._ffmpeg:
                v.path = str(base) + ".mp4"
                v.proc = subprocess.Popen([self._ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.size[0]}x{self.size[1]}",
                                           "-r", str(self.fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", v.path],
                                          stdin=subprocess.PIPE)
            else:
                v.path, v.proc = str(base) + ".gif", None
        self.on = True

    def tick(self, sim_time: float, cmd=None, stage_cap=None, tilt_deg=None) -> None:
        """Call every physics callback (cheap: returns at once unless a frame is due). cmd/tilt default to the bench's own values."""
        if not self.on:
            return
        with self._lock:
            self._tick(sim_time, cmd, stage_cap, tilt_deg)

    def _tick(self, sim_time, cmd, stage_cap, tilt_deg) -> None:
        sk = self.pacer.skipped
        if not self.on or not self.pacer.due(sim_time):
            return
        dup = min(self.pacer.skipped - sk, 20)
        try:
            b = self.bench
            tr = b.truth()
            pos, yaw = tr["pos"], tr["yaw"]
            cmd = cmd if cmd is not None else tuple(b.ses.rt.last_cmd)
            tilt_deg = tilt_deg if tilt_deg is not None else tr["tilt_deg"]
            lines = overlay_lines(sim_time, cmd, stage_cap, tilt_deg, self._label, pos)
            for v in self.views:
                self._place(v, pos, yaw)                      # without render_fn the frame read below was rendered BEFORE this placement: one frame of lag at 10 fps is harmless
            if self.render_fn is not None:
                self.render_fn()
            for v in self.views:
                img = self._grab(v)
                if img is None:
                    continue
                img = self._burn(img, lines, v.name)
                v.frames += 1
                if v.proc is not None:
                    raw = img.tobytes()
                    for _ in range(1 + dup):                      # a slow outer step skipped frames: repeat this one so the video keeps real time
                        v.proc.stdin.write(raw)
                else:
                    v.gif.append(img.resize((self.size[0] // 2, self.size[1] // 2)))
        except Exception as e:  # noqa: BLE001 - a video problem must never stop a gate trial
            if len(self.errors) < 5:
                self.errors.append(f"{type(e).__name__}: {e}")

    def _grab(self, v: _View):
        from PIL import Image
        import numpy as np
        d = v.annot.get_data()
        if d is None or getattr(d, "size", 0) == 0:
            return None
        a = np.asarray(d).reshape(self.size[1], self.size[0], -1)[:, :, :3]
        if self.gain != 1.0:
            a = np.minimum(a.astype(np.float32) * self.gain, 255.0)
        a = a.astype(np.uint8)
        return Image.fromarray(a, "RGB")

    @staticmethod
    def _burn(img, lines, view):
        from PIL import ImageDraw
        dr = ImageDraw.Draw(img)
        h = 12 * len(lines) + 6
        dr.rectangle((0, 0, 230, h), fill=(0, 0, 0))
        for i, s in enumerate(lines):
            dr.text((4, 3 + 12 * i), s, fill=(255, 255, 255))
        return img

    def stop(self) -> list[str]:
        """Finish the files; returns the paths that got at least one frame. Safe to call twice."""
        with self._lock:
            return self._stop()

    def _stop(self) -> list[str]:
        out = []
        for v in self.views:
            if v.proc is not None:
                try:
                    v.proc.stdin.close()
                    v.proc.wait(timeout=60)
                except Exception as e:  # noqa: BLE001
                    self.errors.append(f"ffmpeg close: {e}")
                v.proc = None
            elif v.gif and self.gif_ok:
                v.gif[0].save(v.path, save_all=True, append_images=v.gif[1:], duration=int(1000 / self.fps), loop=0)
                v.gif = []
            if v.frames and v.path and os.path.exists(v.path):
                out.append(v.path)
            v.frames = 0
        self.on = False
        return out
