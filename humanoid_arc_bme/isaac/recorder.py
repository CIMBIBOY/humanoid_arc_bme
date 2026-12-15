"""Demo-video recorder for the Isaac simulations: a third-person camera, rendered on a fixed frame schedule of SIMULATION time, piped
raw into ffmpeg (libx264, yuv420p) to one MP4. No frame files on disk.

    rec = recorder.attach(bench.sim, bench.robot, "out.mp4", RecorderConfig(), status_cb=lambda: "GETUP  grab")
    ...                                      # the loop steps the simulation as before: G1Sim.step() calls rec.due / before_render / after_render
    rec.close()

How it costs the simulation: the physics loop is untouched except at the frame times. A frame is due when the simulated time passes
n / fps; then (and only then) the recorder's render product is switched on for that one `world.step(render=True)`, its annotator is read,
the status text is drawn into the frame and the bytes go to a writer thread (a bounded queue; ffmpeg encodes in its own process). Between
frames the simulation steps with `render=False` exactly as without a recorder. So one frame costs one RTX render of the camera (measured
in `stats()`), nothing else. With the sensor rig (sim_ui) the rig renders on every slice anyway; the recorder's product is off in between.

Two cameras: "chase" follows the pelvis (smoothed position, a slowly turning azimuth behind-and-beside the robot's heading, above head height,
pulled in and swung around when the obstacle footprint is in the way) and "fixed" (an eye and a look-at point). The camera maths
(`ChaseCamera`, `look_at_quat`) and the ffmpeg command line (`ffmpeg_command`) are plain Python (unit-tested without Isaac); Isaac,
numpy and PIL are imported inside the methods that need them (Kit must load its own numpy first: import this module before or after
`make_app`, it does not matter).
"""

from __future__ import annotations

import argparse
import math
import queue
import subprocess
import threading
import time
from dataclasses import dataclass


@dataclass
class RecorderConfig:
    width: int = 1280
    height: int = 720
    fps: int = 30                          # frames per second of SIMULATION time
    camera: str = "chase"                  # "chase" | "fixed"
    distance: float = 3.0                  # chase: horizontal distance eye <-> robot (m)
    height_m: float = 2.1                  # chase: eye height above the floor (m): above head height of the standing G1
    side_deg: float = 35.0                 # chase: the eye sits this many degrees to the side of straight behind the robot
    look_dz: float = 0.25                  # chase: look at the smoothed pelvis + this height (m)
    follow_tau: float = 0.6                # chase: position time constant (s)
    turn_tau: float = 1.5                  # chase: azimuth time constant (s)
    min_distance: float = 1.3
    wall_margin: float = 0.35              # the eye keeps this far from any obstacle footprint (m)
    hfov_deg: float = 75.0
    fixed_eye: tuple = (0.0, -4.0, 2.2)
    fixed_look: tuple = (0.0, 0.0, 0.8)
    crf: int = 20
    preset: str = "veryfast"
    ffmpeg_threads: int = 3
    ffmpeg: str = "ffmpeg"
    overlay: bool = True
    sim_label: str = "SIMULATION"
    font: str | None = None                # TTF path for the overlay (default: DejaVu Sans Bold if found, else PIL's default)
    font_px: int = 26
    queue_frames: int = 12
    warmup_frames: int = 6                 # renders before the first recorded frame (shader / texture load, discarded)
    cam_path: str = "/World/RecCam"
    film_iso: float = 800.0                # RTX tonemapper film ISO (renderer-wide, default 100): the worldgen houses are lit for the sensors and look black at 100
    toggle_updates: bool = False           # switch the render product off between frames: it stalls Kit ~100 ms per switch (measured with the sensor rig) -> off


def add_args(ap: argparse.ArgumentParser) -> None:
    """The recorder's command-line flags for a script that has its own parser."""
    g = ap.add_argument_group("recorder")
    g.add_argument("--record", default=None, metavar="OUT.mp4", help="record a third-person video (1280x720, 30 fps of simulation time) to this MP4 through ffmpeg")
    g.add_argument("--record-cam", default="chase", choices=("chase", "fixed"))
    g.add_argument("--record-size", default="1280x720", help="WxH")
    g.add_argument("--record-fps", type=int, default=30)
    g.add_argument("--record-fixed", default=None, metavar="X,Y,Z,LX,LY,LZ", help="--record-cam fixed: eye and look-at point (world frame)")
    g.add_argument("--record-iso", type=float, default=None, help="RTX film ISO of the video (default 800; Kit's own 100 shows the worldgen houses black). Renderer-wide: also brightens the sensor cameras")
    g.add_argument("--record-distance", type=float, default=None, help="chase camera distance (m)")


def config_from_args(args) -> RecorderConfig:
    w, h = (int(v) for v in args.record_size.lower().split("x"))
    cfg = RecorderConfig(width=w - w % 2, height=h - h % 2, fps=args.record_fps, camera=args.record_cam)
    if args.record_fixed:
        v = [float(x) for x in args.record_fixed.split(",")]
        if len(v) != 6:
            raise SystemExit("--record-fixed needs X,Y,Z,LX,LY,LZ")
        cfg.fixed_eye, cfg.fixed_look = tuple(v[:3]), tuple(v[3:])
    if args.record_iso is not None:
        cfg.film_iso = args.record_iso
    if args.record_distance:
        cfg.distance = args.record_distance
    return cfg


# ---------------------------------------------------------------------------------------------------------- pure parts
def ffmpeg_command(out_path: str, width: int, height: int, fps: int, crf: int = 20, preset: str = "veryfast", threads: int = 3,
                   ffmpeg: str = "ffmpeg") -> list[str]:
    """ffmpeg reading raw rgb24 frames on stdin, writing H.264 yuv420p (plays everywhere) with the moov atom up front."""
    return [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-threads", str(threads), "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out_path)]


def _norm(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v) if n > 1e-12 else (0.0, 0.0, 0.0)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def look_at_quat(eye, target, up=(0.0, 0.0, 1.0)):
    """Orientation (w, x, y, z) of a USD camera at `eye` looking at `target`: the camera looks along its -Z, +Y is up in the image,
    so its x axis = forward x up, y = z x x, z = -forward (columns of the rotation matrix)."""
    f = _norm(tuple(t - e for t, e in zip(target, eye)))
    if f == (0.0, 0.0, 0.0):
        return (1.0, 0.0, 0.0, 0.0)
    r = _norm(_cross(f, up))
    if r == (0.0, 0.0, 0.0):                    # looking straight along the up axis: any right vector will do
        r = (1.0, 0.0, 0.0)
    u = _cross(r, f)
    z = (-f[0], -f[1], -f[2])
    m = ((r[0], u[0], z[0]), (r[1], u[1], z[1]), (r[2], u[2], z[2]))      # rows; columns are the camera axes
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = (0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        q = ((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        q = ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s)
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        q = ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s)
    return _norm(q)


def heading_of(quat, min_horizontal: float = 0.4):
    """Direction (hx, hy) of the body's forward axis on the floor from its quaternion (w, x, y, z); None when the robot lies (the axis points up or down)."""
    w, x, y, z = quat
    fx, fy = 1 - 2 * (y * y + z * z), 2 * (x * y + w * z)
    h = math.hypot(fx, fy)
    return None if h < min_horizontal else (fx / h, fy / h)


class ChaseCamera:
    """Smoothed follow camera. `update(dt, pos, heading, clearance)` -> (eye, look_at); call it once per VIDEO frame with dt = 1/fps.

    The focus point is the pelvis, low-passed (time constant follow_tau). The azimuth of the line focus -> eye is the robot's heading
    plus 180 deg plus side_deg, as an angle low-passed with turn_tau along the shorter arc; while the robot lies (heading None) it is
    held. `clearance(x, y)` (distance to the nearest obstacle, as isaac.scene.clearance over the scene's footprint list) keeps the eye
    wall_margin away from obstacles: the distance is shortened down to min_distance and, failing that, the other side / further angles
    are tried; the eye height stays."""

    def __init__(self, cfg: RecorderConfig):
        self.cfg = cfg
        self.focus = None
        self.az = None                          # unit vector (x, y): direction from the focus to the eye
        self.dist = cfg.distance

    def _eye(self, focus, az, dist):
        return (focus[0] + az[0] * dist, focus[1] + az[1] * dist, self.cfg.height_m)

    def _free(self, focus, az, clearance, dist):
        """Largest distance <= dist along `az` whose eye (and the stretch to it, 0.15 m steps) keeps the margin; 0 if even the start is blocked."""
        d = 0.0
        while d + 0.15 <= dist + 1e-9:
            if clearance(focus[0] + az[0] * (d + 0.15), focus[1] + az[1] * (d + 0.15)) < self.cfg.wall_margin:
                return d
            d += 0.15
        return dist

    def update(self, dt, pos, heading, clearance=None):
        c = self.cfg
        a_f = 1.0 - math.exp(-dt / c.follow_tau)
        a_t = 1.0 - math.exp(-dt / c.turn_tau)
        if self.focus is None:
            self.focus = tuple(float(v) for v in pos)
        else:
            self.focus = tuple(f + a_f * (float(p) - f) for f, p in zip(self.focus, pos))
        if heading is not None:
            side = math.radians(c.side_deg)
            behind = math.atan2(-heading[1], -heading[0])
            want = behind + side
            if self.az is None:
                self.az = (math.cos(want), math.sin(want))
            else:                                               # along the shorter arc (a vector blend stalls at exactly 180 deg)
                cur = math.atan2(self.az[1], self.az[0])
                diff = (want - cur + math.pi) % (2 * math.pi) - math.pi
                self.az = (math.cos(cur + a_t * diff), math.sin(cur + a_t * diff))
        elif self.az is None:
            self.az = (0.0, -1.0)
        az, dist = self.az, c.distance
        if clearance is not None:
            best = (self._free(self.focus, az, clearance, dist), az)
            if best[0] < dist:                                   # blocked: swing round the focus to the first direction with room
                for k in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6):
                    ang = math.atan2(self.az[1], self.az[0]) + k * math.radians(30)
                    a2 = (math.cos(ang), math.sin(ang))
                    fr = self._free(self.focus, a2, clearance, dist)
                    if fr > best[0] + 1e-9:
                        best = (fr, a2)
                    if fr >= dist:
                        break
            dist, az = (best[0] if best[0] >= c.min_distance else max(best[0], 0.6)), best[1]
        eye = self._eye(self.focus, az, dist)
        return eye, (self.focus[0], self.focus[1], self.focus[2] + c.look_dz)


# -------------------------------------------------------------------------------------------------------- the recorder
class Recorder:
    def __init__(self, path: str, cfg: RecorderConfig | None = None, status_cb=None, clearance=None):
        """`status_cb()` -> a string or list of strings drawn top-left; `clearance(x, y)` -> distance to the nearest obstacle (chase camera)."""
        self.path, self.cfg = str(path), cfg or RecorderConfig()
        self.status_cb, self.clearance = status_cb, clearance
        self.hold_cb = None                                  # callable() -> bool: True = do not render now (the last picture is repeated, no stall)
        self._raw = None
        self.cam = ChaseCamera(self.cfg)
        self.n = 0                                           # frames written
        self._next = 0.0                                     # simulation time of the next frame
        self._t0 = 0.0                                       # simulation time of frame 0
        self._last = None                                    # bytes of the last frame (repeated when a read comes back empty)
        self._warm = 0
        self._rp = self._annot = self._cam_xf = None
        self._ff = self._thread = None
        self._q: queue.Queue = queue.Queue(maxsize=self.cfg.queue_frames)
        self._st = {"render_s": [], "read_s": [], "overlay_s": [], "queue_waits": 0, "empty": 0, "held": 0}
        self._font = None
        self._band = {}                                      # text -> (rgb band uint8, alpha) cache
        self.sim = self.robot = None
        self.closed = False

    # ---- set-up
    def attach(self, sim, robot) -> "Recorder":
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom

        c = self.cfg
        self.sim, self.robot = sim, robot
        stage = omni.usd.get_context().get_stage()
        cam = UsdGeom.Camera.Define(stage, c.cam_path)
        ap = 20.955
        cam.CreateHorizontalApertureAttr(ap)
        cam.CreateVerticalApertureAttr(ap * c.height / c.width)
        cam.CreateFocalLengthAttr(ap / (2 * math.tan(math.radians(c.hfov_deg) / 2)))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
        if c.film_iso:
            import carb.settings
            carb.settings.get_settings().set("/rtx/post/tonemap/filmIso", float(c.film_iso))
        xf = UsdGeom.Xformable(cam.GetPrim())
        xf.ClearXformOpOrder()
        self._op_t = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        self._op_q = xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        self._Gf = Gf
        self._rp = rep.create.render_product(c.cam_path, (c.width, c.height))
        self._annot = rep.AnnotatorRegistry.get_annotator("rgb")
        self._annot.attach([self._rp])
        self._pose(((0.0, -3.0, 2.0), (0.0, 0.0, 0.8)))
        sim.recorder = self
        # warm-up: the first renders load shaders and textures (seconds); the simulation just runs on meanwhile
        self._warm = c.warmup_frames
        for _ in range(c.warmup_frames):
            self._next = -1.0
            sim.step()
        self._warm = 0
        self._t0 = self._next = sim.t
        self._open_ffmpeg()
        return self

    def _open_ffmpeg(self) -> None:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        c = self.cfg
        self._ff = subprocess.Popen(ffmpeg_command(self.path, c.width, c.height, c.fps, c.crf, c.preset, c.ffmpeg_threads, c.ffmpeg),
                                    stdin=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self._thread = threading.Thread(target=self._writer, daemon=True)
        self._thread.start()

    def _writer(self) -> None:
        while True:
            b = self._q.get()
            if b is None:
                return
            try:
                self._ff.stdin.write(b)
            except (BrokenPipeError, ValueError, OSError):
                return

    def _enable(self, on: bool) -> None:
        if not self.cfg.toggle_updates:
            return
        try:
            self._rp.hydra_texture.set_updates_enabled(on)
        except Exception:                                    # noqa: BLE001  (older replicator: the product stays on, still correct, only dearer)
            pass

    def _pose(self, eye_look) -> None:
        eye, look = eye_look
        q = look_at_quat(eye, look)
        self._op_t.Set(self._Gf.Vec3d(*eye))
        self._op_q.Set(self._Gf.Quatd(*q))

    # ---- the frame schedule (called by G1Sim.step)
    def due(self, t: float) -> bool:
        """True when a frame is to be RENDERED now. While `hold_cb()` is true (e.g. the SONIC hand-over, which refuses an rt/lowstate gap of more
        than 20 ms: a render is a 15-30 ms stall of this thread) the last picture is repeated with a fresh overlay instead: no render, no stall."""
        if self.closed or t < self._next - 1e-9:
            return False
        if self.hold_cb is not None and self._raw is not None and self.hold_cb():
            self._st["held"] += 1
            self._emit(self._raw.copy(), t)
            return False
        return True

    def before_render(self, sim) -> None:
        c = self.cfg
        if c.camera == "fixed":
            self._pose((c.fixed_eye, c.fixed_look))
        else:
            tr = self.robot.truth()
            self._pose(self.cam.update(1.0 / c.fps, tr["pos"], heading_of(tr["quat"]), self.clearance))
        self._enable(True)
        self._t_render = time.perf_counter()

    def after_render(self, sim) -> None:
        import numpy as np

        c = self.cfg
        t0 = time.perf_counter()
        self._st["render_s"].append(t0 - self._t_render)
        self._enable(False)
        data = self._annot.get_data()
        arr = np.asarray(data)
        if arr.ndim != 3 or arr.shape[0] != c.height or arr.shape[1] != c.width:
            self._st["empty"] += 1                           # the product had not delivered yet: repeat the last frame (keeps the clock)
            if self._warm:
                return
            b = self._last
            if b is None:
                return
        else:
            rgb = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
            t1 = time.perf_counter()
            self._st["read_s"].append(t1 - t0)
            if self._warm:
                self._warm -= 1
                return
            if self.hold_cb is not None:
                self._raw = rgb.copy()
            self._emit(rgb, sim.t, t1)
            return
        self._put(b)

    def _emit(self, rgb, t: float, t1: float | None = None) -> None:
        """Overlay, encode as bytes, queue one frame."""
        t1 = t1 or time.perf_counter()
        if self.cfg.overlay:
            self._draw(rgb, t)
        self._st["overlay_s"].append(time.perf_counter() - t1)
        self._put(rgb.tobytes())

    def _put(self, b: bytes) -> None:
        self._last = b
        try:
            self._q.put_nowait(b)
        except queue.Full:
            self._st["queue_waits"] += 1
            self._q.put(b)
        self.n += 1
        self._next = self._t0 + self.n / self.cfg.fps

    # ---- overlay
    def _get_font(self):
        if self._font is None:
            from PIL import ImageFont
            cands = [self.cfg.font, "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
            for p in cands:
                if p:
                    try:
                        self._font = ImageFont.truetype(p, self.cfg.font_px)
                        break
                    except OSError:
                        continue
            if self._font is None:
                self._font = ImageFont.load_default(self.cfg.font_px)
        return self._font

    def _text_band(self, lines: tuple):
        """A semi-transparent dark box with the text lines as (rgb uint8 HxWx3, alpha float HxWx1), cached by text."""
        hit = self._band.get(lines)
        if hit is not None:
            return hit
        import numpy as np
        from PIL import Image, ImageDraw

        f = self._get_font()
        pad, lh = 10, self.cfg.font_px + 8
        wmax = max(int(f.getlength(s)) for s in lines) + 2 * pad
        im = Image.new("RGB", (wmax, lh * len(lines) + 2 * pad - 4), (0, 0, 0))
        d = ImageDraw.Draw(im)
        for i, s in enumerate(lines):
            d.text((pad, pad - 2 + i * lh), s, font=f, fill=(255, 255, 255))
        a = np.asarray(im, dtype=np.uint8)
        alpha = np.maximum(0.55, a.max(axis=2, keepdims=True) / 255.0).astype(np.float32)   # dark box 55 %, glyphs opaque
        if len(self._band) > 200:
            self._band.clear()
        self._band[lines] = (a, alpha)
        return self._band[lines]

    @staticmethod
    def _blend(frame, band, y0, x0) -> None:
        a, alpha = band
        h, w = a.shape[:2]
        roi = frame[y0:y0 + h, x0:x0 + w]
        roi[:] = (roi * (1.0 - alpha) + a * alpha).astype(frame.dtype)

    def _draw(self, rgb, t: float) -> None:
        txt = self.status_cb() if self.status_cb else ()
        lines = (txt,) if isinstance(txt, str) else tuple(txt or ())
        lines = tuple(s for s in lines if s)
        if lines:
            self._blend(rgb, self._text_band(lines), 14, 14)
        lab = self._text_band((f"{self.cfg.sim_label}   t = {t:6.1f} s",))
        self._blend(rgb, lab, 14, rgb.shape[1] - lab[0].shape[1] - 14)

    # ---- teardown / numbers
    def stats(self) -> dict:
        def m(v):
            s = sorted(v)
            return {"n": len(s), "mean_ms": round(1000 * sum(s) / len(s), 1), "p50_ms": round(1000 * s[len(s) // 2], 1),
                    "p95_ms": round(1000 * s[int(len(s) * 0.95)], 1), "max_ms": round(1000 * s[-1], 1)} if s else {"n": 0}
        return {"frames": self.n, "render": m(self._st["render_s"]), "read": m(self._st["read_s"]), "overlay": m(self._st["overlay_s"]),
                "held_frames": self._st["held"], "queue_full_waits": self._st["queue_waits"], "empty_reads": self._st["empty"]}

    def close(self) -> dict:
        if self.closed:
            return self.stats()
        self.closed = True
        if self.sim is not None and getattr(self.sim, "recorder", None) is self:
            self.sim.recorder = None
        if self._ff is not None:
            self._q.put(None)
            self._thread.join(timeout=60)
            try:
                self._ff.stdin.close()
            except OSError:
                pass
            try:
                self._ff.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self._ff.kill()
            err = (self._ff.stderr.read() or b"").decode(errors="replace").strip()
            self._ff.stderr.close()
            if err or self._ff.returncode:
                print(f"[recorder] ffmpeg rc={self._ff.returncode} {err[:400]}", flush=True)
        return self.stats()


def attach(sim, robot, path: str, cfg: RecorderConfig | None = None, status_cb=None, clearance=None) -> Recorder:
    """Create a recorder and hook it into `sim` (G1Sim). `clearance`: a callable(x, y) or the scene's obstacle footprint list
    (isaac.scene.clearance is applied to it); None = the chase camera ignores walls."""
    if clearance is not None and not callable(clearance):
        from humanoid_arc_bme.isaac.scene import clearance as _cl
        obst = clearance
        clearance = lambda x, y: _cl(obst, x, y)           # noqa: E731
    return Recorder(path, cfg, status_cb, clearance).attach(sim, robot)
