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

Where to run it: the recorder only needs `G1Sim.step()` (it hooks in there) and a robot whose pose `robot.truth()` returns, so it works the same in
the one-process simulators and in the RENDER process of the two-process design (`sim_ui.py --physics-link`, role "render", `remote.RemoteG1Sim`):
there the robot is posed from the physics process's state, the renders cost this process's time only and can never delay rt/lowstate (the
physics process has no renderer). The render process steps in sensor slices (50 ms with the default lidar); a frame is due at most once per slice,
so the missing frames up to the schedule are repeated (the video keeps its clock; its real motion rate is the slice rate, raise `--sensor-hz`
for more). `hold_cb` (skip the render while a hand-over is checked) is only needed in the ONE-process case and goes away with it.

Lighting (`lighting="neutral"`, default): the scene's own lights stay as generated (warm 2700 K, small, inside closed rooms; Kit's default
exposure shows them black). The recorder adds two SHADOWLESS neutral-white distant lights (a key from the camera's side, tilted down, and a fill
from the other side), which no wall or ceiling blocks and which have no position to show up in the picture; a fixed film ISO (no auto exposure,
so no flicker); then per frame a gray-world white balance (smoothed gains, so the warm cast of the scene lights goes) and a fixed shadow-lift
curve (dim rooms stay readable). All of it is one `RecorderConfig` set; `lighting="scene"`, `white_balance="none"`, `shadow_lift=1` turn it off.
NOTE the lights live in the stage, so in a process that also runs the sensors the RGB-D cameras see them too (use a recording-only run).
The default intensities are UNCALIBRATED (written without a GPU): tune `key_intensity` / `fill_intensity` / `film_iso` on the first run.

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

from humanoid_arc_bme.isaac import scene as SC          # stdlib only at import time


@dataclass
class RecorderConfig:
    width: int = 1280
    height: int = 720
    fps: int = 0                           # frames per second of SIMULATION time; 0 = one frame per render slice of the simulation (auto; 30 without sensors)
    camera: str = "orbit"                  # "orbit" (cinematic, default) | "chase" | "fixed"
    panel_width: int = 0                   # > 0: a right column of this width with the pipeline panels (video_panels.py); the output is width + panel_width wide
    orbit_deg_s: float = 8.0               # orbit: the eye circles the robot at this rate (deg/s; the sign sets the direction)
    orbit_radius: float = 3.0              # orbit: horizontal distance eye <-> robot (m)
    orbit_height: float = 1.6              # orbit: eye height above the floor (m)
    orbit_focus_tau: float = 0.5           # orbit: time constant of the critically damped follow of the pelvis (s)
    orbit_radius_tau: float = 0.5          # orbit: time constant of the critically damped radius change near walls (s)
    orbit_look_ahead_s: float = 1.5        # orbit: the radius reacts to walls this far ahead along the orbit (s)
    orbit_min_radius: float = 0.8          # orbit: the closest the eye comes to the robot (m); below this free radius the orbit slows and stops
    orbit_slow_band: float = 0.7           # orbit: the orbit is at full speed when the free radius ahead is min_radius + this (m), slower below
    orbit_stall_s: float = 4.0             # orbit: stood still this long because of a wall -> turn the other way (s)
    orbit_seek_deg_s: float = 30.0         # orbit: the swing to a clear azimuth when the current one gets blocked (deg/s)
    orbit_lift: float = 0.5                # orbit: eye height gained per metre of radius lost to a wall (m/m)
    orbit_max_height: float = 2.2          # orbit: the eye never goes higher (below the ceilings of the generated houses, 2.4+ m)
    distance: float = 3.0                  # chase: horizontal distance eye <-> robot (m)
    height_m: float = 2.1                  # chase: eye height above the floor (m): above head height of the standing G1
    side_deg: float = 35.0                 # chase: the eye sits this many degrees to the side of straight behind the robot
    look_dz: float = 0.3                   # orbit / chase: look at the smoothed pelvis + this height (m)
    follow_tau: float = 0.6                # chase: position time constant (s)
    turn_tau: float = 1.5                  # chase: azimuth time constant (s)
    min_distance: float = 1.3
    wall_margin: float = 0.35              # the eye keeps this far from any obstacle / blocker (m)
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
    film_iso: float = 800.0                # RTX tonemapper film ISO (renderer-wide, default 100): fixed, no auto exposure
    lighting: str = "neutral"              # "neutral": add the recording lights below | "scene": the scene's own lights only
    key_intensity: float = 300.0           # UNCALIBRATED: shadowless neutral distant light from the camera's side (Kit's 3000 = sun at ISO 100)
    fill_intensity: float = 100.0          # UNCALIBRATED: shadowless neutral distant light from the opposite side
    white_balance: str = "gray_world"      # "gray_world" (smoothed per-frame gains) | "none"
    wb_tau: float = 2.0                    # seconds
    wb_limits: tuple = (0.55, 1.8)         # the per-channel gain stays inside these
    shadow_lift: float = 1.25              # output = input ** (1 / shadow_lift): 1 = off, 1.25 lifts dark rooms
    toggle_updates: bool = False           # switch the render product off between frames: it stalls Kit ~100 ms per switch (measured with the sensor rig) -> off


def add_args(ap: argparse.ArgumentParser) -> None:
    """The recorder's command-line flags for a script that has its own parser."""
    g = ap.add_argument_group("recorder")
    g.add_argument("--record", default=None, metavar="OUT.mp4", help="record a third-person video (1280x720, 30 fps of simulation time) to this MP4 through ffmpeg")
    g.add_argument("--record-cam", default="orbit", choices=("orbit", "chase", "fixed"), help="orbit (default): slow orbit round the robot; chase: behind the robot, follows its heading; fixed")
    g.add_argument("--record-size", default="1280x720", help="WxH")
    g.add_argument("--record-fps", type=int, default=0, help="frames per second of simulation time (0 = one per render slice: no repeated frames)")
    g.add_argument("--record-panels", action="store_true", help="1920x1080: the pipeline panels (costmap, depth, RGB + detections, text) in a 640 px column right of the main view")
    g.add_argument("--record-orbit-deg-s", type=float, default=None, help="orbit camera speed (deg/s, default 8)")
    g.add_argument("--record-fixed", default=None, metavar="X,Y,Z,LX,LY,LZ", help="--record-cam fixed: eye and look-at point (world frame)")
    g.add_argument("--record-light", default=None, choices=("neutral", "scene"), help="neutral (default): add shadowless neutral key + fill lights for the video; scene: the scene's own lights only")
    g.add_argument("--record-key", type=float, default=None, help="key light intensity (uncalibrated default 300)")
    g.add_argument("--record-fill", type=float, default=None, help="fill light intensity (uncalibrated default 100)")
    g.add_argument("--record-wb", default=None, choices=("gray_world", "none"), help="white balance of the video (default gray_world)")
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
    for flag, field in (("record_iso", "film_iso"), ("record_light", "lighting"), ("record_key", "key_intensity"), ("record_fill", "fill_intensity"),
                        ("record_wb", "white_balance")):
        if getattr(args, flag) is not None:
            setattr(cfg, field, getattr(args, flag))
    if args.record_distance:
        cfg.distance = args.record_distance
        cfg.orbit_radius = args.record_distance
    if args.record_panels:
        cfg.panel_width, cfg.width, cfg.height = 640, 1280, 1080
    if args.record_orbit_deg_s is not None:
        cfg.orbit_deg_s = args.record_orbit_deg_s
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


def light_dirs(eye, look, down: float = 0.45):
    """Directions (unit vectors, the way the light travels) of the recording lights: the key follows the camera's heading from its side, tilted
    `down`; the fill comes from 120 degrees round, flatter and steeper. Camera and lights are shadowless, so this is only the look of the shading."""
    f = _norm((look[0] - eye[0], look[1] - eye[1], 0.0))
    if f == (0.0, 0.0, 0.0):
        f = (1.0, 0.0, 0.0)
    k = _norm((f[0], f[1], -down / 0.9))
    a = math.radians(120.0)
    g = (f[0] * math.cos(a) - f[1] * math.sin(a), f[0] * math.sin(a) + f[1] * math.cos(a))
    return k, _norm((g[0], g[1], -0.8))


def gray_world_gains(rgb, prev=(1.0, 1.0, 1.0), alpha: float = 1.0, limits=(0.55, 1.8)):
    """Per-channel gains that make the frame's mean grey (pixels brighter than 10 on a 16-pixel grid), moved from `prev` by `alpha`, kept inside
    `limits`, normalised so the green channel does not move (the picture's brightness stays). `rgb`: (H, W, 3) uint8."""
    import numpy as np

    px = np.asarray(rgb)[::16, ::16].reshape(-1, 3).astype(np.float32)
    lum = px.mean(axis=1)
    px = px[lum > 10.0] if (lum > 10.0).sum() > 50 else px
    m = px.mean(axis=0)
    if m.min() < 1.0:
        return tuple(prev)
    want = np.clip(m[1] / m, limits[0], limits[1])
    out = np.asarray(prev, np.float32) + alpha * (want - np.asarray(prev, np.float32))
    return tuple(float(v) for v in out)


def grade_lut(gains, shadow_lift: float = 1.0):
    """(3, 256) uint8 tables: out = clip(gain * in) ** (1 / shadow_lift), per channel."""
    import numpy as np

    x = np.arange(256, dtype=np.float32) / 255.0
    lut = np.stack([np.clip(g * x, 0.0, 1.0) ** (1.0 / max(shadow_lift, 1e-3)) for g in gains])
    return np.round(lut * 255.0).astype(np.uint8)


def apply_lut(rgb, lut):
    """Per-channel table lookup on an (H, W, 3) uint8 frame (OpenCV when Kit's python has it, else numpy)."""
    try:
        import cv2
        return cv2.LUT(rgb, lut.T.reshape(256, 1, 3))
    except Exception:                                    # noqa: BLE001
        import numpy as np
        return np.stack([lut[c][rgb[..., c]] for c in range(3)], axis=-1)


def smooth_damp(x: float, v: float, target: float, tau: float, dt: float) -> tuple[float, float]:
    """One step of a critically damped second-order follower (exact for a constant target): returns (x, v). Position AND velocity are
    continuous, so a jump of the target gives a bounded acceleration (~ jump / tau^2 at the very start), no velocity jump."""
    w = 1.0 / max(tau, 1e-6)
    d = x - target
    tmp = v + w * d
    e = math.exp(-w * dt)
    return target + (d + tmp * dt) * e, (v - w * tmp * dt) * e


class OrbitCamera:
    """Cinematic camera: a slow orbit round the robot. `update(dt, pos, blockers)` -> (eye, look_at), once per VIDEO frame.

    Contract: without `blockers` the azimuth advances at a constant `orbit_deg_s` (never follows the robot's heading) at `orbit_radius` and
    `orbit_height`. The focus (smoothed pelvis, look-at = focus + look_dz), the radius, the height and the azimuth RATE are critically damped
    / low-passed (`smooth_damp`), so the eye path is C1: no velocity jump, a bounded second difference.
    `blockers`: the scene's view blockers (`isaac.scene.view_blockers`: whole walls, tall objects, as rectangles). The eye must SEE the
    robot: along the line focus -> eye the free radius is the distance to the first blocker minus `wall_margin` (and the eye keeps
    `wall_margin` from every blocker), so a wall between the robot and the orbit position pulls the eye in (down to `orbit_min_radius`) and
    raises it (`orbit_lift` m per m of lost radius, up to `orbit_max_height`: it looks down over the shrunken orbit). The radius target is the
    smallest free radius `orbit_look_ahead_s` ahead along the orbit, so the eye is in before it reaches the wall. Where no orbit position is
    clear (the free radius ahead falls below `orbit_min_radius` + a margin) the orbit slows down to a stop at the last clear azimuth; after
    `orbit_stall_s` standing it turns the other way; if the robot moves so that the CURRENT azimuth is blocked, the eye swings (at most
    `orbit_seek_deg_s`) to the nearest clear one. The camera never goes through a wall to show the robot."""

    def __init__(self, cfg: RecorderConfig):
        self.cfg = cfg
        self.focus = None
        self.vel = [0.0, 0.0, 0.0]
        self.theta = None                       # azimuth of the eye round the focus (rad)
        self.omega = math.radians(cfg.orbit_deg_s)     # azimuth rate (rad/s), low-passed
        self.dir = 1.0 if cfg.orbit_deg_s >= 0 else -1.0
        self.stalled = 0.0                      # seconds the orbit has stood still because of a wall
        self.r, self.vr = cfg.orbit_radius, 0.0
        self.h, self.vh = cfg.orbit_height, 0.0

    def free_radius(self, theta: float, blockers) -> float:
        """Largest radius <= orbit_radius at azimuth `theta` whose eye sees the focus (no blocker on the way) and keeps wall_margin from every blocker."""
        c, f = self.cfg, self.focus
        r = min(c.orbit_radius, SC.ray_hit(blockers, f[0], f[1], theta, c.orbit_radius + c.wall_margin) - c.wall_margin)
        while r > 0.0 and SC.clearance(blockers, f[0] + math.cos(theta) * r, f[1] + math.sin(theta) * r) < c.wall_margin:
            r -= 0.05
        return max(r, 0.0)

    def _plan(self, dt: float, blockers) -> tuple[float, float]:
        """(radius target, azimuth rate target in rad/s) for this frame."""
        c = self.cfg
        rate = math.radians(abs(c.orbit_deg_s))
        r_ok = c.orbit_min_radius + c.orbit_slow_band
        n = 6
        ahead = [self.free_radius(self.theta + self.dir * rate * c.orbit_look_ahead_s * k / n, blockers) for k in range(n + 1)]
        if ahead[0] < c.orbit_min_radius:                             # the robot (or a door) moved: this azimuth is blocked. Swing to the nearest clear one
            for k in range(1, 13):
                for sgn in (self.dir, -self.dir):
                    if self.free_radius(self.theta + sgn * math.radians(15.0) * k, blockers) >= r_ok:
                        self.dir = sgn
                        return c.orbit_min_radius, self.dir * math.radians(c.orbit_seek_deg_s)
            return c.orbit_min_radius, 0.0
        r_t = max(min(ahead), c.orbit_min_radius)
        speed = min(1.0, max(0.0, (min(ahead) - c.orbit_min_radius) / max(c.orbit_slow_band, 1e-6)))
        self.stalled = self.stalled + dt if speed < 0.05 else 0.0
        if self.stalled > c.orbit_stall_s:                            # nothing clear this way for a while: try the other way round
            self.dir, self.stalled = -self.dir, 0.0
        return r_t, self.dir * rate * speed

    def update(self, dt, pos, blockers=None):
        c = self.cfg
        first = self.focus is None
        if first:
            self.focus = [float(v) for v in pos]
            self.theta = math.radians(-60.0)
        else:
            for i in range(3):
                self.focus[i], self.vel[i] = smooth_damp(self.focus[i], self.vel[i], float(pos[i]), c.orbit_focus_tau, dt)
        r_t, w_t = (c.orbit_radius, self.dir * math.radians(abs(c.orbit_deg_s))) if blockers is None else self._plan(dt, blockers)
        self.omega += (w_t - self.omega) * (1.0 - math.exp(-dt / max(c.orbit_radius_tau, 1e-6)))
        self.theta += self.omega * dt
        h_t = min(c.orbit_max_height, c.orbit_height + c.orbit_lift * max(0.0, c.orbit_radius - r_t))
        if first:                                                     # no history: start at the first target, not inside a wall
            self.r, self.h = r_t, h_t
        self.r, self.vr = smooth_damp(self.r, self.vr, r_t, c.orbit_radius_tau, dt)
        self.h, self.vh = smooth_damp(self.h, self.vh, max(h_t, c.orbit_height), c.orbit_radius_tau, dt)
        f = self.focus
        return ((f[0] + math.cos(self.theta) * self.r, f[1] + math.sin(self.theta) * self.r, self.h), (f[0], f[1], f[2] + c.look_dz))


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
    def __init__(self, path: str, cfg: RecorderConfig | None = None, status_cb=None, clearance=None, blockers=None):
        """`status_cb()` -> a string or list of strings drawn top-left; `clearance(x, y)` -> distance to the nearest obstacle (chase camera);
        `blockers`: rectangles that block the view (`isaac.scene.view_blockers`; orbit camera)."""
        self.path, self.cfg = str(path), cfg or RecorderConfig()
        self.status_cb, self.clearance, self.blockers = status_cb, clearance, blockers
        self.hold_cb = None                                  # callable() -> bool: True = do not render now (the last picture is repeated, no stall)
        self._raw = None
        self._gains, self._wb_init = (1.0, 1.0, 1.0), False
        self.cam = (OrbitCamera if self.cfg.camera == "orbit" else ChaseCamera)(self.cfg)
        self.panels_cb = None                                # callable(width, height) -> (height, width, 3) uint8 column drawn right of the main view
        self.n = 0                                           # frames written
        self._next = 0.0                                     # simulation time of the next frame
        self._t0 = 0.0                                       # simulation time of frame 0
        self._slice = 0.0                                    # simulated time one outer step (= one render) advances; set by attach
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
        c = self.cfg
        self.sim, self.robot = sim, robot
        if c.fps <= 0:                          # one frame per render slice of the simulation: every frame has its own sim time, none is repeated
            c.fps = max(1, round(1.0 / (sim.dt * sim.steps_per_outer))) if sim.rig is not None else 30
        self.create_camera()
        sim.recorder = self
        # warm-up: the first renders load shaders and textures (seconds); the simulation just runs on meanwhile
        self._warm = c.warmup_frames
        for _ in range(c.warmup_frames):
            self._next = -1.0
            sim.step()
        self._warm = 0
        self._slice = sim.dt * (sim.steps_per_outer if sim.rig is not None else 1)
        self._t0 = self._next = sim.t + self._slice          # the first recorded render shows the state one step from now
        self._open_ffmpeg()
        return self

    def create_camera(self) -> None:
        """The recording camera, its render product + rgb annotator, the film ISO and the neutral lights, on the open stage. `attach` calls it;
        the offline renderer (scripts/isaac/replay_render.py) calls it without a simulation."""
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom

        c = self.cfg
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
        self._lights = []
        if c.lighting == "neutral":
            self._add_lights(stage)
        self._pose(((0.0, -3.0, 2.0), (0.0, 0.0, 0.8)))

    def _add_lights(self, stage) -> None:
        """Two shadowless neutral-white distant lights under /World/RecLights (their orientation follows the camera in `_pose`)."""
        from pxr import Gf, UsdGeom, UsdLux

        c = self.cfg
        UsdGeom.Xform.Define(stage, "/World/RecLights")
        for name, inten in (("key", c.key_intensity), ("fill", c.fill_intensity)):
            lt = UsdLux.DistantLight.Define(stage, f"/World/RecLights/{name}")
            lt.CreateIntensityAttr(float(inten))
            lt.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
            lt.CreateAngleAttr(4.0)                                      # soft edge of the shading
            UsdLux.ShadowAPI.Apply(lt.GetPrim()).CreateShadowEnableAttr(False)
            xf = UsdGeom.Xformable(lt.GetPrim())
            xf.ClearXformOpOrder()
            self._lights.append(xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble))

    def _open_ffmpeg(self) -> None:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        c = self.cfg
        self._ff = subprocess.Popen(ffmpeg_command(self.path, c.width + c.panel_width, c.height, c.fps, c.crf, c.preset, c.ffmpeg_threads, c.ffmpeg),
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
        for op, d in zip(self._lights, light_dirs(eye, look)):          # a light shines along its -Z: the same look-at as the camera's
            op.Set(self._Gf.Quatd(*look_at_quat((0.0, 0.0, 0.0), d)))

    # ---- the frame schedule (called by G1Sim.step)
    def due(self, t: float) -> bool:
        """True when a frame is to be RENDERED now. While `hold_cb()` is true (e.g. the SONIC hand-over, which refuses an rt/lowstate gap of more
        than 20 ms: a render is a 15-30 ms stall of this thread) the last picture is repeated with a fresh overlay instead: no render, no stall."""
        if self.closed or t + self._slice < self._next - 1e-9:        # the render shows the state at the END of the step that is about to run
            return False
        if self.hold_cb is not None and self._raw is not None and self.hold_cb():
            self._st["held"] += 1
            self._emit(self._raw.copy(), t)
            return False
        return True

    def _overdue(self, t: float) -> int:
        """Frames of the schedule passed by `t` (1 when stepping per physics step; more in the render process, which steps in sensor slices)."""
        return max(1, min(6, int((t - self._next) * self.cfg.fps + 1e-6) + 1))

    def next_view(self, pos, quat, dt: float):
        """(eye, look_at) of the next video frame: `dt` after the previous one, the robot's pelvis at `pos` with orientation `quat` (w x y z)."""
        c = self.cfg
        if c.camera == "fixed":
            return c.fixed_eye, c.fixed_look
        if c.camera == "orbit":
            return self.cam.update(dt, pos, self.blockers)
        return self.cam.update(dt, pos, heading_of(quat), self.clearance)

    def before_render(self, sim) -> None:
        tr = self.robot.truth()
        self._pose(self.next_view(tr["pos"], tr["quat"], self._overdue(sim.t + self._slice) / self.cfg.fps))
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
            rgb = self._grade(rgb)
            if self.hold_cb is not None:
                self._raw = rgb.copy()
            self._emit(rgb, sim.t, t1)
            return
        self._put(b, self._overdue(sim.t))

    def _emit(self, rgb, t: float, t1: float | None = None) -> None:
        """Overlay, encode as bytes, queue one frame."""
        t1 = t1 or time.perf_counter()
        if self.cfg.overlay:
            self._draw(rgb, t)
        if self.cfg.panel_width and self.panels_cb is not None:
            import numpy as np
            rgb = np.concatenate([rgb, self.panels_cb(self.cfg.panel_width, rgb.shape[0])], axis=1)
        self._st["overlay_s"].append(time.perf_counter() - t1)
        self._put(rgb.tobytes(), self._overdue(t))

    def _grade(self, rgb):
        """Gray-world white balance (smoothed gains) and the fixed shadow-lift curve, as one table lookup per channel."""
        c = self.cfg
        if c.white_balance == "gray_world":
            a = 1.0 - math.exp(-1.0 / c.fps / max(c.wb_tau, 1e-3)) if self._wb_init else 1.0
            self._gains, self._wb_init = gray_world_gains(rgb, self._gains, a, c.wb_limits), True
        if c.white_balance == "none" and c.shadow_lift == 1.0:
            return rgb
        return apply_lut(rgb, grade_lut(self._gains if c.white_balance == "gray_world" else (1.0, 1.0, 1.0), c.shadow_lift))

    def _put(self, b: bytes, repeat: int = 1) -> None:
        self._last = b
        for _ in range(repeat):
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
            from humanoid_arc_bme.isaac.video_panels import load_font
            self._font = load_font(self.cfg.font_px, self.cfg.font)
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


def attach(sim, robot, path: str, cfg: RecorderConfig | None = None, status_cb=None, clearance=None, blockers=None) -> Recorder:
    """Create a recorder and hook it into `sim` (G1Sim). `blockers`: the scene's view blockers (`isaac.scene.view_blockers`) for the orbit camera.
    `clearance`: a callable(x, y) or the scene's obstacle footprint list (isaac.scene.clearance is applied to it; the chase camera); a list is
    also the orbit camera's blockers when `blockers` is not given. None = the cameras ignore walls."""
    if clearance is not None and not callable(clearance):
        obst = clearance
        blockers = obst if blockers is None else blockers
        clearance = lambda x, y: SC.clearance(obst, x, y)           # noqa: E731
    return Recorder(path, cfg, status_cb, clearance, blockers).attach(sim, robot)
