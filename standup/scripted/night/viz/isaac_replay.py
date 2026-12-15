"""Kinematic Isaac Sim replay of the MuJoCo get-up / fall clips recorded by record.py (no PhysX dynamics: every frame sets the root pose
and all joint positions; gravity 0, no collider anywhere). One G1 (29 DoF + Dex3, humanoid_arc/assets/G1_29dof/g1.usd) per clip in lanes
LANE m apart along y, all looping in sync with a PAUSE s pause at the end of each loop, hands red on frames the clip flags a hand contact.

Run via run_stream.sh (headless WebRTC) or directly:  tools/launch.sh <this file> [--stream PORT] [options]
Everything the stream needs is a parameter (env or CLI): PUBLIC_IP SIGNAL_PORT MEDIA_PORT CLIPS (see --help).
"""
import argparse
import functools
import glob
import math
import os
import sys
import time
from pathlib import Path

print = functools.partial(print, flush=True)  # noqa: A001
HERE = Path(__file__).resolve().parent
ORDER = ["back_getup_seed101", "front_getup_P2", "fall_forward", "fall_backward", "trip_loop"]
DEF_USD = str(Path(__file__).resolve().parents[4] / "assets/G1_29dof/g1.usd")

from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--clips", default=os.environ.get("CLIPS", str(HERE / "clips")), help="directory with the <name>.npz clips (env CLIPS)")
ap.add_argument("--order", default=os.environ.get("ORDER", ",".join(ORDER)), help="comma separated clip names, lane order from -y to +y")
ap.add_argument("--usd", default=os.environ.get("G1_USD", DEF_USD))
ap.add_argument("--lane", type=float, default=2.5, help="lane spacing (m)")
ap.add_argument("--pause", type=float, default=1.0, help="pause at the end of each loop (s)")
ap.add_argument("--speed", type=float, default=1.0)
ap.add_argument("--repeat", type=int, default=int(os.environ.get("REPEAT", 1)),
                help="1: a clip shorter than the longest one replays (own 1 s pause) until the common loop ends, all restart together; 0: each plays once per loop and holds its last frame")
ap.add_argument("--public_ip", default=os.environ.get("PUBLIC_IP", "127.0.0.1"))
ap.add_argument("--signal_port", type=int, default=int(os.environ.get("SIGNAL_PORT", 35747)))
ap.add_argument("--media_port", type=int, default=int(os.environ.get("MEDIA_PORT", 35747)))
ap.add_argument("--width", type=int, default=int(os.environ.get("WIDTH", 1920)))
ap.add_argument("--height", type=int, default=int(os.environ.get("HEIGHT", 1080)))
ap.add_argument("--capture", default=None, help="save viewport PNGs: <path>.png -> <path>_<k>.png")
ap.add_argument("--capture_at", type=float, nargs="*", default=[8.0], help="wall seconds after the first frame at which to capture")
ap.add_argument("--t0", type=float, default=0.0, help="start the loop at this time (s), for tests")
ap.add_argument("--exit_after", type=float, default=0.0, help="exit after this many wall seconds (0 = run until killed)")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
# signal / media ports and the public address of the WebRTC stream (omni.kit.streamsdk.plugins settings), after whatever launch.sh put there
extra = (f"--/app/livestream/publicEndpointAddress={args.public_ip} --/app/livestream/port={args.signal_port} "
         f"--/app/livestream/fixedHostPort={args.media_port} --/app/livestream/publicEndpointPort={args.media_port} "
         f"--/app/renderer/resolution/width={args.width} --/app/renderer/resolution/height={args.height} --/app/livestream/allowResize=true")
args.kit_args = ((args.kit_args or "") + " " + extra).strip()
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import omni.kit.app  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import Articulation  # noqa: E402

LABELS = {
    "back_getup_seed101": "BACK GET-UP (supine start)",
    "front_getup_P2": "FRONT GET-UP (prone: roll + back get-up)",
    "fall_forward": "FALL FORWARD + fall guard",
    "fall_backward": "FALL BACKWARD + fall guard",
    "trip_loop": "TRIP LOOP (push/trip, guard, get-up)",
}


# ------------------------------------------------------------------------------------------------------------------ clips
def quat_mul(a, b):                      # (w,x,y,z), broadcast
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def quat_rot(q, v):
    w, x, y, z = np.moveaxis(q, -1, 0)
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                  np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                  np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)
    return np.einsum("...ij,...j->...i", R, v)


def heading(q, pelvis_xy_head=None):
    """yaw (rad) of a robot pose: pelvis x axis when upright, otherwise the horizontal direction pelvis -> head (torso side)."""
    ax = quat_rot(q, np.array([1.0, 0, 0]))
    az = quat_rot(q, np.array([0, 0, 1.0]))
    if az[2] > 0.7:
        return math.atan2(ax[1], ax[0])
    # lying: pelvis z axis (towards the head when supine/prone: trunk goes along the pelvis z axis)
    return math.atan2(az[1], az[0])


class Clip:
    def __init__(self, path):
        d = np.load(path, allow_pickle=True)
        self.name = Path(path).stem
        self.q = d["qpos"].astype(np.float64)
        self.names = [str(n) for n in d["joint_names"]]            # MuJoCo joint names; names[0] = free joint (7 qpos)
        self.dt = float(d["dt"])
        self.label = str(d["label"])
        T = len(self.q)
        self.hand = np.zeros(T, bool)
        for _k in ("hand_floor", "hand_self"):
            if _k in d: self.hand = self.hand | np.asarray(d[_k], bool)
        # align: end-standing clips (get-ups) so the robot stands facing +x at the end, others so the first pose faces +x;
        # the lane centre = mean xy of the path
        upright_end = quat_rot(self.q[-1, 3:7], np.array([0, 0, 1.0]))[2] > 0.7
        ref = self.q[-1, 3:7] if upright_end else self.q[0, 3:7]
        self.yaw = -heading(ref)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.R = np.array([[c, -s], [s, c]])
        self.cen = self.q[:, 0:2].mean(0)
        self.qyaw = np.array([math.cos(self.yaw / 2), 0, 0, math.sin(self.yaw / 2)])
        self.T = T

    def frame(self, k, dof_names, lane_xy):
        """(pos (3), quat (4), joints (len(dof_names))) of frame k in lane at lane_xy; joints mapped by name."""
        k = min(max(k, 0), self.T - 1)
        q = self.q[k]
        xy = self.R @ (q[0:2] - self.cen) + lane_xy
        pos = np.array([xy[0], xy[1], q[2]])
        quat = quat_mul(self.qyaw, q[3:7])
        return pos, quat, self.qj[k]

    def map_joints(self, dof_names):
        idx = {n: i for i, n in enumerate(dof_names)}
        out = np.zeros((self.T, len(dof_names)))
        miss = []
        a = 7
        for n in self.names[1:]:
            if n in idx:
                out[:, idx[n]] = self.q[:, a]
            else:
                miss.append(n)
            a += 1
        self.qj = out
        return miss


# ------------------------------------------------------------------------------------------------------------------ scene helpers
def png_card(text, path, size=(1536, 192), fg=(255, 255, 255), bg=(20, 28, 40)):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", size, bg)
    dr = ImageDraw.Draw(im)
    font = None
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        if os.path.exists(f):
            font = ImageFont.truetype(f, int(size[1] * 0.55))
            break
    if font is None:
        font = ImageFont.load_default()
    # shrink to fit
    while font.size > 20 and dr.textlength(text, font=font) > size[0] - 40:
        font = font.font_variant(size=font.size - 4)
    w = dr.textlength(text, font=font)
    dr.text(((size[0] - w) / 2, size[1] * 0.18), text, fill=fg, font=font)
    im.save(path)


def checker_png(path, n=8, px=64):
    from PIL import Image
    a = np.zeros((n * px, n * px, 3), np.uint8)
    for i in range(n):
        for j in range(n):
            a[i * px:(i + 1) * px, j * px:(j + 1) * px] = (118, 124, 132) if (i + j) % 2 else (96, 102, 110)
    Image.fromarray(a).save(path)


def textured_quad(stage, path, png, p0, p1, p2, p3, repeat=1.0, emissive=0.0):
    """Quad p0..p3 (counter clockwise seen from the front) with the PNG as UsdPreviewSurface diffuse (no collision)."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in (p0, p1, p2, p3)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(repeat, 0), Gf.Vec2f(repeat, repeat), Gf.Vec2f(0, repeat)]))
    mat = UsdShade.Material.Define(stage, path + "_mat")
    sh = UsdShade.Shader.Define(stage, path + "_mat/shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    tex = UsdShade.Shader.Define(stage, path + "_mat/tex")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(png))
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    st = UsdShade.Shader.Define(stage, path + "_mat/st")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    st.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.GetOutput("result"))
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.GetOutput("rgb"))
    if emissive > 0:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.GetOutput("rgb"))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI(mesh).Bind(mat)
    return mesh


def color_material(stage, path, rgb):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[0.5 * c for c in rgb]))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
    mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return mat


# ------------------------------------------------------------------------------------------------------------------ main
def main():
    names = [n for n in args.order.split(",") if n]
    clips = []
    for n in names:
        f = Path(args.clips) / (n + ".npz")
        if not f.exists():
            print("[replay] MISSING clip", f, "(skipped)")
            continue
        clips.append(Clip(f))
    if not clips:
        raise SystemExit("no clips in %s" % args.clips)
    N = len(clips)
    dt = clips[0].dt
    loop_T = max(c.T for c in clips) * dt + args.pause
    print("[replay] lanes (y from %.1f to %.1f m, %.1f m apart), loop %.1f s incl. %.1f s pause:" % (-(N - 1) / 2 * args.lane, (N - 1) / 2 * args.lane, args.lane, loop_T, args.pause))
    lane_y = [(i - (N - 1) / 2) * args.lane for i in range(N)]
    for i, c in enumerate(clips):
        print("[replay]   lane %d  y=%+.2f  %-20s %5.1f s  %s" % (i + 1, lane_y[i], c.name, c.T * dt, c.label))

    world = World(physics_dt=dt, rendering_dt=dt, stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    # no gravity, no colliders: the robots are posed, not simulated
    world.get_physics_context().set_gravity(0.0)
    tmp = Path(os.environ.get("VIZ_TMP", "/tmp")) / ("g1viz_%d" % os.getpid())
    tmp.mkdir(parents=True, exist_ok=True)

    # ground (visual only) + lights
    L = max(40.0, 3 * N * args.lane)
    checker_png(tmp / "checker.png")
    textured_quad(stage, "/World/Ground", tmp / "checker.png", (-L, -L, 0), (L, -L, 0), (L, L, 0), (-L, L, 0), repeat=L)
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(350.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(2200.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-55.0, 20.0, 35.0))

    # robots
    for i, c in enumerate(clips):
        prim = stage.DefinePrim("/World/Robot_%d" % i, "Xform")
        prim.GetReferences().AddReference(args.usd)
    # labels: a card above each lane facing +x (towards the default camera)
    for i, c in enumerate(clips):
        png = tmp / ("label_%d.png" % i)
        png_card("%d  %s" % (i + 1, LABELS.get(c.name, c.name)), png)
        w, z, x = 0.94 * args.lane, 2.0, -1.2
        h = w / 8
        y = lane_y[i]
        lab = textured_quad(stage, "/World/Label_%d" % i, png, (x, y - w / 2, z), (x, y + w / 2, z), (x, y + w / 2, z + h), (x, y - w / 2, z + h), emissive=1.0)
        lab.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)

    world.reset()
    art = Articulation(prim_paths_expr="/World/Robot_.*", name="g1_view")
    art.initialize()
    dof = list(art.dof_names)
    print("[replay] robot dofs (%d): %s" % (len(dof), dof))
    for c in clips:
        miss = c.map_joints(dof)
        if miss:
            print("[replay] WARNING %s: clip joints not in the robot: %s" % (c.name, miss))
    # robots order: Articulation view sorts prim paths -> map by path
    paths = list(art.prim_paths)
    import re
    order = [int(re.search(r"/World/Robot_(\d+)", p).group(1)) for p in paths]
    art.set_enabled_self_collisions(np.zeros(N, bool))
    kp = np.full((N, len(dof)), 4000.0)
    try:
        art.set_gains(kps=kp, kds=np.full_like(kp, 100.0))
    except Exception as e:
        print("[replay] set_gains failed (drives keep the asset values):", e)

    # hand colouring: bind a red material on the hand / wrist link visuals (meshes under prims whose name has hand / wrist_pitch / wrist_yaw)
    red = color_material(stage, "/World/Looks/HandRed", (1.0, 0.05, 0.05))
    hand_meshes = []
    for i in range(N):
        lst = []
        for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot_%d" % i)):
            if p.GetName() == "visuals" and any(k in p.GetParent().GetName() for k in ("hand", "wrist_pitch", "wrist_yaw")):
                lst.append(p)
        hand_meshes.append(lst)
    if os.environ.get("VIZ_DUMP"):
        for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot_0")):
            if "visuals" in str(p.GetPath()) and ("hand" in str(p.GetPath()) or "wrist" in str(p.GetPath())):
                print("[prim]", p.GetPath(), p.GetTypeName())
    print("[replay] hand prims per robot: %s" % [len(x) for x in hand_meshes])
    hand_red = [False] * N

    def set_hand(i, on):
        if hand_red[i] == on:
            return
        hand_red[i] = on
        for p in hand_meshes[i]:
            api = UsdShade.MaterialBindingAPI(p)
            if on:
                api.Bind(red, UsdShade.Tokens.strongerThanDescendants)
            else:
                api.UnbindAllBindings()

    # camera framing all lanes
    from isaacsim.core.utils.viewports import set_camera_view
    span = (N - 1) * args.lane + 3.0
    dist = max(6.0, span / (2 * math.tan(math.radians(27))))              # Kit's default perspective camera: ~54 deg horizontal fov
    eye = np.array([dist * math.cos(math.radians(20)), -dist * 0.12, dist * math.sin(math.radians(20)) + 0.7])
    set_camera_view(eye=eye, target=np.array([0.0, 0.0, 0.7]), camera_prim_path="/OmniverseKit_Persp")
    try:
        from omni.kit.viewport.utility import get_active_viewport
        vp = get_active_viewport()
        if vp is not None:
            vp.resolution = (args.width, args.height)
    except Exception as e:
        print("[replay] viewport resolution not set:", e)
    print("[replay] camera eye %s -> target (0,0,0.7); stream %s signal %d media %d  %dx%d" % (np.round(eye, 1), args.public_ip, args.signal_port, args.media_port, args.width, args.height))

    zero = np.zeros((N, len(dof)))
    zero6 = np.zeros((N, 3))

    def pose(k_by_clip):
        pos = np.zeros((N, 3)); quat = np.zeros((N, 4)); q = np.zeros((N, len(dof)))
        for row, ci in enumerate(order):
            c = clips[ci]
            p, qq, qj = c.frame(k_by_clip[ci], dof, np.array([0.0, lane_y[ci]]))
            pos[row], quat[row], q[row] = p, qq, qj
        return pos, quat, q

    def apply(k_by_clip):
        pos, quat, q = pose(k_by_clip)
        art.set_world_poses(pos, quat)
        art.set_joint_positions(q)
        art.set_joint_velocities(zero)
        art.set_joint_position_targets(q)
        try:
            art.set_linear_velocities(zero6); art.set_angular_velocities(zero6)
        except Exception:
            pass

    force_hand = bool(os.environ.get("VIZ_FORCE_HAND"))      # test only: lane 3 hands red all the time
    caps = sorted(args.capture_at) if args.capture else []
    ncap = 0
    t_start = time.perf_counter()
    last_k = -1
    world.play()
    frames = 0
    while app.is_running():
        t_wall = (time.perf_counter() - t_start) * args.speed + args.t0
        tl = t_wall % loop_T
        k = int(tl / dt)
        ks = []
        for c in clips:
            if args.repeat:
                cyc = c.T * dt + args.pause
                n_full = int(loop_T / cyc + 1e-9)
                kc = int((tl % cyc) / dt) if tl < n_full * cyc else c.T - 1
            else:
                kc = k
            ks.append(min(kc, c.T - 1))
        apply(ks)
        for i, c in enumerate(clips):
            set_hand(i, bool(c.hand[ks[i]]) or (force_hand and i == 2))
        world.step(render=True)
        frames += 1
        if frames == 1:
            print("[replay] streaming; first frame rendered")
        if caps and ncap < len(caps) and time.perf_counter() - t_start >= caps[ncap]:
            from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
            out = "%s_%d.png" % (str(Path(args.capture).with_suffix("")), ncap)
            capture_viewport_to_file(get_active_viewport(), out)
            for _ in range(10):
                app.update()
            print("[replay] captured %s (loop time %.1f s, frame %d)" % (out, tl, k))
            ncap += 1
        if args.exit_after and time.perf_counter() - t_start > args.exit_after:
            break
    print("[replay] done, %d frames, %.1f fps" % (frames, frames / max(1e-6, time.perf_counter() - t_start)))


main()
app.close()
