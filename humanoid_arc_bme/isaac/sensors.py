"""The simulated G1's sensors, built from config/sensor_mounts.yaml: two RealSense-like RGB-D cameras, a Mid-360-like RTX lidar
and its IMU. Needs Kit.

    app = make_app(..., lidar=True)                       # Kit must know the lidar profile folder at start-up
    world = World(physics_dt=1 / 200, rendering_dt=SensorRig.slice_dt_of(mounts))   # one render = one lidar slice
    rig = SensorRig(robot_prim_path, mounts, world)       # before world.reset(); cameras and lidar are children of the asset's own frames
    rig.start(robot.art)                                  # after world.reset()
    sim = G1Sim(world, robot, controller=..., rig=rig)    # sim.step() = one lidar slice: physics steps, IMU samples, one render
    rig.depth("d435") / rig.rgb("head_rgbd") / rig.lidar_frame() / rig.lidar_raw() / rig.imu_samples()

Time base. The app renders every `slice_dt` (a frame in `subframes` slices); the cameras are read on the last slice only. The lidar
(Isaac 6: an OmniLidar prim built from the JSON profile, `isaac/lidar_omni.py`) accumulates whole scans: every render returns the newest
COMPLETE scan, so a new scan arrives every `subframes` renders and is taken once, by its timestamp. Each point keeps its own time
(scan start + its offset). Measured on 6.0.1 (2026-11-22, house3-001208): with accumulateOutputs off the per-render output covered only
50 or 250 of the scan's 500 ticks per 100 ms (the model skips ticks between renders), so partial scans are not used. Consequence: the
points of one scan are traced from the pose at one render, not from the pose at their own fire time (at 0.2 m/s at most 2 cm of the
real unit's motion distortion is missing). The pattern approximates the Mid-360 (isaac/lidar_profiles); the depth error model is the
stack's own `DepthNoise`.
"""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import numpy as np

from humanoid_arc_bme.isaac.robot import quat_rotate_inv
from humanoid_arc_bme.onboard.geometry import quat_to_matrix  # noqa: F401  ((w, x, y, z), body -> world; re-exported)
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame
from humanoid_arc_bme.onboard.pipeline.perception.lidar import LidarFrame
from humanoid_arc_bme.onboard.pipeline.perception.sensing import apply_depth_noise
from humanoid_arc_bme.isaac.lidar_raycast import sensor_to_body
from humanoid_arc_bme.onboard.sensors import mounts as MT

PROFILES = Path(__file__).resolve().parent / "lidar_profiles"
GRAVITY = 9.81


def spherical_to_xyz(az_deg, el_deg, dist) -> np.ndarray:
    """Lidar returns (azimuth about +z from +x, elevation above the xy plane, range) -> (N, 3) in the sensor frame (x forward, z up)."""
    az, el, d = np.radians(az_deg), np.radians(el_deg), np.asarray(dist, float)
    return np.stack([d * np.cos(el) * np.cos(az), d * np.cos(el) * np.sin(az), d * np.sin(el)], axis=-1)


def rtx_lidar_available() -> bool:
    """Does this Isaac Sim have the RTX lidar the rig uses (isaacsim.sensors.experimental.rtx, Isaac Sim 6; Isaac Sim 5.x has not)?"""
    try:
        return importlib.util.find_spec("isaacsim.sensors.experimental.rtx") is not None
    except (ImportError, ValueError):
        return False


class SensorRig:
    def __init__(self, robot_prim_path: str, mounts: MT.Mounts, world, seed: int = 0, cameras: tuple = ("d435", "head_rgbd"), lidar: bool = True,
                 segmentation: bool = False):
        lidar = lidar and os.environ.get("HUMANOID_ARC_SIM_LIDAR", "1") != "0"   # 0 = no lidar, whatever the Isaac version
        raycast = lidar and not rtx_lidar_available()                 # Isaac Sim 5.x: the PhysX raycast Mid-360 (isaac/lidar_raycast.py, sim only)
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom

        self.m, self.world, self.rng = mounts, world, np.random.default_rng(seed)
        stage = omni.usd.get_context().get_stage()
        self.robot_path = robot_prim_path
        lc = mounts.raw["lidar"]
        self.frame_dt, self.nsub = 1.0 / lc["rate_hz"], int(lc["subframes"])
        self.slice_dt = self.frame_dt / self.nsub
        self._rep, self.cam, self.faults = rep, {}, {}
        for name in cameras:
            f, c = mounts.frame(name), mounts.raw["cameras"][name]
            if f["asset_frame"]:                                       # Unitree's own frame in the asset: the camera sits exactly on it
                base = f"{robot_prim_path}/{f['parent']}/{f['asset_frame']}"
                if not stage.GetPrimAtPath(base):
                    raise RuntimeError(f"asset has no frame {base}")
            else:                                                      # a mount the asset does not have: a new frame under the parent link
                base = f"{robot_prim_path}/{f['parent']}/{name}_mount"
                parent_w = UsdGeom.Xformable(stage.GetPrimAtPath(f"{robot_prim_path}/{f['parent']}")).ComputeLocalToWorldTransform(0)
                pelvis_w = UsdGeom.Xformable(stage.GetPrimAtPath(f"{robot_prim_path}/pelvis")).ComputeLocalToWorldTransform(0)
                R = MT.link_rotation_for_pitch(f["pitch_down_deg"])
                T_pelvis = Gf.Matrix4d(Gf.Matrix3d(*R.T.flatten().tolist()), Gf.Vec3d(*map(float, f["xyz_pelvis"])))    # USD: row vectors
                local = T_pelvis * pelvis_w * parent_w.GetInverse()
                x = UsdGeom.Xform.Define(stage, base)
                x.ClearXformOpOrder()
                x.AddTransformOp().Set(local)
            cam = UsdGeom.Camera.Define(stage, f"{base}/camera")
            K = mounts.intrinsics(name)
            ap = 20.955
            cam.CreateHorizontalApertureAttr(ap)
            cam.CreateVerticalApertureAttr(ap * K.height / K.width)
            cam.CreateFocalLengthAttr(K.fx * ap / K.width)
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100.0))
            xf = UsdGeom.Xformable(cam.GetPrim())
            xf.ClearXformOpOrder()
            q = MT.quat_of(MT.USD_CAMERA_IN_LINK)
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q[0], q[1], q[2], q[3]))
            rp = rep.create.render_product(str(cam.GetPath()), (K.width, K.height))
            a_rgb, a_d = rep.AnnotatorRegistry.get_annotator("rgb"), rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            a_rgb.attach([rp])
            a_d.attach([rp])
            a_seg = None
            if segmentation:                                           # ground-truth labels (simulation only): a stand-in detector reads them
                a_seg = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
                a_seg.attach([rp])
            self.cam[name] = {"prim": str(cam.GetPath()), "rp": rp, "rgb_a": a_rgb, "depth_a": a_d, "seg_a": a_seg, "K": K, "cfg": c,
                              "pose": mounts.camera_pose(name, "sim"), "rgb": None, "depth": None, "depth_true": None, "seg": None, "stamp": -math.inf}
        # The asset's head shell is one closed visual mesh around the lidar and the D435 frames. RTX lidar rays do not cull back faces, so
        # the shell swallowed every ray above about 7 degrees (measured). The real unit looks out through the head's openings; how much
        # of its field of view the real shell clips is UNMEASURED. Here the shell is hidden from all sensors WHEN THERE IS A LIDAR. Hiding is
        # renderer-wide: it also hides the head from every other camera, so the recorder's video showed a robot with no head (measured
        # 2026-12-15: the camera-only rig of Isaac Sim 5.1, no lidar, hid it for nothing). Camera-only rig: the shell stays.
        if lidar and not raycast:
            inst = stage.GetPrimAtPath(f"{robot_prim_path}/torso_link/visuals")
            if inst and inst.IsInstance():
                inst.SetInstanceable(False)                            # the visuals are instanced: un-instance to edit one child
            shell = stage.GetPrimAtPath(f"{robot_prim_path}/torso_link/visuals/head_link")
            if shell:
                UsdGeom.Imageable(shell).MakeInvisible()
        self.lidar = None
        if raycast:
            from humanoid_arc_bme.isaac.lidar_raycast import RaycastLidar

            lf = mounts.frame("mid360")
            mount = os.environ.get("HUMANOID_ARC_LIDAR_MOUNT", "inverted")
            if mount not in ("inverted", "upright"):
                raise ValueError(f"HUMANOID_ARC_LIDAR_MOUNT must be inverted|upright, not {mount!r}")
            rc = RaycastLidar(robot_prim_path, int(os.environ.get("HUMANOID_ARC_LIDAR_RAYS", lc.get("raycast_rays", 6000))), lc["min_range_m"], lc["max_range_m"],
                              float(lc.get("raycast_budget_ms", 12.0)) * 1e-3, tuple(lc["vfov_deg"]))
            self.lidar = {"prim": f"{robot_prim_path}/{lf['parent']}/{lf['asset_frame']}", "sensor": None, "caster": rc, "cfg": lc, "pose": mounts.lidar_pose("sim"),
                          "scan_s": self.frame_dt, "mount": mount, "R_mount": np.diag([1.0, -1.0, -1.0]) if mount == "inverted" else np.eye(3), "frame": None, "poses": [],
                          "scan_pose": None, "raw": None, "stamp": -math.inf, "render_time_ns": []}
            print(f"[sensors] no RTX lidar in this Isaac Sim: PhysX raycast Mid-360 ({rc.n} rays / frame, budget {rc.budget * 1e3:.0f} ms, mount {mount})", flush=True)
        elif lidar:
            from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor

            from humanoid_arc_bme.isaac.lidar_omni import apply_to_prim, load_profile, omnilidar_attributes

            lf = mounts.frame("mid360")
            path = f"{robot_prim_path}/{lf['parent']}/{lf['asset_frame']}/lidar"
            profile = load_profile(lc["profile"])
            attrs, schemas = omnilidar_attributes(profile)
            scan_hz = float(profile["profile"]["scanRateBaseHz"])
            lid = Lidar(path, accumulate_outputs=True, aux_output_level="BASIC", tick_rate=scan_hz)    # tickRate must equal the scan rate
            prim = stage.GetPrimAtPath(path)
            apply_to_prim(prim, attrs, schemas)
            UsdGeom.Xformable(prim).ClearXformOpOrder()               # identity in the asset's lidar frame (x forward, z up)
            # The REAL Mid-360 on our G1 is mounted INVERTED (user, 2026-11-26): upside down in the head, vertical FOV about -52..+7 deg instead of
            # the upright -7..+52. Default "inverted" = roll 180 deg about the lidar's x axis inside mid360_link; HUMANOID_ARC_LIDAR_MOUNT=upright
            # (or run_scenarios --lidar-mount upright) = the asset's/old geometry. lidar_raw() stays in the (rolled) sensor frame, as the real
            # driver delivers it; lidar_frame() (the stack's body-frame points) undoes the roll first (= a correct extrinsic on the robot side).
            mount = os.environ.get("HUMANOID_ARC_LIDAR_MOUNT", "inverted")
            if mount not in ("inverted", "upright"):
                raise ValueError(f"HUMANOID_ARC_LIDAR_MOUNT must be inverted|upright, not {mount!r}")
            if mount == "inverted":
                UsdGeom.Xformable(prim).AddRotateXOp().Set(180.0)
            R_mount = np.diag([1.0, -1.0, -1.0]) if mount == "inverted" else np.eye(3)
            sensor = LidarSensor(lid, annotators=["generic-model-output"])
            self.lidar = {"prim": path, "sensor": sensor, "cfg": lc, "pose": mounts.lidar_pose("sim"), "scan_s": 1.0 / scan_hz, "mount": mount, "R_mount": R_mount, "frame": None, "poses": [], "scan_pose": None,
                          "raw": None, "stamp": -math.inf, "render_time_ns": []}
        ic = mounts.raw["imu"]
        self.imu_cfg = ic
        self._gyro_bias = self.rng.normal(0.0, ic["gyro_bias_rad_s"], 3)
        self._accel_bias = self.rng.normal(0.0, ic["accel_bias_m_s2"], 3)
        self._imu: list = []
        self._imu_prev_v = None
        self.art = None
        self._slice = 0

    @staticmethod
    def slice_dt_of(mounts: MT.Mounts) -> float:
        """The rendering period the World must be created with: one lidar slice."""
        return 1.0 / mounts.raw["lidar"]["rate_hz"] / int(mounts.raw["lidar"]["subframes"])

    # ------------------------------------------------------------------ set-up
    def start(self, art) -> None:
        """`art`: the robot's Articulation (isaacsim.core.prims), initialised. Link poses and velocities are read from PhysX through
        it: an articulation link has no rigid-body view of its own, and USD transforms are not a reliable source while simulating."""
        import omni.usd
        from pxr import UsdGeom

        physics_dt = self.world.get_physics_dt()
        if abs(self.slice_dt / physics_dt - round(self.slice_dt / physics_dt)) > 1e-6:
            raise RuntimeError("a lidar slice must be a whole number of physics steps")
        if abs(self.world.get_rendering_dt() - self.slice_dt) > 1e-9:  # changing it now would invalidate every physics view (measured)
            raise RuntimeError(f"create the World with rendering_dt={self.slice_dt} (one render = one lidar slice); it is {self.world.get_rendering_dt()}")
        self.art = art
        names = list(art.body_names)
        stage = omni.usd.get_context().get_stage()
        self._static = {}                                              # sensor prim -> (link index, local position, local rotation) fixed in its link
        paths = [c["prim"] for c in self.cam.values()] + ([self.lidar["prim"]] if self.lidar else [])
        lf = self.m.frame("mid360")
        self._imu_frame = f"{self.robot_path}/{lf['parent']}/{lf['asset_frame']}"
        for path in paths + [self._imu_frame] + [f"{self.robot_path}/{n}" for n in ("pelvis", "torso_link")]:
            link = path[len(self.robot_path) + 1:].split("/")[0]
            m_p = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
            m_l = UsdGeom.Xformable(stage.GetPrimAtPath(f"{self.robot_path}/{link}")).ComputeLocalToWorldTransform(0)
            rel = m_p * m_l.GetInverse()                              # both read from USD at the same instant: only the ratio is used
            R = np.array([[rel[j][i] for j in range(3)] for i in range(3)])
            self._static[path] = (names.index(link), np.array(rel.ExtractTranslation()), R)

    def _link_state(self, idx: int):
        """(position, quaternion wxyz, linear velocity, angular velocity) of a robot link in the world, from PhysX."""
        tr = np.asarray(self.art._physics_view.get_link_transforms())[0][idx]
        ve = np.asarray(self.art._physics_view.get_link_velocities())[0][idx]
        return tr[:3].astype(float), np.array([tr[6], tr[3], tr[4], tr[5]], float), ve[:3].astype(float), ve[3:].astype(float)

    def frame_world_pose(self, prim_path: str) -> tuple[np.ndarray, np.ndarray]:
        """(position, rotation matrix) of a sensor frame in the world (ground truth: for checks and scoring, never for the stack)."""
        idx, p_l, R_l = self._static[prim_path]
        p, q, _, _ = self._link_state(idx)
        R = quat_to_matrix(q)
        return p + R @ p_l, R @ R_l

    def usd_pose(self, prim_path: str) -> tuple[np.ndarray, np.ndarray]:
        """(position, rotation matrix) of a prim as authored in USD (the robot's default pose before simulation starts)."""
        import omni.usd
        from pxr import UsdGeom

        m = UsdGeom.Xformable(omni.usd.get_context().get_stage().GetPrimAtPath(prim_path)).ComputeLocalToWorldTransform(0)
        return np.array(m.ExtractTranslation()), np.array([[m[j][i] for j in range(3)] for i in range(3)])     # USD stores row vectors

    # ------------------------------------------------------------------ per lidar slice (one stepped and rendered app update)
    def steps_per_slice(self, physics_dt: float) -> int:
        return max(1, round(self.slice_dt / physics_dt))

    def before_render(self) -> None:
        self._slice += 1

    def after_render(self, t: float) -> bool:
        """After the app update, at simulation time `t`: collect the lidar slice and, on the last slice, the frame. True = new frame.
        The cameras render on every slice (switching a render product off and on stalls Kit for about 100 ms: measured) and are
        read on the last one."""
        last = self._slice % self.nsub == 0
        if self.lidar is not None:
            self.lidar["poses"] = (self.lidar["poses"] + [(t, self.frame_world_pose(self.lidar["prim"]))])[-8:]
            if self.lidar["sensor"] is not None:
                self._read_lidar()
            elif last:
                self._scan_raycast(t)                                  # PhysX raycast: one scan per frame, at the frame's pose
        if not last:
            return False
        for name, c in self.cam.items():
            self._read_camera(name, c, t)
        return True

    # ------------------------------------------------------------------ cameras
    def _read_camera(self, name: str, c: dict, t: float) -> None:
        if self.faults.get(f"{name}_stale"):
            return                                                     # the driver stopped delivering: the old frame and stamp stay
        rgba, d = c["rgb_a"].get_data(), c["depth_a"].get_data()
        if d is None or getattr(d, "size", 0) == 0:
            return
        d = np.asarray(d, dtype=np.float32).reshape(c["K"].height, c["K"].width)
        c["depth_true"] = d.copy()
        cfg = c["cfg"]
        out = apply_depth_noise(d, self.m.depth_noise(), self.rng)
        with np.errstate(invalid="ignore"):
            out[np.isfinite(d) & (d < cfg["min_range_m"])] = np.nan      # nearer than the stereo pair resolves: no depth
            out[np.isfinite(d) & (d > cfg["max_range_m"])] = np.inf
        if self.faults.get(f"{name}_dropout"):
            out[:] = np.nan                                            # covered or failed imager: every pixel invalid
        c["depth"], c["stamp"] = out, t
        if rgba is not None and getattr(rgba, "size", 0):
            img = np.asarray(rgba).reshape(c["K"].height, c["K"].width, -1)[:, :, :3]
            c["rgb"] = self._auto_exposure(c, img)
        if c["seg_a"] is not None:
            sd = c["seg_a"].get_data()
            if sd is not None and getattr(sd.get("data"), "size", 0):
                labels = {int(k): v.get("class", "") for k, v in sd["info"]["idToLabels"].items()}
                c["seg"] = (np.asarray(sd["data"]).reshape(c["K"].height, c["K"].width).astype(np.int32),
                            {k: v for k, v in labels.items() if "#" in v})      # only objects labelled `<word>#<object id>` by scene.load_scene

    AE_TARGET, AE_MAX_GAIN, AE_SMOOTH = 105.0, 8.0, 0.3        # GUESS: a RealSense auto-exposure holds the mean grey level near mid-range

    def _auto_exposure(self, c: dict, img: np.ndarray) -> np.ndarray:
        """The cameras auto-expose like the real ones: one gain per frame brings the mean level to AE_TARGET (never darkens), smoothed over
        frames. Scenes lit for the eye ("evening" preset) otherwise give black images that no detector can use."""
        mean = float(img.mean()) + 1e-3
        want = min(self.AE_MAX_GAIN, max(1.0, self.AE_TARGET / mean))
        g = c["ae_gain"] = c.get("ae_gain", want) * (1.0 - self.AE_SMOOTH) + want * self.AE_SMOOTH
        return np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)

    def segmentation(self, name: str = "d435"):
        """(ids (H, W) int32, {id: "<word>#<object id>"}) of the newest frame, or None. Ground truth: not available on a robot."""
        return self.cam[name]["seg"]

    def depth(self, name: str = "d435") -> DepthFrame | None:
        c = self.cam.get(name)          # a camera that this run did not create (e.g. --cameras d435 only) has no frames
        if c is None or c["depth"] is None:
            return None
        return DepthFrame(c["stamp"], c["depth"], c["K"], c["pose"], camera="down" if name == "d435" else name)

    def rgb(self, name: str = "d435"):
        c = self.cam.get(name)
        return None if c is None else c["rgb"]

    # ------------------------------------------------------------------ lidar
    def _read_lidar(self) -> None:
        """Take the newest complete scan once (a scan is returned by every render until the next one completes)."""
        from isaacsim.sensors.experimental.rtx import parse_generic_model_output_data

        L = self.lidar
        buf, _ = L["sensor"].get_data("generic-model-output")         # keep `buf` alive: the parsed struct points into it
        if buf is None or getattr(buf, "size", 0) == 0:
            return
        g = parse_generic_model_output_data(buf)
        n, ts = int(g.numElements), int(g.timestampNs)
        if n == 0 or not g.scanComplete or (L["render_time_ns"] and ts == L["render_time_ns"][-1]):
            return                                                     # nothing yet, or the scan already taken
        L["render_time_ns"] = (L["render_time_ns"] + [ts])[-8:]
        if self.faults.get("lidar_off"):
            return
        az, el, dist = np.array(g.x[:n], float), np.array(g.y[:n], float), np.array(g.z[:n], float)
        off = np.array(g.timeOffsetNs[:n], float) * 1e-9
        ok = (dist >= L["cfg"]["min_range_m"]) & (dist <= L["cfg"]["max_range_m"])
        dist = dist + self.rng.normal(0.0, L["cfg"]["range_noise_m"], n)
        pts, times = spherical_to_xyz(az[ok], el[ok], dist[ok]), ts * 1e-9 + off[ok]
        t_end = ts * 1e-9 + L["scan_s"]
        mid = ts * 1e-9 + L["scan_s"] / 2                              # the scan was traced around its middle: the TRUE sensor pose then
        L["scan_pose"] = min(L["poses"], key=lambda tp: abs(tp[0] - mid))[1] if L["poses"] else None     # (for checks, never for the stack)
        self._publish_lidar(pts, times, t_end)

    def _publish_lidar(self, pts, times, t_end: float) -> None:
        """The scan in the sensor frame -> raw() and the stack's body-frame LidarFrame (nominal mount, no deskew); both lidar backends end here."""
        L = self.lidar
        pose = L["pose"]
        L["raw"] = (pts, times, t_end)                                 # sensor frame, per-point time: what a driver hands to DLIO
        L["frame"] = LidarFrame(t_end, sensor_to_body(pts, L["R_mount"], quat_to_matrix(pose.quat), pose.position))
        L["stamp"] = t_end

    def _scan_raycast(self, t: float) -> None:
        """SIM ONLY (Isaac Sim 5.x): one Mid-360-like frame by PhysX raycasts from the lidar's current pose (isaac/lidar_raycast.py)."""
        L = self.lidar
        if self.faults.get("lidar_off"):
            return
        cfg = L["cfg"]
        p, R = L["poses"][-1][1]
        az, el, dist = L["caster"].scan(p, R, L["R_mount"])
        dist = dist + self.rng.normal(0.0, cfg["range_noise_m"], len(dist))
        ok = (dist >= cfg["min_range_m"]) & (dist <= cfg["max_range_m"])
        n = int(ok.sum())
        L["scan_pose"] = (p, R)
        self._publish_lidar(spherical_to_xyz(az[ok], el[ok], dist[ok]), t - L["scan_s"] + np.linspace(0.0, L["scan_s"], n, endpoint=False), t)

    def lidar_summary(self) -> str | None:
        return None if self.lidar is None or "caster" not in self.lidar else self.lidar["caster"].summary()

    def lidar_frame(self) -> LidarFrame | None:
        return None if self.lidar is None else self.lidar["frame"]

    def lidar_scan_pose(self):
        """(position, rotation matrix) of the lidar in the world when the newest scan was traced (ground truth, for checks only). A scan
        is delivered after it completes, so the sensor has moved since: comparing it with the CURRENT pose tilts it (measured: a
        standing robot's sway put far floor returns 4 cm off)."""
        return None if self.lidar is None else self.lidar["scan_pose"]

    def lidar_raw(self):
        """(points (N, 3) in the lidar frame, per-point times (N,), frame end time) of the newest frame, or None."""
        return None if self.lidar is None else self.lidar["raw"]

    # ------------------------------------------------------------------ IMU (at the lidar frame)
    def sample_imu(self, t: float, dt: float) -> None:
        idx, p_l, _ = self._static[self._imu_frame]
        _, q, lin, ang = self._link_state(idx)
        v = lin + np.cross(ang, quat_to_matrix(q) @ p_l)               # velocity of the IMU point (lever arm from the link origin)
        acc_w = np.zeros(3) if self._imu_prev_v is None else (v - self._imu_prev_v) / max(dt, 1e-6)
        self._imu_prev_v = v
        c = self.imu_cfg
        gyro = quat_rotate_inv(q, ang) + self._gyro_bias + self.rng.normal(0.0, c["gyro_noise_rad_s"], 3)
        accel = quat_rotate_inv(q, acc_w + np.array([0.0, 0.0, GRAVITY])) + self._accel_bias + self.rng.normal(0.0, c["accel_noise_m_s2"], 3)
        self._imu.append((t, gyro, accel))

    def imu_samples(self, clear: bool = True) -> list:
        """[(t, gyro (3) rad/s, specific force (3) m/s^2)] in the lidar frame's parent link axes since the last call."""
        out = self._imu
        if clear:
            self._imu = []
        return out
