"""The 3D view's data, built in the simulator's main thread: the scene and robot meshes (once), the moving bodies' poses (every
published step), the cameras' depth as coloured points in the world (every sensor frame), and the simulation-only door tool.

Ground truth on purpose: the 3D view shows where things ARE (body poses from PhysX, camera points placed with the camera's true pose),
so what the robot believes (the estimated pose, its map) can be judged against it. The page labels it that way.
"""

from __future__ import annotations

import math
import struct

import numpy as np

from humanoid_arc_bme.isaac.ui import geometry as GEO

POINT_STRIDE = {"d435": 4, "head_rgbd": 6}       # pixels: every n-th row and column of each depth image becomes a point
LIDAR_POINTS = 12000                              # at most this many lidar returns per scan go to the page
DOOR_SPEED = 1.2                                  # rad/s: how fast the door tool swings a panel (a person opening a door calmly)


class View3D:
    def __init__(self, bench):
        import omni.usd

        self.b = bench
        stage = omni.usd.get_context().get_stage()
        robot_root = bench.robot.prim_path
        self.doors = {}                                                  # id -> {"art", "root", "limits", "target"}
        for o in bench.man["objects"]:
            if o["class"] != "door":
                continue
            root = f"/World/Scene{o['prim_path'][len('/World'):]}/asset"
            lim = next((j["limits"] for j in o.get("joints", []) if j.get("child") == "panel"), [0.0, math.radians(100.0)])
            self.doors[o["id"]] = {"root": root, "limits": [float(lim[0]), float(lim[1])], "art": None, "target": None, "state": o.get("door", {}).get("state")}
        self._arts = [(robot_root, None)] + [(d["root"], k) for k, d in self.doors.items()]
        names = set(bench.robot.art.body_names)
        dynamic = lambda path: (path.startswith(robot_root + "/") and path.rsplit("/", 1)[-1] in names) or \
            any(path.startswith(d["root"] + "/") and path.endswith("/panel") for d in self.doors.values())          # noqa: E731
        from pxr import UsdGeom

        shell = stage.GetPrimAtPath(f"{robot_root}/torso_link/visuals/head_link")     # hidden from the sensors with a lidar (sensors.py), not from the view
        hidden = bool(shell) and UsdGeom.Imageable(shell).GetVisibilityAttr().Get() == UsdGeom.Tokens.invisible      # (no lidar: not hidden, and an instance proxy cannot be edited)
        if hidden:
            UsdGeom.Imageable(shell).MakeVisible()
        try:
            parts = GEO.extract(stage, ["/World/Scene", robot_root], robot_root=robot_root, dynamic=dynamic)
        finally:
            if hidden:
                UsdGeom.Imageable(shell).MakeInvisible()
        self.bodies = sorted({p["body"] for p in parts if p["body"] is not None})
        self.geometry = GEO.pack(parts, self.bodies)
        self.geometry_info = {"parts": len(parts), "bodies": len(self.bodies), "triangles": int(sum(len(p["triangles"]) for p in parts)), "bytes": len(self.geometry)}

    # ------------------------------------------------------------------ poses
    def _door_art(self, d: dict):
        if d["art"] is None:
            from isaacsim.core.prims import Articulation

            d["art"] = Articulation(prim_paths_expr=d["root"], name="ui_door_" + d["root"].split("/")[-2])
            d["art"].initialize()
        return d["art"]

    def poses(self) -> list:
        """[x, y, z, qw, qx, qy, qz] per body of `self.bodies`, rounded (mm, 1e-4): what the page applies to the meshes."""
        out = {}
        for root, door in self._arts:
            try:
                art = self.b.robot.art if door is None else self._door_art(self.doors[door])
                tr = np.asarray(art._physics_view.get_link_transforms())[0]
            except Exception:  # noqa: BLE001 - a body without a pose keeps its last one on the page
                continue
            for name, t in zip(art.body_names, tr):
                out[name if door is None else f"{door}/{name}"] = [round(float(t[0]), 4), round(float(t[1]), 4), round(float(t[2]), 4),
                                                                   round(float(t[6]), 4), round(float(t[3]), 4), round(float(t[4]), 4), round(float(t[5]), 4)]
        res = []
        for path in self.bodies:
            name = path.rsplit("/", 1)[-1]
            door = next((k for k, d in self.doors.items() if path.startswith(d["root"] + "/")), None)
            res.append(out.get(name if door is None else f"{door}/{name}"))
        return res

    # ------------------------------------------------------------------ camera points
    def points(self) -> bytes:
        """The cameras' newest depth images as points in the world, placed with the cameras' TRUE poses, coloured by their RGB.
        The newest lidar scan is added (index 2), placed with the pose the scan was traced from. Binary: uint32 count, then int16
        x, y, z in millimetres, then uint8 r, g, b, uint8 sensor index (0 = D435, 1 = head camera, 2 = lidar)."""
        rig = self.b.rig
        xyz, rgb, cam_i = [], [], []
        for k, (name, c) in enumerate(rig.cam.items()):
            d, col = c["depth"], c["rgb"]
            if d is None:
                continue
            s, K = POINT_STRIDE.get(name, 6), c["K"]
            dd = d[::s, ::s]
            v, u = np.mgrid[0:d.shape[0]:s, 0:d.shape[1]:s]
            ok = np.isfinite(dd) & (dd > 0)
            z = dd[ok]
            x, y = (u[ok] - K.cx) / K.fx * z, (v[ok] - K.cy) / K.fy * z
            p, R = rig.frame_world_pose(c["prim"])                         # USD camera prim: x right, y up, looking along -z
            w = np.stack([x, -y, -z], axis=1) @ R.T + p
            xyz.append(w)
            rgb.append(col[::s, ::s][ok] if col is not None else np.full((len(z), 3), 180, np.uint8))
            cam_i.append(np.full(len(z), k, np.uint8))
        raw, sp = rig.lidar_raw(), rig.lidar_scan_pose()
        if raw is not None and sp is not None:
            w = raw[0][:: max(1, len(raw[0]) // LIDAR_POINTS)] @ sp[1].T + sp[0]
            xyz.append(w)
            rgb.append(np.full((len(w), 3), 200, np.uint8))
            cam_i.append(np.full(len(w), 2, np.uint8))
        if not xyz:
            return struct.pack("<I", 0)
        w = np.clip(np.round(np.concatenate(xyz) * 1000.0), -32767, 32767).astype("<i2")
        c = np.concatenate([np.concatenate(rgb).astype(np.uint8), np.concatenate(cam_i)[:, None]], axis=1)
        return struct.pack("<I", len(w)) + w.tobytes() + c.tobytes()

    # ------------------------------------------------------------------ the door tool (simulation only)
    def door_info(self) -> list:
        out = []
        for k, d in self.doors.items():
            try:
                q = float(np.asarray(self._door_art(d).get_joint_positions())[0][0])
            except Exception:  # noqa: BLE001
                q = None
            out.append({"id": k, "angle_deg": None if q is None else round(math.degrees(q), 1), "moving": d["target"] is not None,
                        "open_deg": round(math.degrees(max(d["limits"], key=abs)), 1)})
        return out

    def set_door(self, door_id: str, open_: bool) -> dict:
        d = self.doors.get(door_id)
        if d is None:
            return {"ok": False, "error": "no such door"}
        d["target"] = 0.9 * max(d["limits"], key=abs) if open_ else 0.0            # 90 % of the hinge range: never pressed into its stop
        return {"ok": True, "door": door_id, "target_deg": round(math.degrees(d["target"]), 1)}

    def step(self, dt: float) -> None:
        """Swing the doors the tool was asked to move toward their targets (kinematically: position set, velocity zero)."""
        for d in self.doors.values():
            if d["target"] is None:
                continue
            art = self._door_art(d)
            q = float(np.asarray(art.get_joint_positions())[0][0])
            step = max(-DOOR_SPEED * dt, min(DOOR_SPEED * dt, d["target"] - q))
            art.set_joint_positions(np.array([[q + step]]))
            art.set_joint_velocities(np.zeros((1, 1)))
            if abs(d["target"] - q - step) < 1e-3:
                d["target"] = None
