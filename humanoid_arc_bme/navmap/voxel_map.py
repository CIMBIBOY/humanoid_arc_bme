"""Global voxel/height map: tiles of uint8 hit counts at 0.05 m x 0.05 m x vox_z, a 2D carve layer and a trail layer.
numpy only. Inputs are points already in the body or map frame; the sensor geometry is never assumed."""
from __future__ import annotations
import hashlib
import json
import math
import os
import time
import uuid
import numpy as np
from .config import NavMapConfig
from .trav import TravGrid, classify, _shift
from .levelling import to_rotation, fit_floor_plane, level_rotation, rot_between

FORMAT_VERSION = 1
BUILDER_VERSION = "navmap-1"


class MapFormatError(Exception):
    """A map file is corrupt, truncated, the wrong version or missing parts. The caller keeps its previous map."""


def pose_to_T(pose) -> np.ndarray:
    p = np.asarray(pose, dtype=np.float64)
    if p.shape == (4, 4):
        return p
    if p.shape == (4,):
        x, y, z, yaw = p
    elif p.shape == (3,):
        x, y, yaw = p
        z = 0.0
    else:
        raise ValueError("pose must be (x,y,z,yaw), (x,y,yaw) or 4x4")
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1.0]])


class GlobalMap:
    def __init__(self, cfg: NavMapConfig | None = None):
        self.cfg = cfg or NavMapConfig()
        c = self.cfg
        self.T = c.tile_cells
        self.NZ = int(round((c.z_max - c.z_min) / c.vox_z))
        self.tiles: dict = {}
        self.carve: dict = {}
        self.trail: dict = {}
        self._ref_sum = 0.0
        self._ref_n = 0
        self.meta = {"map_id": str(uuid.uuid4()), "created": time.time(), "mount": c.mount, "resolution": c.resolution,
                     "frame": "gmap", "builder_version": BUILDER_VERSION, "floor_policy": c.floor_policy, "notes": ""}

    # ------------------------------------------------------------------ integration
    def _tile(self, store, key, shape, dtype, fill=0):
        a = store.get(key)
        if a is None:
            a = np.full(shape, fill, dtype)
            store[key] = a
        return a

    def _groups(self, ix, iy):
        T = self.T
        ti, tj = ix // T, iy // T
        comb = (ti.astype(np.int64) + 1_000_000) * 4_000_000 + (tj.astype(np.int64) + 1_000_000)
        order = np.argsort(comb, kind="stable")
        cs = comb[order]
        cuts = np.flatnonzero(np.diff(cs)) + 1
        for seg in np.split(order, cuts):
            yield (int(ti[seg[0]]), int(tj[seg[0]])), seg

    def _add_hits(self, ix, iy, kz, depth_flag: bool):
        T, NZ = self.T, self.NZ
        for key, sel in self._groups(ix, iy):
            arr = self._tile(self.tiles, key, (T, T, NZ), np.uint8)
            flat = ((iy[sel] - key[1] * T) * T + (ix[sel] - key[0] * T)) * NZ + kz[sel]
            u, cnt = np.unique(flat, return_counts=True)
            a = arr.reshape(-1)
            cur = a[u]
            a[u] = np.minimum(127, (cur & 127).astype(np.int32) + cnt).astype(np.uint8) | (cur & 128) | (128 if depth_flag else 0)

    def _add_carve(self, ix, iy):
        T = self.T
        for key, sel in self._groups(ix, iy):
            arr = self._tile(self.carve, key, (T, T), np.uint8)
            flat = (iy[sel] - key[1] * T) * T + (ix[sel] - key[0] * T)
            u = np.unique(flat)
            a = arr.reshape(-1)
            a[u] = np.minimum(255, a[u].astype(np.int32) + 1).astype(np.uint8)

    def integrate(self, points_body, pose, source="lidar", sensor_origin_body=(0.0, 0.0, 0.0), mask=None, max_rays=2000,
                  floor_z_under_robot=None):
        """DEPRECATED (yaw-only): `pose` is (x,y,yaw), (x,y,z,yaw) or a 4x4; a 3/4-element pose DISCARDS roll and pitch, so any tilt of the
        sensor/body (inverted mount pitch, waist lean, walking sway) smears the floor into several z layers that rotate with the heading.
        Kept only for callers that pass gravity-levelled points. Use `integrate_posed` (full rotation, optional per-frame levelling)."""
        t0 = time.perf_counter()
        p = np.asarray(points_body, dtype=np.float64).reshape(-1, 3)
        n_in = len(p)
        p = p[np.isfinite(p).all(axis=1)]
        if mask is not None:
            p = mask.filter(p)
        so = np.asarray(sensor_origin_body, dtype=np.float64)
        r = np.linalg.norm(p - so, axis=1)
        lo, hi = self.cfg.lidar_range if source == "lidar" else self.cfg.depth_range
        p = p[(r >= lo) & (r <= hi)]
        Tm = pose_to_T(pose)
        pm = p @ Tm[:3, :3].T + Tm[:3, 3]
        om = Tm[:3, :3] @ so + Tm[:3, 3]
        fz = float(floor_z_under_robot) if floor_z_under_robot is not None else float(Tm[2, 3]) - self.cfg.body_origin_height_m
        st = self.integrate_map_frame(pm, om, source, fz, None, max_rays)
        st["n_in"] = n_in
        st["t_ms"] = (time.perf_counter() - t0) * 1e3
        return st

    def integrate_posed(self, points, position, rotation=None, frame="sensor", source="lidar", sensor_origin=(0.0, 0.0, 0.0), mask=None,
                        max_rays=2000, floor_z_under_robot=None, level=False, up_prior=(0.0, 0.0, 1.0), floor_anchor="pose"):
        """Full-pose integration. `points` (N,3) are in the SENSOR frame (frame="sensor") or the BODY frame (frame="body"); `position` (3,) and
        `rotation` (3x3 | 4x4 | quaternion x,y,z,w | None=identity) are T_map_frame in the map/odom frame, i.e. p_map = R p + t. For frame="sensor"
        the sensor origin is the position; for frame="body", `sensor_origin` is the sensor's position in the body frame (range filter + carve origin).
        `mask` (SelfHitMask) is applied in the points' own frame before anything else.
        floor_z_under_robot: map-frame floor height used as carve reference and trail level. Default: the levelled floor fit if `level`, else
        position z - cfg.sensor_origin_height_m (sensor frame) / - cfg.body_origin_height_m (body frame).
        level=True: per-frame gravity levelling for an UNRELIABLE rotation. After applying `rotation` (use a rough one, or None + `up_prior` = the
        direction of "up" in the sensor frame, e.g. (0,0,-1) for an inverted mount) the frame's own dominant floor plane is fitted
        (levelling.fit_floor_plane) and the frame is rotated by the minimal rotation that makes that plane horizontal (yaw untouched).
        Gate: no plane / too few points / tilt of the fitted plane over cfg.level_max_tilt_deg -> the frame is REFUSED (nothing integrated).
        floor_anchor: "pose" = floor z = position z + fitted plane offset; "ref" = shift the frame in z so the fitted floor sits at floor_z_under_robot
        (use when the pose z drifts but the floor height under the robot is known).
        Returns stats: n_in, n_used, t_ms, integrated (bool), level_status ("off" | "ok" | reason), level_tilt_deg, floor_z_fit, n_floor_inliers."""
        t0 = time.perf_counter()
        c = self.cfg
        if frame not in ("sensor", "body"):
            raise ValueError("frame must be 'sensor' or 'body'")
        if floor_anchor not in ("pose", "ref"):
            raise ValueError("floor_anchor must be 'pose' or 'ref'")
        R = to_rotation(rotation)
        t = np.asarray(position, dtype=np.float64).reshape(3)
        if not np.isfinite(t).all():
            raise ValueError("position must be finite")
        so = np.zeros(3) if frame == "sensor" else np.asarray(sensor_origin, dtype=np.float64)
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n_in = len(p)
        p = p[np.isfinite(p).all(axis=1)]
        if mask is not None:
            p = mask.filter(p)
        r = np.linalg.norm(p - so, axis=1)
        lo, hi = c.lidar_range if source == "lidar" else c.depth_range
        p = p[(r >= lo) & (r <= hi)]
        st = {"n_in": n_in, "n_used": 0, "integrated": False, "level_status": "off", "level_tilt_deg": float("nan"),
              "floor_z_fit": float("nan"), "n_floor_inliers": 0}
        R0 = R
        if level and rotation is None:
            R0 = rot_between(up_prior, [0.0, 0.0, 1.0])
        pr = p @ R0.T                                  # rotated about the frame origin, not yet translated
        orel = R0 @ so
        dz = 0.0
        fz_fit = None
        if level:
            fit = fit_floor_plane(pr, (0.0, 0.0, 1.0), c.level_max_tilt_deg, c.level_inlier_tol_m, c.level_min_points, c.level_min_inliers)
            st.update(level_status="ok" if fit["ok"] else fit["reason"], level_tilt_deg=fit["tilt_deg"], n_floor_inliers=fit["n_inliers"])
            if not fit["ok"]:
                st["t_ms"] = (time.perf_counter() - t0) * 1e3
                return st
            Rl = level_rotation(fit["normal"])
            pr = pr @ Rl.T
            orel = Rl @ orel
            fz_fit = float(t[2]) + fit["d"]
            if floor_anchor == "ref" and floor_z_under_robot is not None:
                dz = float(floor_z_under_robot) - fz_fit
                fz_fit += dz
            st["floor_z_fit"] = fz_fit
        pm = pr + t + np.array([0.0, 0.0, dz])
        om = orel + t + np.array([0.0, 0.0, dz])
        if floor_z_under_robot is not None:
            fz = float(floor_z_under_robot)
        elif fz_fit is not None:
            fz = fz_fit
        else:
            fz = float(t[2]) - (c.sensor_origin_height_m if frame == "sensor" else c.body_origin_height_m)
        s2 = self.integrate_map_frame(pm, om, source, fz, None, max_rays)
        st.update(n_used=s2["n_used"], integrated=True, t_ms=(time.perf_counter() - t0) * 1e3)
        return st

    def floor_layer_split(self) -> dict:
        """Metric for "does the floor split into two z layers". Per xy column: a floor-like column has a thin (<= 4 bins = 0.1 m) first run of
        confirmed voxels (3-bin sums >= floor_min_hits); it is SPLIT if a second confirmed run starts 2..14 bins (0.05..0.35 m) above that run
        (a pitched floor seen from opposite headings gives ~0.2 m). Heuristic: a low table top or a 0.1-0.35 m step also counts as split, so judge
        it on a floor-only or room scene. Returns {"frac", "n_floor_cols", "n_split_cols"}; frac 0.0 when there are no floor-like columns."""
        c, NZ = self.cfg, self.NZ
        nfl = nsp = 0
        idx = np.arange(NZ)[None, None, :]
        for arr in self.tiles.values():
            v = (arr & 127).astype(np.int32)
            s3 = v.copy()
            s3[:, :, 1:] += v[:, :, :-1]
            s3[:, :, :-1] += v[:, :, 1:]
            e = (s3 >= c.floor_min_hits) & (v > 0)
            anyf = e.any(2)
            if not anyf.any():
                continue
            k0 = np.argmax(e, axis=2)[..., None]
            after = (idx > k0) & ~e
            ke = np.where(after.any(2), np.argmax(after, axis=2), NZ)[..., None] - 1       # last bin of the first run
            thin = anyf & ((ke[..., 0] - k0[..., 0] + 1) <= 4)
            second = (e & (idx >= ke + 3) & (idx <= k0 + 14)).any(2)
            nfl += int(thin.sum())
            nsp += int((thin & second).sum())
        return {"frac": (nsp / nfl) if nfl else 0.0, "n_floor_cols": nfl, "n_split_cols": nsp}

    def integrate_map_frame(self, points_map, origin_map, source="lidar", floor_z_under_robot=0.0, mask=None, max_rays=2000):
        t0 = time.perf_counter()
        c = self.cfg
        pm = np.asarray(points_map, dtype=np.float64).reshape(-1, 3)
        pm = pm[np.isfinite(pm).all(axis=1)]
        om = np.asarray(origin_map, dtype=np.float64)
        self._ref_sum += float(floor_z_under_robot)
        self._ref_n += 1
        ix = np.floor(pm[:, 0] / c.resolution).astype(np.int64)
        iy = np.floor(pm[:, 1] / c.resolution).astype(np.int64)
        kz = np.floor((pm[:, 2] - c.z_min) / c.vox_z).astype(np.int64)
        ok = (kz >= 0) & (kz < self.NZ)
        n_used = int(ok.sum())
        if n_used:
            self._add_hits(ix[ok], iy[ok], kz[ok], source == "depth")
        if source == "lidar" and len(pm):
            self._carve(pm, om, floor_z_under_robot, max_rays)
        return {"n_used": n_used, "t_ms": (time.perf_counter() - t0) * 1e3}

    def _carve(self, pm, om, floor_ref, max_rays):
        c = self.cfg
        if len(pm) > max_rays:
            pm = pm[np.linspace(0, len(pm) - 1, max_rays).astype(int)]
        d = pm - om
        L = np.linalg.norm(d, axis=1)
        stop = L - c.carve_stop_before_hit_m
        good = stop > c.carve_step_m
        if not good.any():
            return
        d, L, stop = d[good], L[good], stop[good]
        nmax = int(stop.max() / c.carve_step_m)
        k = np.arange(1, nmax + 1)[None, :] * c.carve_step_m           # (1,n)
        valid = k <= stop[:, None]
        u = d / L[:, None]
        x = om[0] + u[:, 0:1] * k
        y = om[1] + u[:, 1:2] * k
        z = om[2] + u[:, 2:3] * k - floor_ref
        valid &= (z >= c.carve_band[0]) & (z <= c.carve_band[1])
        ix = np.floor(x[valid] / c.resolution).astype(np.int64)
        iy = np.floor(y[valid] / c.resolution).astype(np.int64)
        if len(ix):
            comb = np.unique((ix + 1_000_000) * 4_000_000 + (iy + 1_000_000))
            self._add_carve(comb // 4_000_000 - 1_000_000, comb % 4_000_000 - 1_000_000)

    def add_trail(self, x, y, floor_z, radius=0.25):
        c, T = self.cfg, self.T
        n = int(math.ceil(radius / c.resolution))
        gx, gy = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))
        cx, cy = int(math.floor(x / c.resolution)), int(math.floor(y / c.resolution))
        ix, iy = (cx + gx).ravel(), (cy + gy).ravel()
        sel = np.hypot((ix + 0.5) * c.resolution - x, (iy + 0.5) * c.resolution - y) <= radius
        ix, iy = ix[sel], iy[sel]
        for key, s in self._groups(ix, iy):
            arr = self._tile(self.trail, key, (T, T), np.float32, np.nan)
            arr[iy[s] - key[1] * T, ix[s] - key[0] * T] = floor_z
        self._ref_sum += float(floor_z)
        self._ref_n += 1

    # ------------------------------------------------------------------ queries
    @property
    def n_voxels(self) -> int:
        return int(sum(int((a & 127 > 0).sum()) for a in self.tiles.values()))

    def memory_bytes(self) -> int:
        return int(sum(a.nbytes for s in (self.tiles, self.carve, self.trail) for a in s.values()))

    def level_z(self) -> float:
        vals = [a[np.isfinite(a)] for a in self.trail.values()]
        vals = [v for v in vals if len(v)]
        if vals:
            return float(np.median(np.concatenate(vals)))
        if self._ref_n:
            return self._ref_sum / self._ref_n
        return float("nan")

    # ------------------------------------------------------------------ TravGrid
    def to_trav(self) -> TravGrid:
        c, T, NZ = self.cfg, self.T, self.NZ
        keys = set(self.tiles) | set(self.carve) | set(self.trail)
        if not keys:
            z = np.zeros((1, 1))
            return TravGrid(0.0, 0.0, c.resolution, np.zeros((1, 1), np.uint8), np.full((1, 1), np.nan, np.float32),
                            np.zeros((1, 1), np.uint8), np.zeros((1, 1), np.uint8), z.astype(np.float32), z.astype(np.float32),
                            float("nan"), {"mount": c.mount, "map_id": self.meta["map_id"]})
        ti0 = min(k[0] for k in keys); ti1 = max(k[0] for k in keys)
        tj0 = min(k[1] for k in keys); tj1 = max(k[1] for k in keys)
        W, H = (ti1 - ti0 + 1) * T, (tj1 - tj0 + 1) * T
        floor_z = np.full((H, W), np.nan, np.float32)
        obs_n = np.zeros((H, W), np.uint8)
        carve_n = np.zeros((H, W), np.uint8)
        level = self.level_z()
        lo_off = int(math.ceil(c.obs_band[0] / c.vox_z - 1e-9))
        hi_off = int(math.floor(c.obs_band[1] / c.vox_z + 1e-9))
        k_level = int(np.clip(round(((level if np.isfinite(level) else 0.0) - c.z_min) / c.vox_z - 0.5), 0, NZ - 1))
        kk = np.arange(NZ)[None, None, :]
        for key in keys:
            sl = (slice((key[1] - tj0) * T, (key[1] - tj0 + 1) * T), slice((key[0] - ti0) * T, (key[0] - ti0 + 1) * T))
            if key in self.carve:
                carve_n[sl] = self.carve[key]
            fz = np.full((T, T), np.nan, np.float32)
            on = np.zeros((T, T), np.uint8)
            arr = self.tiles.get(key)
            if arr is not None:
                v = (arr & 127).astype(np.int32)
                ev = v if c.lidar_floor_primary else np.where(arr >= 128, v, 0)
                s3 = ev.copy()
                s3[:, :, 1:] += ev[:, :, :-1]
                s3[:, :, :-1] += ev[:, :, 1:]
                m = (s3 >= c.floor_min_hits) & (ev > 0)
                anyf = m.any(2)
                k0 = np.argmax(m, axis=2)
                num = np.zeros((T, T)); den = np.zeros((T, T))
                for o in (-1, 0, 1, 2):          # centroid of the lowest cluster over 4 bins (0.1 m): robust to a stray low return
                    kq = np.clip(k0 + o, 0, NZ - 1)
                    e = np.take_along_axis(ev, kq[..., None], 2)[..., 0].astype(np.float64)
                    num += e * (kq + 0.5); den += e
                cen = num / np.maximum(den, 1)
                fz = np.where(anyf, c.z_min + cen * c.vox_z, np.nan).astype(np.float32)
                kref = np.where(anyf, k0, k_level)
                cs = np.cumsum(v, axis=2)
                khi = np.clip(kref + hi_off, 0, NZ - 1)
                klo = np.clip(kref + lo_off - 1, 0, NZ - 1)
                tot = np.take_along_axis(cs, khi[..., None], 2)[..., 0] - np.take_along_axis(cs, klo[..., None], 2)[..., 0]
                on = np.clip(tot, 0, 255).astype(np.uint8)
            tr = self.trail.get(key)
            if tr is not None:
                fz = np.where(np.isfinite(fz), fz, tr).astype(np.float32)
            floor_z[sl] = fz
            obs_n[sl] = on
        cls, step, slope = classify(floor_z, obs_n, carve_n, level, c)
        meta = {"mount": c.mount, "map_id": self.meta["map_id"], "floor_policy": c.floor_policy, "lidar_floor_primary": c.lidar_floor_primary}
        return TravGrid(ti0 * T * c.resolution, tj0 * T * c.resolution, c.resolution, cls, floor_z, obs_n, carve_n, slope, step, level, meta)

    # ------------------------------------------------------------------ save / load
    def _sparse(self):
        vt, vi, vv = [], [], []
        keys = sorted(self.tiles)
        for n, k in enumerate(keys):
            f = self.tiles[k].reshape(-1)
            nz = np.flatnonzero(f)
            vt.append(np.full(len(nz), n, np.int32)); vi.append(nz.astype(np.int32)); vv.append(f[nz])
        ck = sorted(self.carve)
        ct, ci, cv = [], [], []
        for n, k in enumerate(ck):
            f = self.carve[k].reshape(-1); nz = np.flatnonzero(f)
            ct.append(np.full(len(nz), n, np.int32)); ci.append(nz.astype(np.int32)); cv.append(f[nz])
        tk = sorted(self.trail)
        tt, ti_, tv = [], [], []
        for n, k in enumerate(tk):
            f = self.trail[k].reshape(-1); nz = np.flatnonzero(np.isfinite(f))
            tt.append(np.full(len(nz), n, np.int32)); ti_.append(nz.astype(np.int32)); tv.append(f[nz].astype(np.float32))
        cat = lambda l, dt: np.concatenate(l) if l else np.zeros(0, dt)
        return {"vox_keys": np.array(keys, np.int32).reshape(-1, 2), "vox_t": cat(vt, np.int32), "vox_i": cat(vi, np.int32), "vox_v": cat(vv, np.uint8),
                "carve_keys": np.array(ck, np.int32).reshape(-1, 2), "carve_t": cat(ct, np.int32), "carve_i": cat(ci, np.int32), "carve_v": cat(cv, np.uint8),
                "trail_keys": np.array(tk, np.int32).reshape(-1, 2), "trail_t": cat(tt, np.int32), "trail_i": cat(ti_, np.int32), "trail_v": cat(tv, np.float32)}

    @staticmethod
    def _digest(arrs: dict) -> str:
        h = hashlib.sha256()
        for k in sorted(arrs):
            h.update(k.encode()); h.update(np.ascontiguousarray(arrs[k]).tobytes())
        return h.hexdigest()

    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        arrs = self._sparse()
        meta = dict(self.meta)
        meta.update({"format_version": FORMAT_VERSION, "level_z": self.level_z(), "ref_sum": self._ref_sum, "ref_n": self._ref_n,
                     "sha256": self._digest(arrs), "saved": time.time(), "cfg": self.cfg.to_dict(), "n_voxels": self.n_voxels})
        tmp = os.path.join(directory, "map.npz.tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, meta=np.array(json.dumps(meta)), **arrs)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, os.path.join(directory, "map.npz"))
        mt = os.path.join(directory, "meta.json.tmp")
        with open(mt, "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(mt, os.path.join(directory, "meta.json"))
        return meta

    @classmethod
    def load(cls, directory) -> "GlobalMap":
        path = os.path.join(directory, "map.npz") if os.path.isdir(directory) else directory
        try:
            with np.load(path, allow_pickle=False) as d:
                meta = json.loads(str(d["meta"]))
                arrs = {k: d[k] for k in d.files if k != "meta"}
        except Exception as e:  # zip truncated, missing file, bad pickle flag ...
            raise MapFormatError(f"cannot read map: {type(e).__name__}: {e}") from e
        if meta.get("format_version") != FORMAT_VERSION:
            raise MapFormatError(f"unsupported map format_version {meta.get('format_version')!r} (this build reads {FORMAT_VERSION})")
        need = {"vox_keys", "vox_t", "vox_i", "vox_v", "carve_keys", "carve_t", "carve_i", "carve_v", "trail_keys", "trail_t", "trail_i", "trail_v"}
        if need - set(arrs):
            raise MapFormatError(f"map is missing arrays: {sorted(need - set(arrs))}")
        if cls._digest(arrs) != meta.get("sha256"):
            raise MapFormatError("map checksum mismatch (corrupt or truncated)")
        try:
            cfg = NavMapConfig.from_dict(meta.get("cfg", {}))
            m = cls(cfg)
            T, NZ = m.T, m.NZ
            for store, name, shape, dt, fill in ((m.tiles, "vox", (T, T, NZ), np.uint8, 0), (m.carve, "carve", (T, T), np.uint8, 0),
                                                 (m.trail, "trail", (T, T), np.float32, np.nan)):
                keys = arrs[f"{name}_keys"]
                for n, k in enumerate(keys):
                    store[(int(k[0]), int(k[1]))] = np.full(shape, fill, dt)
                t, i, v = arrs[f"{name}_t"], arrs[f"{name}_i"], arrs[f"{name}_v"]
                b = np.searchsorted(t, np.arange(len(keys) + 1))
                for n, k in enumerate(keys):
                    store[(int(k[0]), int(k[1]))].reshape(-1)[i[b[n]:b[n + 1]]] = v[b[n]:b[n + 1]]
            m.meta = {k: meta[k] for k in ("map_id", "created", "mount", "resolution", "frame", "builder_version", "floor_policy", "notes") if k in meta}
            m._ref_sum, m._ref_n = float(meta.get("ref_sum", 0.0)), int(meta.get("ref_n", 0))
        except MapFormatError:
            raise
        except Exception as e:
            raise MapFormatError(f"map content invalid: {type(e).__name__}: {e}") from e
        return m
