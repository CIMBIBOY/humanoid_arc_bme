"""Sim-side global map builder for click-to-go (navmap): stop-and-scan at hand-picked stations, robot TELEPORTED (Bench.reset, sim only; not walked).

The map is built from what the robot's sensors deliver (inverted Mid-360 body-frame points + D435 depth) with the robot's own (TruthLocalizer) pose,
as the spec's M1 run. Raw frames are saved (npz) so the map can be rebuilt offline. Truth is used only for choosing where to stand and the floor
reference (pose z minus the pelvis height of the controller), never for the cells. `scene_fallback_trav` rasterises the manifest's geometry
(navmap.truth_raster, tagged TRUTH-GEOMETRY) when the sim map is not ready; never use it for metrics.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from humanoid_arc_bme.isaac import scene as SC

BOUNDS = (0.35, 0.35, 7.65, 5.65)      # house3 interior (walls at 0..8, 0..6) minus the wall thickness and a margin


def pick_stations(man: dict, obstacles: list, n: int = 30, margin: float = 0.50, step: float = 0.25, avoid=None) -> list[tuple[float, float]]:
    """Farthest-point sampling over free floor (clearance >= margin) inside BOUNDS, plus the centre of every door opening (both sides are
    covered by the neighbours). `avoid`: [(x, y, r)] discs (e.g. a closed door)."""
    avoid = avoid or []
    x0, y0, x1, y1 = BOUNDS
    cand = []
    for ix in range(int((x1 - x0) / step) + 1):
        for iy in range(int((y1 - y0) / step) + 1):
            x, y = x0 + ix * step, y0 + iy * step
            if SC.clearance(obstacles, x, y) >= margin and all(math.hypot(x - ax, y - ay) > r for ax, ay, r in avoid):
                cand.append((x, y))
    st: list = []
    for o in man["objects"]:                                              # door centres first (open / ajar ones)
        if o["class"] == "door" and o.get("door", {}).get("state") in ("open", "ajar"):
            c = (o["pose"][0], o["pose"][1])
            if SC.clearance(obstacles, *c) >= 0.30:
                st.append(c)
    if not cand:
        return st
    if not st:
        st.append(cand[0])
    while len(st) < n:
        far = max(cand, key=lambda c: min(math.dist(c, s) for s in st))
        if min(math.dist(far, s) for s in st) < 0.6:
            break
        st.append(far)
    return st


def _depth_body_points(rig, name: str = "d435", max_range: float = 2.0) -> tuple[np.ndarray, object]:
    from humanoid_arc_bme.onboard.pipeline.perception.sensing import depth_to_points

    d = rig.depth(name)
    if d is None:
        return np.zeros((0, 3)), None
    return depth_to_points(d, max_range=max_range, stride=4), d


def level_from_floor(points_body: np.ndarray, seed: int = 0, min_inliers: int = 400, max_tilt_deg: float = 15.0):
    """Gravity-level a body-frame scan from its OWN floor: RANSAC plane over the lowest points (0.5 m band above the 5th percentile of z).
    Returns (R 3x3, h) with p_level = p @ R.T - [0, 0, h] putting the floor plane at z = 0 and its normal on +z, or (None, None) when no plane is found.
    Measured 2026-11-26 (house3_m1): the body-frame floor was pitched ~7 deg (normal x +0.12) in EVERY frame while the builder used only the yaw of the
    pose, so the floor landed on two z layers (about -0.12 / +0.10) and the upper layer became a ghost obstacle everywhere. The pose handed to the map
    must carry roll and pitch (on the robot: the IMU / odometry rotation), or each frame must be levelled like this."""
    p = np.asarray(points_body, np.float64)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < min_inliers:
        return None, None
    cand = p[p[:, 2] < np.percentile(p[:, 2], 5) + 0.5]
    if len(cand) < min_inliers:
        return None, None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(300):
        s3 = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(s3[1] - s3[0], s3[2] - s3[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn * (1.0 if n[2] >= 0 else -1.0)
        inl = int((np.abs((cand - s3[0]) @ n) < 0.02).sum())
        if best is None or inl > best[0]:
            best = (inl, n, float(s3[0] @ n))
    if best is None or best[0] < min_inliers:
        return None, None
    n = best[1]
    sel = np.abs(cand @ n - best[2]) < 0.02                      # refit on the inliers (least squares)
    c = cand[sel].mean(axis=0)
    n = np.linalg.svd(cand[sel] - c, full_matrices=False)[2][-1]
    n = n * (1.0 if n[2] >= 0 else -1.0)
    if math.degrees(math.acos(min(1.0, n[2]))) > max_tilt_deg:
        return None, None
    z = np.array([0.0, 0.0, 1.0])
    v, cz = np.cross(n, z), float(n @ z)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + K + K @ K / (1.0 + cz)
    return R, float((R @ c)[2])


def rebuild_from_frames(map_dir, out_dir, mount: str = "inverted", level: bool = True, log=print) -> dict:
    """Rebuild a map OFFLINE (no Kit) from the lidar frames of a build (map_dir/frames/*.npz): self-hit mask 0.45 m, each frame levelled by
    level_from_floor. Depth is not re-integrated (the frames keep the depth image without its extrinsics); lidar_floor_primary is on, so the floor comes from the lidar."""
    import glob
    from humanoid_arc_bme.navmap.config import NavMapConfig
    from humanoid_arc_bme.navmap.mask import SelfHitMask
    from humanoid_arc_bme.navmap.voxel_map import GlobalMap

    out = Path(out_dir)
    gm, mask, used, skipped, tilts = GlobalMap(NavMapConfig(mount=mount)), SelfHitMask.uniform(0.45), 0, 0, []
    for f in sorted(glob.glob(str(Path(map_dir) / "frames" / "*.npz"))):
        d = np.load(f)
        if "scan_R" in d.files and "lidar_raw" in d.files:                       # frames of the S-6 builder: full sensor pose
            st = gm.integrate_posed(d["lidar_raw"].astype(np.float64), d["scan_pos"], d["scan_R"], frame="sensor", source="lidar", mask=mask,
                                    floor_z_under_robot=float(d["floor_ref"]))
            used += int(bool(st["integrated"])); skipped += int(not st["integrated"])
            continue
        pts = d["lidar_body"].astype(np.float64)
        pts = mask.filter(pts)
        R, h = level_from_floor(pts) if level else (np.eye(3), 0.0)
        if R is None:
            skipped += 1
            continue
        tilts.append(math.degrees(math.acos(min(1.0, R[2, 2]))))
        gm.integrate(pts @ R.T - np.array([0.0, 0.0, h]), d["pose"], "lidar", floor_z_under_robot=float(d["floor_ref"]))
        gm.add_trail(float(d["pose"][0]), float(d["pose"][1]), float(d["floor_ref"]), 0.25)
        used += 1
    gm.meta["notes"] = f"offline rebuild of {Path(map_dir).name} frames, lidar only, per-frame floor levelling; used {used}, skipped {skipped}"
    gm.save(out / "map")
    trav = gm.to_trav()
    rep = {"frames_used": used, "frames_skipped": skipped, "level_tilt_deg_median": float(np.median(tilts)) if tilts else None,
           "level_tilt_deg_max": float(np.max(tilts)) if tilts else None, "summary": trav.summary()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    log(json.dumps(rep["summary"]["counts"]))
    return rep


def build_map(bench, out_dir, n_stations: int = 30, headings: int = 2, frames_per_heading: int = 2, mount: str = "inverted", log=print) -> dict:
    """Teleport to each station, face `headings` directions (the free-run-best one first, then turned by 360/headings), integrate frames.
    Returns a report dict (also written to out_dir/report.json). The robot ends wherever the last station was."""
    from humanoid_arc_bme.navmap.config import NavMapConfig
    from humanoid_arc_bme.navmap.mask import SelfHitMask
    from humanoid_arc_bme.navmap.voxel_map import GlobalMap

    out = Path(out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    ses, rig = bench.ses, bench.rig
    avoid = [(o["pose"][0], o["pose"][1], 0.7) for o in bench.man["objects"] if o["class"] == "door" and o.get("door", {}).get("state") == "closed"]
    stations = pick_stations(bench.man, bench.obstacles, n_stations, avoid=avoid)
    gm = GlobalMap(NavMapConfig(mount=mount))
    mask = SelfHitMask.uniform(0.45)
    pelvis = float(bench.mounts.raw["pelvis_height_m"]["sim"])
    t0, nfr, nlid, ndep, skipped, nint = time.perf_counter(), 0, 0, 0, 0, 0
    for k, (x, y) in enumerate(stations):
        h0 = bench.best_heading(x, y)
        for j in range(headings):
            yaw = h0 + j * 2.0 * math.pi / headings
            bench.reset((x, y, yaw), settle=0.6, settle_after_arm=False)
            stamp0 = -1.0
            got = 0
            for _ in range(12):                                          # up to ~3 s of sim for `frames_per_heading` fresh lidar frames
                ses.run(0.25)
                lf = rig.lidar_frame()
                if lf is None or lf.stamp <= stamp0:
                    continue
                stamp0 = lf.stamp
                tr = bench.truth()
                e = ses.localizer.estimate(bench.sim.t)
                if e is None:
                    continue
                pose = (float(e.pose.position[0]), float(e.pose.position[1]), float(e.pose.position[2]), float(e.pose.yaw()))
                floor_ref = float(tr["pos"][2]) - pelvis
                gm.add_trail(pose[0], pose[1], floor_ref, 0.25)
                # S-6: the lidar's raw SENSOR-frame points and the sensor's FULL world pose (position + rotation, not yaw only) -> integrate_posed.
                # (The scan pose is the simulator's own prim pose: a sim stand-in for the robot's odometry/IMU attitude, like the TruthLocalizer's x, y.)
                raw0 = rig.lidar_raw()
                sp = rig.lidar_scan_pose()
                if raw0 is None or sp is None:
                    continue
                sp_pos, sp_R = np.asarray(sp[0], np.float64), np.asarray(sp[1], np.float64).reshape(3, 3)
                st = gm.integrate_posed(np.asarray(raw0[0], np.float64), sp_pos, sp_R, frame="sensor", source="lidar", mask=mask, floor_z_under_robot=floor_ref)
                nint += int(bool(st.get("integrated")))
                nlid += 1
                dp, d = _depth_body_points(rig)               # depth: kept in the frames file only (its camera pose is not integrated: lidar is the floor source)
                raw = rig.lidar_raw()
                rec = {"t": bench.sim.t, "pose": np.array(pose), "floor_ref": floor_ref, "lidar_body": np.asarray(lf.points, np.float32),
                       "station": np.array([k, j, x, y, yaw])}
                if raw is not None:
                    rec["lidar_raw"] = raw[0].astype(np.float32)
                rec["scan_pos"], rec["scan_R"] = sp_pos, sp_R
                if d is not None:
                    rec["depth"] = np.asarray(d.depth, np.float16)
                    rec["depth_k"] = np.array([d.intrinsics.fx, d.intrinsics.fy, d.intrinsics.cx, d.intrinsics.cy])
                np.savez_compressed(out / "frames" / f"s{k:02d}_h{j}_{got}.npz", **rec)
                nfr += 1
                got += 1
                if got >= frames_per_heading:
                    break
            if not got:
                skipped += 1
        log(f"map station {k + 1}/{len(stations)} ({x:.2f},{y:.2f}) frames {nfr} t_wall {time.perf_counter() - t0:.0f}s")
    gm.meta["notes"] = f"sim stop-and-scan, {len(stations)} stations x {headings} headings, standin={bench.controller_kind}, mount {mount}; teleported"
    gm.save(out / "map")
    trav = gm.to_trav()
    rep = {"stations": [list(map(float, s)) for s in stations], "frames": nfr, "lidar_integrations": nlid, "lidar_integrated_ok": nint, "depth_integrations": 0, "floor_layer_split": gm.floor_layer_split(), "headings_without_frame": skipped,
           "wall_s": round(time.perf_counter() - t0, 1), "mount": mount, "summary": trav.summary(), "controller": bench.controller_kind, "pelvis_height_m": pelvis}
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep


def scene_fallback_trav(man: dict, obstacles: list):
    """TRUTH-GEOMETRY grid (navmap.truth_raster.Scene) from the manifest: wall pieces and floor objects as boxes (axis-aligned bounds of the rotated rects)."""
    from humanoid_arc_bme.navmap.truth_raster import Scene

    sc = Scene(bounds=(-0.5, -0.5, 8.5, 6.5))
    for cx, cy, hx, hy, yaw in obstacles:
        c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
        ex, ey = c * hx + s * hy, s * hx + c * hy
        sc.box(cx - ex, cy - ey, cx + ex, cy + ey, 2.6)
    t = sc.rasterise()
    t.meta["source"] = "TRUTH-GEOMETRY"
    return t
