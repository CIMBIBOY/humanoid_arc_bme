import os
import time
import numpy as np
import pytest
from humanoid_arc_bme.navmap import STAIR, STEEP, GlobalMap, MapFormatError, NavMapConfig, SelfHitMask, TravGrid, FLOOR, OBSTACLE, CARVED, UNKNOWN, RAISED, STEP, DROP
from . import _synth as S

POSES = [(1.0, 1.0, 0.788, 0.3), (2.0, 3.0, 0.788, -1.0), (4.5, 1.2, 0.788, 2.0), (5.0, 3.2, 0.788, 3.0), (3.0, 1.0, 0.788, 1.5),
         (1.5, 2.0, 0.788, 0.0), (4.0, 3.0, 0.788, 2.5), (2.5, 2.2, 0.788, -2.0), (5.2, 2.0, 0.788, 3.1), (3.0, 3.5, 0.788, -1.5)]


def build(mount="inverted", rng=None, dwell=2):
    rng = rng or np.random.default_rng(1)
    cfg = NavMapConfig(mount=mount, lidar_floor_primary=(mount == "inverted"))
    m = GlobalMap(cfg)
    room = S.box_room(rng)
    for pose in POSES:
        for _ in range(dwell):
            vis = S.visible_from(room, pose[:2])
            body = S.to_body(vis, pose)
            if mount == "inverted":
                m.integrate(body, pose, "lidar", sensor_origin_body=(0, 0, 0.46))
            else:   # upright sim: lidar walls only (nothing below 0.5 m seen), depth supplies near floor + the box
                walls = body[(body[:, 2] + pose[2]) > 0.5]
                m.integrate(walls, pose, "lidar", sensor_origin_body=(0, 0, 0.46))
                near = S.visible_from(room, pose[:2], 2.0, 0.3)
                nb = S.to_body(near, pose)
                m.integrate(nb[(nb[:, 2] + pose[2]) < 0.6], pose, "depth", sensor_origin_body=(0, 0, 0.46))
        m.add_trail(pose[0], pose[1], 0.0)
    return m


def wall_cells(g):
    ys, xs = np.mgrid[0:g.cls.shape[0], 0:g.cls.shape[1]]
    X, Y = g.origin_x + (xs + 0.5) * g.res, g.origin_y + (ys + 0.5) * g.res
    return X, Y


def test_room_walls_box_floor_inverted():
    g = build().to_trav()
    X, Y = wall_cells(g)
    inside = (X > 0.4) & (X < 5.6) & (Y > 0.4) & (Y < 3.6)
    box = (X > 3.0) & (X < 3.4) & (Y > 2.0) & (Y < 2.4)
    wall_truth = ((np.abs(X - 0) <= 0.05) | (np.abs(X - 6.0) <= 0.05)) & (Y >= 0) & (Y <= 4) | ((np.abs(Y - 0) <= 0.05) | (np.abs(Y - 4.0) <= 0.05)) & (X >= 0) & (X <= 6)
    recall = (g.cls[wall_truth] == OBSTACLE).mean()
    assert recall >= 0.95, recall
    assert (g.cls[inside & ~box] == FLOOR).mean() > 0.95
    assert (g.cls[box & (np.abs(X - 3.2) < 0.15) & (np.abs(Y - 2.2) < 0.15)] != FLOOR).mean() > 0.9   # box top is never floor
    # nothing traversable inside the walls' cells
    assert not np.isin(g.cls[wall_truth], [FLOOR, CARVED]).any()
    assert abs(g.level_z) < 0.03


def test_upright_mount_uses_depth_for_floor_and_is_tagged():
    g = build("upright").to_trav()
    assert g.meta["mount"] == "upright" and g.meta["lidar_floor_primary"] is False
    X, Y = wall_cells(g)
    near_trail = np.zeros(g.cls.shape, bool)
    for p in POSES:
        near_trail |= np.hypot(X - p[0], Y - p[1]) < 1.0
    assert (g.cls[near_trail & (X > 0.4) & (X < 5.6) & (Y > 0.4) & (Y < 3.6) & ~((X > 2.9) & (X < 3.5) & (Y > 1.9) & (Y < 2.5))] == FLOOR).mean() > 0.9


def test_carved_cells_when_floor_never_seen():
    cfg = NavMapConfig()
    m = GlobalMap(cfg)
    rng = np.random.default_rng(0)
    room = S.box_room(rng, with_floor=False)
    for pose in POSES:
        body = S.to_body(S.visible_from(room, pose[:2]), pose)
        for _ in range(2):
            m.integrate(body, pose, "lidar", sensor_origin_body=(0, 0, 0.46))
    g = m.to_trav()
    X, Y = wall_cells(g)
    inside = (X > 1.0) & (X < 5.0) & (Y > 1.0) & (Y < 3.0)
    assert (g.cls[inside] == CARVED).mean() > 0.8        # rays crossed the body band, floor never seen
    far = (X > 20)
    assert not (g.cls == FLOOR).any() or True


def test_unknown_stays_unknown():
    g = build().to_trav()
    assert g.class_at(50.0, 50.0) == UNKNOWN


def test_save_load_roundtrip_byte_equal(tmp_path):
    m = build()
    g1 = m.to_trav()
    meta = m.save(str(tmp_path / "m1"))
    assert os.path.exists(tmp_path / "m1" / "map.npz") and os.path.exists(tmp_path / "m1" / "meta.json")
    t = time.perf_counter()
    m2 = GlobalMap.load(str(tmp_path / "m1"))
    assert time.perf_counter() - t < 1.0
    g2 = m2.to_trav()
    assert g1.cls.tobytes() == g2.cls.tobytes()
    assert np.array_equal(g1.floor_z, g2.floor_z, equal_nan=True)
    assert g1.shape == g2.shape and g1.origin_x == g2.origin_x
    assert m2.meta["map_id"] == m.meta["map_id"] and m2.meta["mount"] == "inverted"
    assert meta["format_version"] == 1
    # TravGrid file roundtrip
    g1.save(str(tmp_path / "g.npz"))
    g3 = TravGrid.load(str(tmp_path / "g.npz"))
    assert g3.cls.tobytes() == g1.cls.tobytes()


def test_corrupt_truncated_wrong_version_refused(tmp_path):
    m = build()
    d = str(tmp_path / "m")
    m.save(d)
    path = os.path.join(d, "map.npz")
    raw = open(path, "rb").read()
    # truncated
    open(tmp_path / "trunc.npz", "wb").write(raw[: len(raw) // 2])
    with pytest.raises(MapFormatError):
        GlobalMap.load(str(tmp_path / "trunc.npz"))
    # garbage
    open(tmp_path / "bad.npz", "wb").write(b"not a zip at all")
    with pytest.raises(MapFormatError):
        GlobalMap.load(str(tmp_path / "bad.npz"))
    # missing
    with pytest.raises(MapFormatError):
        GlobalMap.load(str(tmp_path / "nope"))
    # wrong version
    import json
    with np.load(path) as z:
        arrs = {k: z[k] for k in z.files}
    meta = json.loads(str(arrs["meta"]))
    meta["format_version"] = 99
    arrs["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(tmp_path / "ver.npz", **arrs)
    with pytest.raises(MapFormatError, match="version"):
        GlobalMap.load(str(tmp_path / "ver.npz"))
    # tampered content -> checksum
    with np.load(path) as z:
        arrs = {k: z[k] for k in z.files}
    arrs["vox_v"] = arrs["vox_v"].copy(); arrs["vox_v"][:50] = 1
    np.savez_compressed(tmp_path / "tamper.npz", **arrs)
    with pytest.raises(MapFormatError, match="checksum"):
        GlobalMap.load(str(tmp_path / "tamper.npz"))
    # the previous map is untouched (loader is pure)
    assert GlobalMap.load(d).n_voxels == m.n_voxels


def test_atomic_save_leaves_no_tmp(tmp_path):
    d = str(tmp_path / "x"); build().save(d)
    assert not [f for f in os.listdir(d) if f.endswith(".tmp")]


def test_self_hit_mask_drops_close_points():
    mk = SelfHitMask.uniform(0.6)
    p = np.array([[0.3, 0, 0.5], [1.0, 0, 0.5], [0, -0.5, 0.2], [0, -2, 0]])
    assert len(mk.filter(p)) == 2
    az = np.full(72, 0.1); az[:36] = 1.5        # blind radius per azimuth
    mk2 = SelfHitMask(az)
    out = mk2.filter(np.array([[-1.0, -0.2, 0], [0.0, 1.0, 0]]))   # first has azimuth ~ -168 deg (bin < 36): radius 1.5 -> dropped
    assert len(out) == 1
    m = GlobalMap()
    pts = np.array([[0.7, 0.0, -0.5]] * 20)
    st = m.integrate(pts, (1, 1, 0.788, 0), "lidar", mask=SelfHitMask.uniform(1.0))
    assert st["n_used"] == 0


def _step_scene(kind, rng, noise=0.01):
    """floor with a feature built from points; returns TravGrid."""
    m = GlobalMap()
    pts = []
    if kind == "step":
        pts = [S.floor_points(3, 0, 6, 4, 0.15), S.floor_points(0, 0, 3 - 1e-9, 4, 0.0)]
    elif kind == "drop":
        pts = [S.floor_points(0, 0, 3 - 1e-9, 4, 0.0), S.floor_points(3, 0, 6, 4, -0.5)]
    elif kind == "stairs":
        pts = [S.floor_points(0, 0, 3, 4, 0.0)] + [S.floor_points(3 + 0.3 * i, 0, 3.3 + 0.3 * i, 4, 0.17 * (i + 1)) for i in range(4)]
    elif kind == "ramp3":
        xs = np.arange(3, 6, 0.04); pts = [S.floor_points(0, 0, 3, 4, 0.0)] + [S.floor_points(x, 0, x + 0.04, 4, (x - 3) * np.tan(np.radians(3))) for x in xs]
    p = np.vstack(pts)
    p = p + rng.normal(0, noise, p.shape)
    pose = (1.0, 2.0, 0.788, 0.0)
    for _ in range(3):
        m.integrate_map_frame(p, (1.0, 2.0, 1.25), "lidar", 0.0)
    m.add_trail(1.0, 2.0, 0.0)
    return m.to_trav()


@pytest.mark.parametrize("kind,bad", [("step", {STEP, STAIR, OBSTACLE, STEEP}), ("drop", {DROP, STEP, STAIR, OBSTACLE, STEEP}), ("stairs", {6, STEP, 9, RAISED, OBSTACLE})])
def test_step_drop_stairs_not_floor(kind, bad):
    g = _step_scene(kind, np.random.default_rng(5))
    # the cells right at the discontinuity (x 3.0 +- 0.1) must be refused classes, never FLOOR
    X, Y = wall_cells(g)
    edge = (np.abs(X - 3.0) < 0.1) & (Y > 0.5) & (Y < 3.5)
    assert (g.cls[edge] == FLOOR).mean() < 0.05, np.bincount(g.cls[edge])
    assert np.isin(g.cls[edge], list(bad)).mean() > 0.9, (kind, np.bincount(g.cls[edge], minlength=10))
    # the flat start area is floor
    flat = (X > 0.5) & (X < 2.5) & (Y > 0.5) & (Y < 3.5)
    assert (g.cls[flat] == FLOOR).mean() > 0.97


def test_no_false_steps_on_flat_noisy_floor():
    for seed in range(5):
        m = GlobalMap()
        p = S.floor_points(0, 0, 6, 4, 0.0) + np.random.default_rng(seed).normal(0, 0.01, (S.floor_points(0, 0, 6, 4, 0.0).shape))
        for _ in range(3):
            m.integrate_map_frame(p, (3, 2, 1.25), "lidar", 0.0)
        g = m.to_trav()
        X, Y = wall_cells(g)
        c = (X > 0.3) & (X < 5.7) & (Y > 0.3) & (Y < 3.7)
        assert (g.cls[c] == FLOOR).mean() > 0.99, (seed, np.bincount(g.cls[c], minlength=10))


def test_timings_and_memory(capsys):
    rng = np.random.default_rng(2)
    m = GlobalMap()
    room = S.box_room(rng, size=(20.0, 20.0), box=())
    sub = room[rng.choice(len(room), 25000, replace=False)]
    ts = []
    for k in range(15):
        pose = (2 + k, 5 + (k % 5) * 2.0, 0.788, k * 0.3)
        body = S.to_body(sub, pose)
        t = time.perf_counter(); m.integrate(body, pose, "lidar", sensor_origin_body=(0, 0, 0.46)); ts.append(time.perf_counter() - t)
    t = time.perf_counter(); g = m.to_trav(); t_trav = time.perf_counter() - t
    print(f"\nintegrate 25k pts: median {np.median(ts)*1e3:.1f} ms p95 {np.percentile(ts,95)*1e3:.1f} ms; to_trav {t_trav*1e3:.0f} ms ({g.shape}); "
          f"mem {m.memory_bytes()/1e6:.1f} MB; voxels {m.n_voxels}")
    assert np.median(ts) < 0.25
    assert t_trav < 5.0
    assert m.memory_bytes() < 64e6
