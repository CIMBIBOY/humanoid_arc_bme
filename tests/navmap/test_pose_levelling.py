"""R26: full-rotation integration, per-frame floor levelling, floor layer split metric. Synthetic floor + wall + box seen by a tilted sensor."""
import math
import numpy as np
import pytest
from humanoid_arc_bme.navmap import GlobalMap, NavMapConfig, SelfHitMask, FLOOR, OBSTACLE, UNKNOWN
from humanoid_arc_bme.navmap.levelling import rpy_to_rot, to_rotation, fit_floor_plane, level_rotation, rot_between

D = math.radians
H = 1.25                                    # sensor height above the floor
WALL_X, WALL_Y = 5.0, (-0.5, 3.0)
BOX = (2.0, 2.6, -2.0, -1.4, 0.5)           # x0 x1 y0 y1 height; off every ray to the wall


def scene(rng, sensor_xy=(0.0, 0.0)):
    """World points (map frame, floor at z=0). Floor 2 cm noise-free, ~5 mm noise elsewhere."""
    fx = rng.uniform(-1.0, WALL_X, 90000); fy = rng.uniform(-3.0, 3.5, 90000)
    inbox = (fx > BOX[0]) & (fx < BOX[1]) & (fy > BOX[2]) & (fy < BOX[3])
    floor = np.c_[fx, fy, np.zeros(90000)][~inbox]
    wy = rng.uniform(*WALL_Y, 6000); wz = rng.uniform(0.0, 2.4, 6000)
    wall = np.c_[np.full(6000, WALL_X), wy, wz]
    bx = rng.uniform(BOX[0], BOX[1], 800); by = rng.uniform(BOX[2], BOX[3], 800)
    top = np.c_[bx, by, np.full(800, BOX[4])]
    sy = rng.uniform(BOX[2], BOX[3], 500); sz = rng.uniform(0, BOX[4], 500)
    side = np.c_[np.full(500, BOX[0]), sy, sz]
    return np.vstack([floor, wall, top, side]) + rng.normal(0, 0.004, (len(floor) + 6000 + 1300, 3))


def sensor_rot(roll, pitch, yaw, inverted=True):
    """T_map_sensor rotation: body attitude (roll, pitch, yaw) then the mount (inverted = roll 180 deg)."""
    return rpy_to_rot(roll, pitch, yaw) @ (rpy_to_rot(math.pi, 0, 0) if inverted else np.eye(3))


def view(world, R, t):
    return (world - t) @ R                 # p_sensor = R^T (p - t)


def make(R, rng, t=(0.0, 0.0, H)):
    t = np.asarray(t, float)
    return view(scene(rng), R, t), t


def truth_free_mask(g):
    ys, xs = np.mgrid[0:g.cls.shape[0], 0:g.cls.shape[1]]
    X, Y = g.origin_x + (xs + 0.5) * g.res, g.origin_y + (ys + 0.5) * g.res
    inside = (X > -0.8) & (X < WALL_X - 0.4) & (Y > -2.7) & (Y < 3.2)
    nearbox = (X > BOX[0] - 0.3) & (X < BOX[1] + 0.3) & (Y > BOX[2] - 0.3) & (Y < BOX[3] + 0.3)
    nearwall = (X > WALL_X - 0.4)
    return inside & ~nearbox & ~nearwall, X, Y


def ghost_frac(g):
    free, _, _ = truth_free_mask(g)
    known = free & (g.cls != UNKNOWN)
    return float((g.cls[known] == OBSTACLE).sum() / max(1, known.sum())), float((g.cls[known] == FLOOR).sum() / max(1, known.sum())), int(known.sum())


def build(poses, mode, rng, inverted=True, **kw):
    g = GlobalMap(NavMapConfig())
    for (roll, pitch, yaw) in poses:
        R = sensor_rot(D(roll), D(pitch), D(yaw), inverted)
        pts, t = make(R, rng)
        if mode == "posed":
            st = g.integrate_posed(pts, t, R, "sensor", mask=SelfHitMask.uniform(0.3), floor_z_under_robot=0.0, **kw)
        elif mode == "level":      # rotation unreliable: only yaw-ish knowledge (identity attitude + mount), level from the points
            Rrough = sensor_rot(0.0, 0.0, D(yaw), inverted)
            st = g.integrate_posed(pts, t, Rrough, "sensor", mask=SelfHitMask.uniform(0.3), floor_z_under_robot=0.0, level=True, **kw)
        assert st["integrated"], st
    g.add_trail(0.0, 0.0, 0.0, 0.3)
    return g


# the sensor looks the same scene from several headings; the wall is behind some of them (carving is not the point here)
HEADINGS = [(0, 0, 0), (0, 0, 40), (0, 0, -40)]


def check_scene(g, strict=True):
    t = g.to_trav()
    gh, fl, n = ghost_frac(t)
    assert n > 1000
    assert gh < 0.02, gh
    assert fl > 0.9, fl
    assert g.floor_layer_split()["frac"] < 0.01
    # wall cells where x = 5 for y in range; box top cells
    _, X, Y = truth_free_mask(t)
    wall = (X > WALL_X - 0.05) & (X < WALL_X) & (Y > WALL_Y[0] + 0.1) & (Y < WALL_Y[1] - 0.1)
    if strict:
        assert (t.cls[wall] == OBSTACLE).mean() > 0.9
    else:     # levelling cannot recover the twist (yaw) it removes with the tilt: up to ~0.6 deg = 8 cm at 8 m; wall within 0.15 m per row
        rows = np.unique(np.round(Y[wall], 3))
        near = (X > WALL_X - 0.15) & (X < WALL_X + 0.1)
        hit = [(t.cls[near & (np.abs(Y - y) < 1e-6)] == OBSTACLE).any() for y in rows]
        assert np.mean(hit) > 0.95
    box = (X > BOX[0] + 0.1) & (X < BOX[1] - 0.1) & (Y > BOX[2] + 0.1) & (Y < BOX[3] - 0.1)
    assert (t.cls[box] != FLOOR).mean() > 0.9           # RAISED or OBSTACLE, never floor
    assert abs(t.level_z) < 0.03
    fz = t.floor_z[np.isfinite(t.floor_z) & truth_free_mask(t)[0]]
    assert np.abs(fz).max() < 0.08


@pytest.mark.parametrize("roll,pitch", [(0, 0), (5, -7), (-10, 10), (10, 6), (2.3, 0), (0, -2.3), (-2.3, 2.3)])
def test_full_pose_one_floor_layer(roll, pitch):
    rng = np.random.default_rng(3)
    g = build([(roll, pitch, y[2]) for y in HEADINGS], "posed", rng)
    check_scene(g)


def test_upright_mount_also_fine():
    rng = np.random.default_rng(4)
    g = build([(4, -9, y[2]) for y in HEADINGS], "posed", rng, inverted=False)
    check_scene(g)


def test_quaternion_and_4x4_equal_matrix():
    R = sensor_rot(D(5), D(-7), D(33))
    w = math.sqrt(1 + R[0, 0] + R[1, 1] + R[2, 2]) / 2
    q = [(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w]
    assert np.allclose(to_rotation(q), R, atol=1e-9)
    T = np.eye(4); T[:3, :3] = R
    assert np.allclose(to_rotation(T), R)
    with pytest.raises(ValueError):
        to_rotation(np.diag([1, 1, -1.0]))


def test_yaw_only_fails_regression_of_the_bug():
    """Body-frame points of a body pitched 7 deg / rolled 3 deg, seen from opposite headings. Yaw-only pose -> two floor layers and ghost obstacles."""
    rng = np.random.default_rng(5)
    heads = [0, 180, 90, -90]
    gy, gp = GlobalMap(NavMapConfig()), GlobalMap(NavMapConfig())
    for yaw in heads:
        R = rpy_to_rot(D(3), D(7), D(yaw))
        t = np.array([0.0, 0.0, H])
        body = view(scene(rng), R, t)
        gy.integrate(body, (t[0], t[1], t[2], D(yaw)), "lidar", mask=SelfHitMask.uniform(0.3), floor_z_under_robot=0.0)       # old: yaw only
        gp.integrate_posed(body, t, R, "sensor", mask=SelfHitMask.uniform(0.3), floor_z_under_robot=0.0)
    for g in (gy, gp):
        g.add_trail(0.0, 0.0, 0.0, 0.3)
    bad, good = gy.to_trav(), gp.to_trav()
    assert gy.floor_layer_split()["frac"] > 0.2
    assert ghost_frac(bad)[0] > 0.10
    assert gp.floor_layer_split()["frac"] < 0.01
    assert ghost_frac(good)[0] < 0.02


@pytest.mark.parametrize("roll,pitch", [(0, 0), (6, -7), (-9, 8), (2.3, -2.3)])
def test_levelling_path_with_unreliable_rotation(roll, pitch):
    rng = np.random.default_rng(6)
    g = build([(roll, pitch, y[2]) for y in HEADINGS], "level", rng)
    check_scene(g, strict=False)


def test_levelling_status_and_anchor_and_up_prior():
    rng = np.random.default_rng(7)
    R = sensor_rot(D(4), D(-6), D(20))
    pts, t = make(R, rng)
    g = GlobalMap(NavMapConfig())
    # no rotation at all: up_prior says the sensor is inverted
    st = g.integrate_posed(pts, t, None, "sensor", level=True, up_prior=(0, 0, -1))
    assert st["level_status"] == "ok" and st["integrated"]
    assert st["level_tilt_deg"] < 12.0                       # residual tilt the levelling had to remove
    assert abs(st["floor_z_fit"]) < 0.03                      # floor from the levelled points, pose z = H, floor at 0
    # pose z drifted +0.3: anchor "ref" pulls the frame back
    g2 = GlobalMap(NavMapConfig())
    st2 = g2.integrate_posed(pts, t + [0, 0, 0.3], R, "sensor", level=True, floor_z_under_robot=0.0, floor_anchor="ref")
    assert abs(st2["floor_z_fit"]) < 1e-9
    assert g2.floor_layer_split()["frac"] < 0.01
    t2 = g2.to_trav()
    assert abs(np.nanmedian(t2.floor_z)) < 0.03


def test_levelling_gate_refuses():
    rng = np.random.default_rng(8)
    g = GlobalMap(NavMapConfig())
    # tilt 25 deg (> 20 deg gate) and a rotation that claims otherwise
    R = sensor_rot(D(25), 0.0, 0.0)
    pts, t = make(R, rng)
    st = g.integrate_posed(pts, t, sensor_rot(0, 0, 0), "sensor", level=True)
    assert not st["integrated"] and st["level_status"] == "tilt_exceeds" and g.n_voxels == 0
    # too few points
    st = g.integrate_posed(pts[:100], t, R, "sensor", level=True)
    assert not st["integrated"] and st["level_status"] == "too_few_points"
    # only a wall: no floor plane
    wall = np.c_[np.full(2000, 3.0), rng.uniform(-2, 2, 2000), rng.uniform(-0.5, 1.5, 2000)]
    st = g.integrate_posed(wall, (0, 0, 1.0), None, "sensor", level=True)
    assert not st["integrated"] and st["level_status"] in ("no_plane", "plane_too_small", "tilt_exceeds")


def test_plane_fit_robust_to_walls_and_lower_floor_under_table():
    rng = np.random.default_rng(9)
    w = scene(rng)
    R = sensor_rot(D(3), D(-8), 0.0, inverted=False)
    p = view(w, R, np.array([0, 0, H]))
    f = fit_floor_plane(p, R.T @ [0, 0, 1.0])
    assert f["ok"] and f["tilt_deg"] < 1.0   # the prior is exact here
    f2 = fit_floor_plane(p, [0, 0, 1.0])       # wrong prior (8 deg off): still found, tilt reported
    assert f2["ok"] and 5 < f2["tilt_deg"] < 12
    assert abs(f["d"] + H) < 0.03


def test_old_entry_point_still_works():
    g = GlobalMap(NavMapConfig())
    rng = np.random.default_rng(1)
    pts = np.c_[rng.uniform(-3, 3, 6000), rng.uniform(-3, 3, 6000), np.full(6000, -0.788)]
    st = g.integrate(pts, (0, 0, 0.788, 0.2), "lidar")
    assert st["n_used"] > 0
    assert g.floor_layer_split()["frac"] == 0.0


def test_body_frame_with_sensor_offset_matches_sensor_frame():
    rng = np.random.default_rng(2)
    R = sensor_rot(D(3), D(-4), D(10), inverted=False)
    t = np.array([0.0, 0.0, H])
    pts = view(scene(rng), R, t)
    a, b = GlobalMap(NavMapConfig()), GlobalMap(NavMapConfig())
    a.integrate_posed(pts, t, R, "sensor", floor_z_under_robot=0.0)
    off = np.array([0.1, 0.0, 0.46])
    # body frame origin = sensor frame origin shifted by `off` (body origin lies at sensor - off): points_body = points_sensor + off
    b.integrate_posed(pts + off, t - R @ off, R, "body", sensor_origin=off, floor_z_under_robot=0.0)
    assert a.n_voxels == b.n_voxels
