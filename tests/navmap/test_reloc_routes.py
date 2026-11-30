import math
import time
import numpy as np
import pytest
from humanoid_arc_bme.navmap import (Scene, Planner, Relocaliser, MapOdomTransform, guess_from_click, scan_band_xy, to_chunks, route_json, GlobalMap)

WALLS_L = [(0, 0, 12, 0.1), (0, 0, 0.1, 5), (0, 5, 6, 5.1), (6, 5, 6.1, 10), (6, 10, 12, 10.1), (12, 0, 12.1, 10.1), (0, 2.5, 3, 2.6),
           (8.5, 6, 9.5, 6.4), (2.0, 0.1, 2.3, 0.6)]


def l_scene(walls=WALLS_L, size=(13, 11)):
    s = Scene((-1, -1, size[0], size[1]))
    for w in walls:
        s.wall(*w)
    return s


def sample_walls(walls, rng, pose, max_r=7.0, step=0.03, noise=0.01):
    pts = []
    for x0, y0, x1, y1 in walls:
        for x in np.arange(x0, x1 + 1e-9, step):
            pts += [(x, y0), (x, y1)]
        for y in np.arange(y0, y1 + 1e-9, step):
            pts += [(x0, y), (x1, y)]
    p = np.array(pts)
    r = np.hypot(p[:, 0] - pose[0], p[:, 1] - pose[1])
    p = p[r <= max_r]
    return p + rng.normal(0, noise, p.shape)


def odom_from_gmap(T: MapOdomTransform, p):
    return T.gmap_to_odom(p)


def run_trial(rel, rng, walls=WALLS_L, free=None, xy_err=0.8, yaw_err=25, **kw):
    free = free or (lambda: (rng.uniform(1, 11), rng.uniform(0.5, 4.5)))
    pose = (*free(), rng.uniform(-math.pi, math.pi))
    Ttrue = MapOdomTransform(rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-math.pi, math.pi))
    scan = odom_from_gmap(Ttrue, sample_walls(walls, rng, pose))
    pose_odom = (*Ttrue.gmap_to_odom((pose[0], pose[1])), pose[2] - Ttrue.yaw)
    click = (pose[0] + rng.uniform(-xy_err, xy_err), pose[1] + rng.uniform(-xy_err, xy_err), pose[2] + math.radians(rng.uniform(-yaw_err, yaw_err)))
    guess = guess_from_click(click, pose_odom)          # what the operator's "Set pose" click gives
    kw.setdefault("robot_xy_odom", pose_odom[:2])
    res = rel.relocalise(scan, guess, **kw)
    return Ttrue, res


def err(T, Tt):
    return math.hypot(T.x - Tt.x, T.y - Tt.y), abs(math.degrees((T.yaw - Tt.yaw + math.pi) % (2 * math.pi) - math.pi))


def test_reloc_recovers_offset_50_seeds():
    g = l_scene().rasterise()
    rel = Relocaliser(g)
    rng = np.random.default_rng(11)
    ok = refused = bad = 0
    ts, inl = [], []
    for _ in range(50):
        Tt, r = run_trial(rel, rng)
        ts.append(r.t_ms); inl.append(r.inlier_ratio)
        if r.accepted:
            e = err(r.T, Tt)
            if e[0] <= 0.05 and e[1] <= 1.0:
                ok += 1
            else:
                bad += 1
                assert e[0] <= 0.15, e      # never accepted with > 0.15 m error
        else:
            refused += 1
    print(f"\nreloc: ok {ok} refused {refused} wrong-accepted {bad}; median {np.median(ts):.0f} ms max {max(ts):.0f} ms; min inliers {min(inl):.2f}")
    assert ok >= 48 and bad <= 2
    assert ok + refused + bad == 50


def test_symmetric_room_refused_or_correct():
    s = Scene((-1, -1, 8, 8))
    for w in [(0, 0, 7, 0.1), (0, 6.9, 7, 7), (0, 0, 0.1, 7), (6.9, 0, 7, 7)]:
        s.wall(*w)
    walls = [(0, 0, 7, 0.1), (0, 6.9, 7, 7), (0, 0, 0.1, 7), (6.9, 0, 7, 7)]
    rel = Relocaliser(s.rasterise())
    rng = np.random.default_rng(5)
    good = refused = wrong = 0
    for _ in range(40):
        Tt, r = run_trial(rel, rng, walls, free=lambda: (rng.uniform(1.5, 5.5), rng.uniform(1.5, 5.5)), xy_err=0.8, yaw_err=45)
        if not r.accepted:
            refused += 1
            assert "ambiguous" in r.reason or "match" in r.reason or "edge" in r.reason
        elif err(r.T, Tt)[0] <= 0.05 and err(r.T, Tt)[1] <= 1.0:
            good += 1
        else:
            wrong += 1
    assert wrong == 0 and (refused + good) == 40
    # with the whole heading range open (operator gave no heading) the square room is ambiguous: refused, never wrong
    ref2 = wrong2 = 0
    for _ in range(12):
        Tt, r = run_trial(rel, rng, walls, free=lambda: (rng.uniform(3.3, 3.7), rng.uniform(3.3, 3.7)), xy_err=0.5, yaw_err=40, window_yaw_deg=180.0)
        if not r.accepted:
            ref2 += 1
        elif not (err(r.T, Tt)[0] <= 0.05 and err(r.T, Tt)[1] <= 1.0):
            wrong2 += 1
    assert wrong2 == 0 and ref2 >= 11


def test_wrong_map_refused():
    other = Scene((-1, -1, 13, 11))
    for w in [(-0.7, 1.3, 11.3, 1.4), (-0.7, 8.6, 11.3, 8.7), (-0.7, 1.3, -0.6, 8.7), (11.2, 1.3, 11.3, 8.7), (4.4, 3.3, 4.5, 8), (7.2, 2.6, 10, 2.7)]:
        other.wall(*w)
    rel = Relocaliser(other.rasterise())
    rng = np.random.default_rng(2)
    n_acc = 0
    for _ in range(10):
        Tt, r = run_trial(Relocaliser(l_scene().rasterise()) if False else rel, rng, WALLS_L)
        n_acc += r.accepted
    assert n_acc == 0


def test_no_data_and_garbage_never_raise():
    rel = Relocaliser(l_scene().rasterise())
    g = MapOdomTransform.identity()
    assert not rel.relocalise(np.zeros((0, 2)), g).accepted
    assert not rel.relocalise(np.full((100, 2), np.nan), g).accepted
    assert not rel.relocalise(np.random.default_rng(0).normal(0, 3, (500, 2)), g).accepted
    empty = Relocaliser(Scene((0, 0, 5, 5)).rasterise())
    assert not empty.relocalise(np.random.default_rng(0).normal(0, 3, (500, 2)), g).accepted


def test_track_classification():
    g = l_scene().rasterise()
    rel = Relocaliser(g)
    rng = np.random.default_rng(4)
    pose = (3.0, 1.5, 0.5)
    Tt = MapOdomTransform(1.0, -0.5, 0.3)
    scan = odom_from_gmap(Tt, sample_walls(WALLS_L, rng, pose))
    assert rel.track(scan, Tt).status == "ignore"
    t = rel.track(scan, MapOdomTransform(Tt.x + 0.12, Tt.y - 0.08, Tt.yaw + math.radians(2)))
    assert t.status == "apply_next" and err(t.T_new, Tt)[0] < 0.03
    assert rel.track(scan, MapOdomTransform(Tt.x + 0.6, Tt.y, Tt.yaw)).status == "lost"
    assert rel.track(scan[:5], Tt).status == "lost"


def test_guess_from_click_and_transform_algebra():
    T = guess_from_click((3.0, 2.0, 1.0), (0.5, 0.2, 0.4))
    x, y, yaw = T.pose_odom_to_gmap((0.5, 0.2, 0.4))
    assert abs(x - 3.0) < 1e-9 and abs(y - 2.0) < 1e-9 and abs(yaw - 1.0) < 1e-9
    p = np.array([[1.0, 2.0], [-3.0, 0.5]])
    assert np.allclose(T.gmap_to_odom(T.odom_to_gmap(p)), p)
    with pytest.raises(AttributeError):
        T.x = 5


def test_scan_band_xy_filters_and_caps():
    pts = np.array([[1, 1, 0.1], [1, 1, 0.5], [2, 2, 1.0], [3, 3, 2.5]] + [[x * 0.01, 0, 1.0] for x in range(5000)], float)
    out = scan_band_xy(pts, 0.0, max_pts=100)
    assert len(out) == 100
    assert len(scan_band_xy(pts[:4], 0.0)) == 2


def test_chunks_per_leg_chain_and_limits():
    s = Scene((0, 0, 40, 6)); s.wall(0, 0, 40, 0.1).wall(0, 5.9, 40, 6)
    s.wall_with_door(20, 0, 6, 2.07, 2.93)
    pl = Planner(s.rasterise())
    r = pl.plan((1.0, 1.0), (38.0, 4.5, 0.0))
    assert r.ok
    T = MapOdomTransform(2.0, 1.0, 0.5)
    start = T.gmap_to_odom((1.0, 1.0))
    per = to_chunks(r, T, start, "per_leg")
    assert len(per) == len(r.waypoints) and all(len(c) == 1 for c in per)
    chain = to_chunks(r, T, start, "chain")
    assert sum(len(c) for c in chain) == len(r.waypoints)
    for c in chain:
        assert len(c) <= 20
    prev = start
    for c in chain:
        L = 0.0
        for w in c:
            L += math.dist(prev, w); prev = w
        assert L <= 25.0 + 1e-6
    # the odom conversion round-trips back to the planned gmap points
    back = [T.odom_to_gmap(c[-1]) for c in per]
    assert np.allclose(back, r.waypoints, atol=1e-9)
    # a passage leg starts its own chunk
    firsts = [c[0] for c in chain]
    A = [T.gmap_to_odom(l.b) for l in r.legs if l.kind == "passage"]
    if A:
        assert any(math.dist(f, a) < 1e-9 for f in firsts for a in A)
    j = route_json(per[0])
    assert j["frame"] == "map" and len(j["waypoints"][0]) == 2
    # the Route type accepts it (read-only import of the existing command type)
    from humanoid_arc_bme.onboard.command.types import Route
    Route(tuple(map(tuple, j["waypoints"])), frame="map")
