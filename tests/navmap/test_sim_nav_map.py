"""MapPlanner.set_map_dir: a saved sensor-built GlobalMap becomes the sim planner's map (sim_ui.py --nav-map), a doorway on it is passable,
a closed door leaf is not, and the build_sim_map door report works on it (no Kit)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from humanoid_arc_bme.navmap.adapter import MapPlanner
from humanoid_arc_bme.navmap.config import NavMapConfig
from humanoid_arc_bme.navmap.voxel_map import GlobalMap, MapFormatError
from tests.navmap._synth import floor_points, rect_surface_points, to_body

# two rooms 6 x 4 split by a wall at x = 3.0 with a 1.1 m doorway (y 1.45..2.55)
def _scan_map(closed_door: bool) -> GlobalMap:
    rng = np.random.default_rng(0)
    parts = [rect_surface_points(0, 0, 6, 4, 0.0, 2.0), floor_points(0.05, 0.05, 5.95, 3.95)]
    for y0, y1 in ((0.0, 1.45), (2.55, 4.0)):
        parts.append(rect_surface_points(2.97, y0, 3.03, y1, 0.0, 2.0))
    if closed_door:
        parts.append(rect_surface_points(2.97, 1.45, 3.03, 2.55, 0.0, 2.0))
    pts = np.vstack(parts)
    pts = pts + rng.normal(0, 0.005, pts.shape)
    gm = GlobalMap(NavMapConfig(mount="upright"))
    for x, y in [(1.5, 1.0), (1.5, 3.0), (2.4, 2.0), (4.5, 1.0), (4.5, 3.0), (3.6, 2.0), (3.0, 2.0), (1.0, 2.0), (5.0, 2.0)]:
        for yaw in (0.0, 1.57, 3.14, -1.57):
            r = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
            b = to_body(pts[(r < 7.0) & (r > 0.4)], (x, y, gm.cfg.body_origin_height_m, yaw))
            gm.integrate(b, (x, y, gm.cfg.body_origin_height_m, yaw), "lidar", floor_z_under_robot=0.0)
        gm.add_trail(x, y, 0.0, 0.25)
    return gm


@pytest.fixture(scope="module")
def maps(tmp_path_factory):
    d = tmp_path_factory.mktemp("maps")
    _scan_map(False).save(d / "open" / "map")
    _scan_map(True).save(d / "closed" / "map")
    return d


def test_load_and_plan_through_doorway(maps):
    mp = MapPlanner()
    info = mp.set_map_dir(maps / "open")                  # parent dir with map/ is accepted
    assert info["name"] == "SENSOR-MAP open" and mp.map_status()["name"] == "SENSOR-MAP open"
    x0, y0, x1, y1 = info["extent"]
    assert x0 <= 0.0 and x1 >= 6.0 and y0 <= 0.0 and y1 >= 4.0     # same frame as the scans: no transform
    r = mp.plan((1.5, 2.0), (4.5, 2.0, 0.0))
    assert r.ok, r.reason
    crossing = [p for p in r.path if abs(p[0] - 3.0) < 0.3]
    assert all(1.4 < p[1] < 2.6 for p in r.path if abs(p[0] - 3.0) < 0.06) and r.length_m < 4.5
    assert crossing or r.length_m > 2.9


def test_closed_door_leaf_blocks(maps):
    mp = MapPlanner()
    mp.set_map_dir(maps / "closed" / "map")               # the map dir itself is accepted too
    assert not mp.plan((1.5, 2.0), (4.5, 2.0, 0.0)).ok


def test_missing_and_foreign_frame(maps, tmp_path):
    with pytest.raises(FileNotFoundError):
        MapPlanner().set_map_dir(tmp_path / "nope")
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "map.npz").write_bytes(b"not a map")
    with pytest.raises(MapFormatError):
        MapPlanner().set_map_dir(bad)
    gm = _scan_map(False)
    gm.meta["frame"] = "odom"
    gm.save(tmp_path / "odom" / "map")
    with pytest.raises(ValueError):
        MapPlanner().set_map_dir(tmp_path / "odom")


def test_door_report_helper(maps):
    spec = importlib.util.spec_from_file_location("build_sim_map", Path(__file__).resolve().parents[2] / "scripts/isaac/build_sim_map.py")
    old = sys.argv
    sys.argv = ["build_sim_map.py", "--scene", "x", "--out", "y"]
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)                      # parses args, imports no Kit (main guarded)
    finally:
        sys.argv = old
    man = {"objects": [{"id": "d0", "class": "door", "pose": [3.0, 2.0, 0.0], "door": {"state": "open", "swing_normal": [-1.0, 0.0]}}]}
    rep = mod.door_report(man, maps / "open")
    assert rep["d0"]["route_across"]["ok"] and (maps / "open" / "door_states.json").exists()
