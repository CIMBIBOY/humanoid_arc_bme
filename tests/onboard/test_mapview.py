"""Map view, map service, map goals, resource monitor, Tailscale bind and the /api/map|goto|goal/cancel|resources routes."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from humanoid_arc_bme.onboard.pipeline.interfaces import LocalizerEstimate, Pose, yaw_pose
from humanoid_arc_bme.onboard.pipeline.perception.lidar import LidarFrame
from humanoid_arc_bme.onboard.runtime import cli
from humanoid_arc_bme.onboard.runtime.cli import LanRefused, build_operator, resolve_bind
from humanoid_arc_bme.onboard.runtime.mapview import MapService, MapView
from humanoid_arc_bme.onboard.runtime.resources import ResourceMonitor

from test_web import TOKEN, Args, req


# ---------------------------------------------------------------- MapView
def test_scan_is_moved_into_the_odom_frame_and_voxelized():
    mv = MapView(voxel=0.1)
    pose = yaw_pose(1.0, 2.0, 0.0, math.pi / 2)             # facing +y
    pts = np.array([[2.03, 0.0, 0.0], [2.06, 0.0, 0.0]])    # two points in the same 10 cm voxel
    assert mv.add_scan(pose, pts, 1.0) == 1
    mv.update_pose(pose, 1.0)
    snap = mv.snapshot()
    ix, iy, iz = snap["pts"]
    assert (ix * 0.1, iy * 0.1) == pytest.approx((1.0, 4.0), abs=0.11)   # body x = 2 m ahead of a +y-facing robot at (1, 2)


def test_self_returns_and_far_returns_are_dropped():
    mv = MapView(max_range=5.0)
    pts = np.array([[0.1, 0.0, 0.0], [6.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert mv.add_scan(Pose((0, 0, 0)), pts, 1.0) == 1
    assert mv.add_scan(Pose((0, 0, 0)), np.empty((0, 3)), 1.0) == 0
    assert mv.add_scan(Pose((0, 0, 0)), np.zeros((3, 2)), 1.0) == 0


def test_snapshot_omits_points_when_unchanged_and_limits_to_nearest():
    mv = MapView(voxel=0.1)
    pts = np.array([[1.0 + 0.2 * i, 0.0, 0.0] for i in range(40)])
    mv.add_scan(Pose((0, 0, 0)), pts, 1.0)
    mv.update_pose(Pose((0, 0, 0)), 1.0)
    full = mv.snapshot(max_points=10)
    assert len(full["pts"]) == 30
    xs = [v * 0.1 for v in full["pts"][0::3]]
    assert sum(x <= 3.0 for x in xs) >= 5 and max(xs) > 3.0      # half the nearest, half spread over the rest
    assert "pts" not in mv.snapshot(since_version=full["version"])
    mv.clear()
    assert mv.snapshot(since_version=full["version"])["pts"] == []


def test_trail_only_grows_with_movement_and_is_bounded():
    mv = MapView(trail_step=0.05, trail_max=50)
    for i in range(200):
        mv.update_pose(Pose((0.01 * i, 0.0, 0.0)), float(i))
    assert 10 <= len(mv.snapshot(trail_points=1000)["trail"]) <= 50
    mv.update_pose(Pose((5.0, 5.0, 0.0)), 1.0, healthy=False)    # an unhealthy pose is shown but never added to the trail
    assert mv.snapshot()["pose"]["healthy"] is False
    assert mv.snapshot(trail_points=1000)["trail"][-1][0] < 3.0


def test_oldest_voxels_are_evicted():
    mv = MapView(voxel=0.1, max_voxels=200)
    for k in range(20):
        mv.add_scan(Pose((0, 0, 0)), np.array([[1.0 + 0.1 * (10 * k + j), 0.0, 0.0] for j in range(10)]), float(k))
    assert mv.snapshot()["voxels"] <= 200


# ---------------------------------------------------------------- MapService
class FakeLidar:
    def __init__(self, stamp=1.0):
        self.frame = LidarFrame(stamp, np.array([[2.0, 0.0, 0.0], [2.0, 0.5, 0.2]]))

    def latest(self):
        return self.frame


class FakeLoc:
    def __init__(self, healthy=True, stamp=1.0, pose=None):
        self.est = LocalizerEstimate(stamp, pose or Pose((1.0, 2.0, 0.0)), (0.01,) * 6, healthy, "fake")

    def estimate(self, now):
        return self.est


class FakeNav:
    def __init__(self):
        self.fixes = []

    def external_pose(self, t, x, y, yaw):
        self.fixes.append((t, x, y, yaw))


def test_service_feeds_map_and_gives_the_pose_to_the_navigation_module():
    mv, nav = MapView(), FakeNav()
    svc = MapService(mv, FakeLidar(), FakeLoc(), nav=nav, clock=lambda: 1.0)
    svc.tick()
    assert nav.fixes == [(1.0, 1.0, 2.0, 0.0)] and svc.pose_fixes == 1
    assert mv.snapshot()["voxels"] == 2 and mv.scans == 1
    svc.tick()                                                   # same scan stamp: not merged twice
    assert mv.scans == 1


def test_service_ignores_an_unhealthy_pose_and_stale_scans():
    mv, nav = MapView(), FakeNav()
    MapService(mv, FakeLidar(), FakeLoc(healthy=False), nav=nav, clock=lambda: 1.0).tick()
    assert nav.fixes == [] and mv.scans == 0 and mv.snapshot()["pose"]["healthy"] is False
    MapService(mv, FakeLidar(stamp=5.0), FakeLoc(stamp=1.0), nav=nav, clock=lambda: 1.0).tick()
    assert mv.scans == 0                                         # scan and pose more than 0.3 s apart


def test_service_never_raises():
    class Boom:
        def estimate(self, now):
            raise RuntimeError("dlio died")

    svc = MapService(MapView(), None, Boom(), clock=lambda: 1.0)
    svc.tick()
    assert "dlio died" in svc.last_error


# ---------------------------------------------------------------- bind option
class A:
    def __init__(self, lan=False, bind=None):
        self.lan, self.bind = lan, bind


def test_bind_defaults_to_loopback_and_accepts_only_tailscale_addresses():
    assert resolve_bind(A()) == "127.0.0.1"
    assert resolve_bind(A(lan=True)) == "0.0.0.0"
    assert resolve_bind(A(bind="100.100.7.8")) == "100.100.7.8"
    for bad in ("192.168.1.5", "0.0.0.0", "10.0.0.1", "not-an-ip"):
        with pytest.raises(LanRefused):
            resolve_bind(A(bind=bad))


def test_bind_local_is_the_wifi_address_never_the_robot_network(monkeypatch):
    monkeypatch.setattr(cli, "lan_addresses", lambda: ["192.168.123.164", "100.73.1.2", "192.168.100.182", "172.17.0.1"])
    assert resolve_bind(A(bind="local")) == "192.168.100.182"
    monkeypatch.setattr(cli, "lan_addresses", lambda: ["192.168.123.164"])
    with pytest.raises(LanRefused):
        resolve_bind(A(bind="local"))
    with pytest.raises(LanRefused):
        cli.check_lan(A(bind="local"))          # needs the plain-HTTP acknowledgement


# ---------------------------------------------------------------- resources
def test_resource_snapshot_has_the_fields_the_ui_reads():
    snap = ResourceMonitor(ttl_s=0.0).snapshot()
    for k in ("cpu_pct", "cpu_mhz", "cpu_max_mhz", "load_avg", "mem", "gpu", "temps_c", "disk_free_gb", "procs", "clocks_locked"):
        assert k in snap
    assert all(0.0 <= v <= 100.0 for v in snap["cpu_pct"])
    assert snap["mem"]["total_mb"] > 0


# ---------------------------------------------------------------- HTTP routes
@pytest.fixture()
def server(tmp_path):
    rt, app, token = build_operator(Args(tmp_path))
    rt.mapview, rt.mapsvc = None, None
    app.make_server()
    rt.start()
    app.start()
    yield rt, app, f"http://127.0.0.1:{app.port}"
    rt.close()
    app.close()


def test_map_route_is_404_without_a_map_and_serves_voxels_with_one(server):
    rt, _, base = server
    code, body, _ = req(base + "/api/map")
    assert code == 404 and json.loads(body)["available"] is False
    rt.mapview = MapView()
    rt.mapview.add_scan(Pose((0, 0, 0)), np.array([[1.0, 0.0, 0.0]]), 1.0)
    rt.mapview.update_pose(Pose((0, 0, 0)), 1.0)
    code, body, _ = req(base + "/api/map")
    snap = json.loads(body)
    assert code == 200 and snap["voxels"] == 1 and len(snap["pts"]) == 3 and snap["pose"]["x"] == 0.0
    assert "pts" not in json.loads(req(base + f"/api/map?since={snap['version']}")[1])
    assert req(base + "/api/map", token=None)[0] == 401          # the map needs the token like everything else


def test_goto_is_refused_until_a_localizer_pose_exists_then_loads_an_odom_path(server):
    rt, _, base = server
    if rt.nav is None or not hasattr(rt.nav, "set_goal_odom"):
        pytest.skip("no navigation module in this configuration")
    code, body, _ = req(base + "/api/goto", {"goals": [[2.0, 1.0]]})
    if hasattr(rt.nav, "plan_goal"):      # click-to-go (patch 3): the route is planned on the map; this fixture has no planner, so it is refused.
        assert code == 409 and json.loads(body)["ok"] is False and json.loads(body)["reason"]   # the planned route itself: tests/onboard/test_click_to_go.py
        return
    assert code == 409 and "no localizer pose" in json.loads(body)["error"]
    rt.nav.external_pose(rt.clock(), 0.0, 0.0, 0.0)
    code, body, _ = req(base + "/api/goto", {"goals": [[2.0, 1.0]]})
    assert code == 200 and json.loads(body)["ok"] is True
    assert rt.nav.path_pts[-1] == [2.0, 1.0]
    assert req(base + "/api/goal/cancel", {})[0] == 200 and rt.nav.path_pts is None


@pytest.mark.parametrize("goals", [[], [[1.0]], [[1.0, 2.0, 3.0]], [[1e9, 0.0]], [["a", "b"]], [[float("nan"), 0.0]], "x", [[0.0, 0.0]] * 21])
def test_goto_rejects_bad_goals(server, goals):
    rt, _, base = server
    if rt.nav is None or not hasattr(rt.nav, "set_goal_odom"):
        pytest.skip("no navigation module in this configuration")
    assert req(base + "/api/goto", {"goals": goals})[0] == 400


def test_resources_route_and_ui_has_the_new_controls(server):
    rt, _, base = server
    code, body, _ = req(base + "/api/resources")
    assert code == 200 and "cpu_pct" in json.loads(body)
    html = req(base + "/")[1].decode()
    for needle in ("mapcv", "goalsend", "rescard", "R</b>, Space"):
        assert needle in html
    js = req(base + "/app.js")[1].decode()
    assert 'e.key === "r"' in js and 'keys.has("g")' in js


def test_something_gone_is_erased_even_when_some_scans_have_no_ray_there():
    from humanoid_arc_bme.onboard.runtime.mapview import MapView

    v = MapView(see_through=True, erase_scans=4)
    v._vox[(20, 0, 5)] = 0.0
    far, aside = [(20, 0, 5)], []
    seq = iter([far, aside, far, aside, far, aside, far])
    v._passed_through = lambda origin, world: list(next(seq))
    pose = SimpleNamespace(position=(0.0, 0.0, 0.0), rotation_matrix=lambda: np.eye(3), yaw=lambda: 0.0)
    for i in range(7):
        v.add_scan(pose, np.array([[0.0, 3.0, 0.5]]), 1.0 + i)
    assert (20, 0, 5) not in v._vox
