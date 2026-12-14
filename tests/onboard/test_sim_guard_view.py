"""The sim page's safety-gate view (isaac/ui/guard_view) and the opt-in footprint guard wiring (isaac/footprint_sim_guard), without Kit."""
import math
from types import SimpleNamespace

import numpy as np

from humanoid_arc_bme.isaac.ui.guard_view import guard_view, stage_view, to_world
from humanoid_arc_bme.onboard.nav.footprint_guard import FootprintConfig, FootprintGuard
from test_footprint_guard import STAND, Frame, Src, box, floor

POSE = {"x": 2.0, "y": 1.0, "yaw": math.pi / 2}


def _guard(points, **cfg):
    t = [100.0]
    g = FootprintGuard(Src(Frame(points, 100.0)), depth=None, joints_fn=lambda: STAND, attitude_fn=lambda: (0.0, 0.0),
                       pose_fn=lambda: (0.0, 0.0, 0.0), cfg=FootprintConfig(require_depth=False, memory=True, **cfg), clock=lambda: t[0])
    return g


class Dist:
    label = "footprint guard (test)"

    def __init__(self, g):
        self.guard = g

    def view3d(self, max_points=12000, cell=0.03):
        return self.guard.view3d(max_points, cell)


def _rt(dist=None, info=None, mem=None):
    stage = SimpleNamespace(distance=dist, mode="ramp", _mem=mem or {})
    return SimpleNamespace(obstacle=stage, obstacle_info=info)


def test_to_world_rotates_and_shifts_body_points():
    # a point 1 m ahead (body x) of a robot at (2, 1) facing +y is at world (2, 2); z stays
    assert to_world([100, 0, 7], POSE) == [200, 200, 7]
    assert to_world([100, 0, 7], None) == [] and to_world([], POSE) == []


def test_stage_view_reports_reason_memory_and_source_and_has_no_infinity():
    info = {"distance": math.inf, "cap": 0.0, "scale": 0.0, "reason": "memory", "direction": 1, "warning": "w"}
    v = stage_view(_rt(Dist(_guard(floor())), info, {1: {"d0": 0.5, "travel": 0.1}}))
    assert v["reason"] == "memory" and v["distance"] is None and v["scale"] == 0.0 and v["memory"] == {"fwd": 0.4} and v["has_points"]
    assert v["source"].startswith("footprint") and v["guard"] is not None
    plain = stage_view(_rt(None, None))
    assert plain["reason"] is None and plain["memory"] == {} and not plain["has_points"]


def test_guard_view_flags_the_box_in_world_coordinates_and_masks_nothing_else():
    g = _guard(np.vstack([floor(), box(0.45)]))                      # 15 cm box 45 cm ahead (body x), as in the guard's own test
    g.update()
    v = guard_view(_rt(Dist(g)), pose=POSE)
    assert v["available"] and v["source"].startswith("footprint")
    hits = np.asarray(v["hits"], float).reshape(-1, 3)
    assert len(hits) and np.all(np.abs(hits[:, 0] - 200) < 30) and np.all(hits[:, 1] > 100 + 40)     # facing +y: ahead is world +y
    assert 0.40 <= v["fwd"] <= 0.50 and v["zone"]["half_width"] > 0 and v["pose"] == POSE


def test_guard_view_default_source_gives_runner_cells_and_says_so():
    v = guard_view(_rt(object()), runner_cells=lambda: [(1.0, 2.0), (1.1, 2.0)], pose=POSE)
    assert v["available"] and v["cells"] == [100, 200, 10, 110, 200, 10] and v["points"] == [] and "runner" in v["note"]
    assert guard_view(_rt(object()), runner_cells=None)["available"] is False


def test_guard_view_reports_a_failing_view_instead_of_raising():
    class Bad:
        def view3d(self, **kw):
            raise RuntimeError("boom")
    v = guard_view(_rt(Bad()), pose=POSE)
    assert v["available"] is False and "boom" in v["error"]


def test_footprint_install_replaces_the_stage_source_and_reads_on_sim_time():
    from humanoid_arc_bme.isaac import footprint_sim_guard as F

    pts = np.vstack([floor(), box(0.5)])
    sim = SimpleNamespace(t=100.0)
    state = SimpleNamespace(joint_names=list(STAND), joint_pos=[0.0] * len(STAND), imu=SimpleNamespace(quat=(1.0, 0.0, 0.0, 0.0)))
    est = SimpleNamespace(healthy=True, pose=SimpleNamespace(position=(0.0, 0.0, 0.0), yaw=lambda: 0.0))
    rig = SimpleNamespace(lidar_frame=lambda: Frame(pts, sim.t), depth=lambda name: None)
    ses = SimpleNamespace(rt=SimpleNamespace(state=state, obstacle=SimpleNamespace(distance=None)), localizer=SimpleNamespace(estimate=lambda t: est))
    bench = SimpleNamespace(ses=ses, rig=rig, sim=sim)
    import humanoid_arc_bme.onboard.nav.footprint_guard as FG
    orig = FG.DepthPoints
    FG.DepthPoints = lambda src, stride=4, start=False: SimpleNamespace(capture=lambda: None, latest=lambda: None)   # no depth camera in a unit test
    try:
        d = F.install(bench, cfg=FootprintConfig(require_depth=False, max_age_s=1.0, pose_jump_m=0.6))
    finally:
        FG.DepthPoints = orig
    assert ses.rt.obstacle.distance is d and d.guard.cfg.floor_plane is True
    assert 0.45 <= d(1) <= 0.60 and d.view3d()["scan"] is True
    d.clear_memory()


def test_env_switch_is_off_by_default(monkeypatch):
    from humanoid_arc_bme.isaac import footprint_sim_guard as F
    monkeypatch.delenv("G1_SIM_GUARD", raising=False)
    assert not F.wanted()
    monkeypatch.setenv("G1_SIM_GUARD", "footprint")
    assert F.wanted()


def test_server_routes_guard_and_clear_memory_need_the_token(monkeypatch):
    import pytest
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import humanoid_arc_bme.onboard.runtime.command_gateway as GW
    from humanoid_arc_bme.isaac.ui.server import create_ui_app

    monkeypatch.setattr(GW, "StackCommandService", lambda *a, **k: None)
    monkeypatch.setattr(GW, "create_app", lambda *a, **k: FastAPI())
    calls = []
    live = SimpleNamespace(ses=SimpleNamespace(stack=None, loop=SimpleNamespace(latest=None, lock=None)), sim=SimpleNamespace(t=0.0),
                           guard=lambda: {"available": True, "hits": [1, 2, 3]}, call=lambda name, **kw: calls.append(name) or {"ok": True})
    c = TestClient(create_ui_app(live, "tok"))
    assert c.get("/api/guard").status_code == 401 and c.post("/api/clear_memory").status_code == 401
    h = {"Authorization": "Bearer tok"}
    assert c.get("/api/guard", headers=h).json() == {"available": True, "hits": [1, 2, 3]}
    assert c.post("/api/clear_memory", headers=h).json() == {"ok": True} and calls == ["clear_memory"]


def test_runner_points_flags_only_corridor_points_in_occupied_cells():
    import numpy as np
    from types import SimpleNamespace as NS

    from humanoid_arc_bme.isaac.ui.guard_view import runner_points
    from humanoid_arc_bme.onboard.pipeline.perception.costmap import CostmapConfig, LocalCostmap

    cm = LocalCostmap(CostmapConfig())
    pts = np.array([[1.0, 0.0, 0.5]] * 5 + [[1.0, 0.9, 0.5]] * 5 + [[-1.0, 0.0, 0.5]] * 5)
    cm.update(pts, 1.0)
    r = NS(costmap=cm, cfg=NS(costmap_corridor="x", corridor_half_width=0.3, max_range=3.0), _cm_cloud=pts, footprint_half_width=lambda: 0.3)
    v = runner_points(r)
    assert v["n_hits"] == 5 and v["hits"][:3] == [100, 0, 50] and len(v["scan"]) == 45
