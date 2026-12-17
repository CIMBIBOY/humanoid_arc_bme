import math

import numpy as np

from humanoid_arc_bme.onboard.nav.local_route import route, steer


def wall(x, ys):
    return [(x, y) for y in ys]


def clearance(path, cells):
    return min(math.dist(p, c) for p in path for c in cells)


def test_straight_when_nothing_is_there():
    assert steer([(0.0, 1.5)], (2.0, 0.0)) is None                       # nothing in the straight line: head for the person
    at = steer([(1.0, 0.0)], (2.2, 0.0))
    assert at is not None and abs(at[1]) > 0.05                          # something in it: a point beside it


def test_goes_round_a_box():
    box = [(1.0, y) for y in np.arange(-0.2, 0.21, 0.05)]
    path = route(box, (2.2, 0.0))
    assert path and clearance(path, box) >= 0.25 and max(abs(y) for _x, y in path) > 0.4


def test_finds_the_middle_of_a_door_from_off_centre():
    door = wall(1.0, np.r_[np.arange(0.425, 2.0, 0.05), -np.arange(0.425, 2.0, 0.05)])          # 0.8 m opening
    door = [(x, y + 0.2) for x, y in door]                                                       # the robot is 0.2 m off its centre
    path = route(door, (2.2, 0.2))
    through = [y for x, y in path if 0.9 <= x <= 1.1]
    assert path and through and all(abs(y - 0.2) <= 0.15 for y in through)


def test_no_way_is_said():
    assert route(wall(0.6, np.arange(-2.0, 2.0, 0.05)), (2.0, 0.0)) == []


def test_nothing_in_the_straight_line_means_straight_and_no_pull_to_one_side():
    assert steer([(0.6, 0.8)], (0.7, 0.0)) is None and steer([], (2.0, 0.0)) is None
    path = route([(1.0, 1.5)], (2.0, 0.0))
    assert all(abs(y) < 1e-9 for _x, y in path)                          # the grid is not offset sideways


def test_the_run_log_keeps_every_leg_sample(tmp_path):
    from types import SimpleNamespace

    from humanoid_arc_bme.onboard.runtime.runlog import RunLog

    log = RunLog(tmp_path, state_log_hz=0)
    meta_free = SimpleNamespace
    for stamp in (1.0, 1.0, 1.02):
        st = SimpleNamespace(stamp=stamp, joint_pos=[0.1] * 29)
        try:
            log.state(st, meta_free())
        except Exception:  # noqa: BLE001 - the thinned full row is not under test
            pass
    log.close()
    assert len((tmp_path / "legs.jsonl").read_text().splitlines()) == 2


def test_forget_people_drops_only_tall_things_no_longer_seen():
    from humanoid_arc_bme.onboard.nav.footprint_guard import FootprintConfig, FootprintGuard

    now = [0.0]
    g = FootprintGuard.__new__(FootprintGuard)
    g.cfg, g.clock, g._last_hit = FootprintConfig(), lambda: now[0], {}
    mem = np.array([(-0.5, 0.0, 1.2, 0), (-0.5, 0.3, 0.3, 0), (-0.2, 0.0, 1.2, 0)])   # person, box, tall thing very close
    none = np.zeros(0, dtype=np.int64)
    g._unexpired(mem, none)
    now[0] = 3.0
    assert len(g._unexpired(mem, none)) == 3                                # switch off: remembered as before
    g.forget_people = True
    kept = g._unexpired(mem, none)
    assert [round(float(x), 1) for x in kept[:, 0]] == [-0.5, -0.2] and kept[0, 2] < 0.9


def test_stale_marks_leave_the_planner_map_but_the_floor_and_far_things_stay():
    from humanoid_arc_bme.onboard.runtime.mapview import MapView

    view = MapView(voxel=0.1)
    cells = {(x, 0, 0): 100.0 for x in range(-10, 60)}          # floor
    for z in range(1, 10):
        cells[(10, 0, z)] = 90.0                                # 1 m ahead, unseen for 10 s: gone
        cells[(10, 5, z)] = 99.5                                # seen just now: stays
        cells[(50, 0, z)] = 90.0                                # 5 m away: stays
    cells[(12, -5, 2)] = 90.0                                   # low: stays
    view._vox = cells
    view._pose = {"x": 0.0, "y": 0.0, "z": 0.8, "yaw": 0.0, "stamp": 100.0, "healthy": True, "sigma_m": None}
    cols = lambda: {(int(i), int(j)) for i, j, k in view.arrays()[0] if k >= 2}
    assert (10, 0) in cols()                                    # off: unchanged
    view.set_forget_stale(True)
    assert cols() == {(10, 5), (50, 0), (12, -5)} and (10, 0, 0) in {tuple(int(v) for v in c) for c in view.arrays()[0]}


def test_route_clearance_comes_from_the_config_widest_first_and_falls_back(monkeypatch):
    import numpy as np
    import yaml

    from humanoid_arc_bme.onboard.paths import CONFIG_DIR
    from humanoid_arc_bme.onboard.runtime import planner2d

    cfg = yaml.safe_load((CONFIG_DIR / "robot_runtime.yaml").read_text())["planner"]["route_clearance_m"]
    assert cfg == [0.55, 0.45]
    seen = []

    class Route(list):
        partial = False

    def fake(idx, voxel, start, goal, inflate_m=None, **kw):
        seen.append(inflate_m)
        if inflate_m is not None and inflate_m > 0.4:
            raise ValueError("no route")                 # too narrow for 0.55 and 0.45
        return Route()

    monkeypatch.setattr(planner2d, "_plan", fake)
    planner2d.plan(np.zeros((0, 3), np.int32), 0.1, (0, 0), (1, 0), widths=cfg)
    assert seen == [0.55, 0.45, None]                    # neither width fits: then the planner's own default (None)
    seen.clear()
    planner2d.plan(np.zeros((0, 3), np.int32), 0.1, (0, 0), (1, 0), closest_ok=True, widths=[0.5])
    assert seen[0] == 0.5
