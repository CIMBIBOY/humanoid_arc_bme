"""Navmap service, 2026-11-28 nav review fix 3: (a) a replan is judged against the REMAINING length of the previous plan (from the current
pose), a detour around a real obstacle is allowed (detour_max_m), the same path again is not; (b) a stop that came from memory only (stop_detail
limiting=memory, no live distance, zero live costmap points) never paints a lethal disc. Numbers are the review's (n1#0 3.73 vs 3.27, n2#1 4.23
vs 3.19, 2.01 vs 2.05 total with the robot partway)."""
import math

from humanoid_arc_bme.navmap.service import FAILED, RUNNING
from tests.navmap.test_goal_service import make, start, tick_for


def _stop(gw, xy, source="camera_obstacle", n=30, limiting=None, dists=None, reasons=("obstacle_stop",)):
    """A runner stop with the agreed nearest_cell + the stop_detail ('guard') the gateway reports."""
    lim = limiting or source
    d = dists if dists is not None else {"camera_obstacle": 0.5, "camera_drop": None, "costmap": None, "lidar": None, "memory": 0.5}
    gw.safety, gw.reasons = "stop", list(reasons)
    gw.nearest_cell = {"xy": list(xy), "z": [0.1, 1.2], "n_points": n, "source": source}
    gw.guard = {"event": "stop_detail", "limiting": lim, "distances": d}


def _patch(gw):
    base = gw.status
    gw.nearest_cell, gw.guard = None, None

    def status():
        st = base()
        if gw.nearest_cell is not None and gw.safety == "stop":
            st["nearest_cell"], st["guard"] = gw.nearest_cell, gw.guard
        return st
    gw.status = status


def _blocked_cells(pl):
    return [c for c in pl.calls[-1]["dyn"] if c[2] == "blocked"]


MEM_DISTS = {"camera_obstacle": 0.903, "camera_drop": None, "costmap": None, "lidar": None, "memory": 0.289}     # n1#0: memory 0.289, camera 0.903


# ------------------------------------------------------------------------------------------------ (a) remaining-length baseline
def test_review_numbers_a_detour_longer_than_the_total_passes_when_a_real_obstacle_was_painted():
    for total, replan in ((3.27, 3.73), (3.19, 4.23)):                         # n1#0, n2#1: both FAILED 'no progress' before
        svc, gw, pl, env, clock, _ = make()
        _patch(gw)
        start(svc, (total, 0.0, 0.0))                                           # straight plan: geometry = total
        pl.lengths = [replan]
        env["pose"] = (0.05, 0.0, 0.0)                                          # barely moved: remaining ~ total
        _stop(gw, (1.2, 0.0))
        tick_for(svc, clock, 3.3)
        assert svc.s.state == RUNNING and svc.s.replans == 1, (total, replan, svc.s.reason)
        assert _blocked_cells(pl)                                               # the live obstacle IS painted


def test_review_numbers_partway_robot_judged_against_what_is_left():
    # 2.05 m plan, the robot is 0.8 m along: 1.25 m left. A 2.01 m replan is a 0.76 m detour (fine) - but it is NOT shorter than what is left.
    svc, gw, pl, env, clock, _ = make()
    _patch(gw)
    start(svc, (2.05, 0.0, 0.0))
    pl.lengths = [2.01]
    env["pose"] = (0.8, 0.0, 0.0)
    _stop(gw, (1.4, 0.0))
    tick_for(svc, clock, 3.3)
    assert svc.s.state == RUNNING and svc.s.replans == 1 and svc.s.prev_len_m == 2.01
    # the same numbers WITHOUT a painted obstacle (memory only): the replan is not shorter than the 1.25 m left -> no progress, not a detour
    svc, gw, pl, env, clock, _ = make()
    _patch(gw)
    start(svc, (2.05, 0.0, 0.0))
    pl.lengths = [2.01]
    env["pose"] = (0.8, 0.0, 0.0)
    _stop(gw, (1.4, 0.0), source="memory", n=0, dists=MEM_DISTS)
    tick_for(svc, clock, 3.3)
    assert svc.s.replans == 0 and svc.s.state == RUNNING and svc.s.retries == 1      # waits (the memory may release) instead of failing at once


def test_detour_is_bounded_and_replan_cap_stays():
    svc, gw, pl, env, clock, _ = make()
    _patch(gw)
    start(svc, (3.0, 0.0, 0.0))
    pl.lengths = [3.0 + svc.cfg.detour_max_m + 0.3]                              # far too long a detour
    env["pose"] = (0.4, 0.0, 0.0)                                                # moved >= 0.3 m: no retry-wait, the rule decides
    _stop(gw, (1.2, 0.0))
    tick_for(svc, clock, 3.3)
    assert svc.s.state == FAILED and "no progress" in svc.s.reason and "left of the previous plan" in svc.s.reason
    svc, gw, pl, env, clock, _ = make()                                          # max_replans 3 still ends a chain of accepted detours
    _patch(gw)
    start(svc, (30.0, 0.0, 0.0))
    for i in range(3):
        pl.lengths = [29.0 - 0.5 * i + 0.5]
        env["pose"] = (0.6 * (i + 1), 0.0, 0.0)
        _stop(gw, (1.0 + 3 * i, 0.0))
        tick_for(svc, clock, 3.3)
        assert svc.s.replans == i + 1 and svc.s.state == RUNNING
        gw.safety, gw.state = "ok", "running"
        svc.tick()
    env["pose"] = (2.4, 0.0, 0.0)
    _stop(gw, (9.0, 0.0))
    tick_for(svc, clock, 3.3)
    assert svc.s.state == FAILED and "replan cap" in svc.s.reason


# ------------------------------------------------------------------------------------------------ (b) memory-only stops paint nothing
def test_memory_only_stop_does_not_paint_a_wall():
    svc, gw, pl, env, clock, _ = make()
    _patch(gw)
    start(svc, (3.27, 0.0, 0.0))
    pl.lengths = [3.0]
    env["pose"] = (0.5, 0.0, 0.0)
    _stop(gw, (1.0, 0.0), source="memory", n=0, dists=MEM_DISTS)               # stop_detail limiting=memory, camera 0.903, n_points 0
    tick_for(svc, clock, 3.3)
    assert not _blocked_cells(pl) and not svc.s.dynamic
    assert any(e["kind"] == "blocked_cells_skipped" for e in svc.events)


def test_zero_live_points_or_no_live_distance_paints_nothing():
    for kw in (dict(source="costmap", n=0, dists={"camera_obstacle": None, "camera_drop": None, "costmap": 0.4, "lidar": None, "memory": 0.4}),
               dict(source="camera_obstacle", n=0, limiting="memory", dists=MEM_DISTS),                     # limiting=memory wins over the cell's source
               dict(source="camera_obstacle", n=0, dists={"camera_obstacle": None, "camera_drop": None, "costmap": None, "lidar": None, "memory": 0.3})):
        svc, gw, pl, env, clock, _ = make()
        _patch(gw)
        start(svc, (3.27, 0.0, 0.0))
        pl.lengths = [2.5]
        env["pose"] = (0.5, 0.0, 0.0)
        _stop(gw, (1.0, 0.0), **kw)
        tick_for(svc, clock, 3.3)
        assert not svc.s.dynamic, kw


def test_real_live_stops_still_paint_whatever_the_sensor():
    for src, d in (("camera_obstacle", {"camera_obstacle": 0.5, "memory": 0.5}), ("lidar", {"lidar": 0.5, "memory": 0.5}),
                   ("costmap", {"costmap": 0.5, "camera_obstacle": 0.9, "memory": 0.5})):
        svc, gw, pl, env, clock, _ = make()
        _patch(gw)
        start(svc, (3.27, 0.0, 0.0))
        pl.lengths = [3.0]
        env["pose"] = (0.5, 0.0, 0.0)
        _stop(gw, (1.2, 0.3), source=src, n=12 if src != "lidar" else 0, dists={"camera_obstacle": None, "camera_drop": None, "costmap": None, "lidar": None, **d})
        tick_for(svc, clock, 3.3)
        cells = _blocked_cells(pl)
        assert cells and len(cells) <= 40 and all(math.dist(c[:2], (1.2, 0.3)) <= 0.36 for c in cells), src
