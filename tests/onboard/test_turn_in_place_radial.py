"""A turn in place is judged on the RADIAL distance from the body axis (the swept circle), not on the forward corridor distance (sim e2e
m4/m6/m8, 2026-12-15): a cell at (0.275, -0.325) read 0.275 m "ahead", under turn_clearance_m 0.32, and refused every turn although it is
0.43 m from the axis. And the stop detail names the source that really stopped the robot, not a camera term that was not part of it."""
from __future__ import annotations

import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage
from humanoid_arc_bme.onboard.nav.turn_sides import radial_sides
from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner, RunnerClearance, RunnerConfig
from test_pipeline_runner import DT, fwd_frame, tick_in, warm


def _cell(r, t, x, y):
    cm = r.costmap
    cm._last_seen[int(np.argmin(np.abs(cm._cx - x))), int(np.argmin(np.abs(cm._cy - y)))] = t


def _warm(**cfg):
    cfg.setdefault("camera_obstacles", False)               # the robot default (tests/onboard/conftest.py flips it for the fusion tests)
    r = PipelineRunner(RunnerConfig(**cfg))
    _, t = warm(r)
    return r, t


def test_radial_sides_is_the_distance_from_the_axis_per_side():
    left, right = radial_sides(np.array([[0.275, -0.325], [0.5, 0.0], [-0.2, 0.1], [0.1, 0.9]]), 0.05)
    assert right == pytest.approx(math.hypot(0.275, 0.325) - 0.025) and left == pytest.approx(0.475)     # behind and far beside: ignored
    assert radial_sides(np.zeros((0, 2)), 0.05) == (math.inf, math.inf)


def test_runner_reports_the_swept_circle_distance_of_a_corner_cell():
    r, t = _warm()
    _cell(r, t, 0.275, -0.325)
    left, right = r.turn_sides(t)
    assert left == math.inf and right == pytest.approx(math.hypot(0.275, 0.325) - 0.5 * r.costmap.cfg.resolution, abs=0.03)
    assert right > 0.32                                     # outside the swept circle, although x is 0.275 m


def test_the_stage_turns_next_to_a_corner_cell_and_still_refuses_a_cell_inside_the_circle():
    r, t = _warm()
    clock = lambda: t                                       # noqa: E731
    st = ObstacleStage(RunnerClearance(r, clock=clock), turn_clearance_m=0.32, turn_clearance_away_m=0.25)
    _cell(r, t, 0.275, -0.325)
    r.tick(tick_in(t, fwd_frame(t, seed=1), cmd=(0.0, 0.0, 0.3)))
    out = st.apply((0.0, 0.0, 0.3))
    assert out.cmd[2] != 0.0, out                           # old code: blocked at the forward distance 0.275 m
    r2, t2 = _warm()
    st2 = ObstacleStage(RunnerClearance(r2, clock=lambda: t2), turn_clearance_m=0.32, turn_clearance_away_m=0.25)
    _cell(r2, t2, 0.25, -0.1)                               # 0.27 m from the axis: the arms would sweep into it
    r2.tick(tick_in(t2, fwd_frame(t2, seed=1), cmd=(0.0, 0.0, 0.3)))
    assert st2.apply((0.0, 0.0, 0.3)).cmd == (0.0, 0.0, 0.0)


def test_turn_sides_unknown_without_a_valid_reading_or_with_the_camera_as_obstacle_sensor():
    r = PipelineRunner()
    assert r.turn_sides(0.0) is None                        # never ticked
    r, t = _warm(camera_obstacles=True)
    assert r.turn_sides(t) is None                          # a camera distance has no sideways position: the corridor rule decides


def test_stop_detail_does_not_name_an_unused_camera_term_as_the_limiting_source():
    r, t = _warm()                                          # camera_obstacles False: lidar + cost map only
    _cell(r, t, 0.3, 0.0)
    out = None
    for i in range(3):
        _cell(r, t + i * DT, 0.3, 0.0)
        out = r.tick(tick_in(t + i * DT, fwd_frame(t + i * DT, seed=i + 5), cmd=(0.2, 0.0, 0.0)))
    sd = out.stop_detail
    assert sd is not None and sd["limiting"] == "costmap", sd
    assert sd["camera_used"] is False and sd["distances"]["camera_drop"] is None and sd["distances"]["camera_obstacle"] is None
