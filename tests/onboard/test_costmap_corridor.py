"""The 'phantom obstacle' of the Isaac runs (R7/R8): walls BESIDE the path are reported as an obstacle 0.2-0.4 m AHEAD by the inflated
costmap corridor (default, unchanged). The opt-in 'footprint' corridor counts only cells inside the swept body; a real obstacle ahead and a
wall that does encroach on the body still stop the robot."""

from __future__ import annotations

import dataclasses

from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner
from humanoid_arc_bme.onboard.stack import default_runner_config
from tests.onboard.test_door_relaxations import DK, DM, DOWN, Box
from tests.onboard.test_pipeline_runner import tick_in
from tests.onboard._depth_render import noisy, render
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame


def _walls(y):
    return [Box(-1.0, 3.0, y, y + 0.1, 2.0), Box(-1.0, 3.0, -y - 0.1, -y, 2.0)]


def _run(boxes, mode, n=12):
    r = PipelineRunner(dataclasses.replace(default_runner_config(), costmap_corridor=mode, footprint_subtract_inflation=True))
    o = None
    for i in range(n):
        t = i * 0.1
        o = r.tick(tick_in(t, None, cmd=(0.2, 0.0, 0.0), down=DepthFrame(t, noisy(render(DOWN, boxes), i), DK, DM)))
    return o, r


def test_side_walls_are_a_phantom_obstacle_ahead_in_the_default_corridor():
    o, r = _run(_walls(0.62), "inflated")
    assert o.command_out == (0.0, 0.0, 0.0) and "obstacle_stop" in o.safety.reasons
    assert 0.15 <= r._dist <= 0.45                                   # reported 0.2-0.4 m ahead, although nothing is ahead


def test_footprint_corridor_passes_side_walls_but_stops_for_real_obstacles():
    o, r = _run(_walls(0.62), "footprint")
    assert o.command_out[0] > 0.0, o.safety.reasons
    o, r = _run(_walls(0.62) + [Box(0.55, 0.7, -0.1, 0.1, 0.5)], "footprint")
    assert o.command_out == (0.0, 0.0, 0.0)
    o, r = _run(_walls(0.33), "footprint")                           # a wall inside the swept body (0.37 m)
    assert o.command_out == (0.0, 0.0, 0.0)


def test_nearest_cell_event_says_what_the_guard_stops_for():
    o, r = _run([Box(0.55, 0.7, -0.1, 0.1, 0.12)], "footprint")              # a 12 cm high box (a threshold, a toy)
    ev = [e for e in o.events if e.get("event") == "nearest_cell"]
    assert ev and ev[-1]["cell"] is not None and 0.5 <= ev[-1]["cell"][0] <= 0.75
    assert ev[-1]["points"] > 0 and ev[-1]["z_max"] <= 0.2                   # low: the log shows it is a low object, not a wall


def _run_cfg(boxes, n=12, **kw):
    r = PipelineRunner(dataclasses.replace(default_runner_config(), **kw))
    o = None
    for i in range(n):
        t = i * 0.1
        o = r.tick(tick_in(t, None, cmd=(0.2, 0.0, 0.0), down=DepthFrame(t, noisy(render(DOWN, boxes), i), DK, DM)))
    return o, r


def test_near_body_floor_returns_are_not_obstacles_but_a_low_box_still_stops():
    """Isaac R16: floor-height returns beside the feet (z up to ~0.10 m) became a costmap phantom; with near_body_min_z_m 0.12 the
    costmap ignores them, a 0.15 m box at the same place is still a costmap obstacle and stops the robot. (A SOLID low object in the
    corridor is also caught by the camera's corridor analysis, which this option does not touch.)"""
    bump = [Box(0.30, 0.42, -0.36, -0.26, 0.10)]                     # 0.33 m right / 0.38 m ahead, 10 cm high
    o, r = _run_cfg(bump, costmap_corridor="footprint")
    assert r.costmap.nearest_raw(0.37, 3.0) is not None              # without the filter: a costmap obstacle (the phantom)
    o, r = _run_cfg(bump, costmap_corridor="footprint", near_body_min_z_m=0.12)
    assert r.costmap.nearest_raw(0.37, 3.0) is None                  # filtered
    box = [Box(0.30, 0.42, -0.10, 0.10, 0.15)]                       # a real 15 cm box in the path
    o, r = _run_cfg(box, costmap_corridor="footprint", near_body_min_z_m=0.12)
    assert r.costmap.nearest_raw(0.37, 3.0) is not None and o.command_out == (0.0, 0.0, 0.0)
    o, r = _run_cfg([], costmap_corridor="footprint", near_body_min_z_m=0.12)
    assert o.command_out[0] > 0.0                                    # free floor passes
    import pytest
    from humanoid_arc_bme.onboard.pipeline.runner_config import RunnerConfig
    with pytest.raises(ValueError):
        PipelineRunner(RunnerConfig(near_body_min_z_m=0.2))           # never high enough to hide a 0.15 m box


def test_floor_relative_heights_survive_a_tilted_camera():
    """Isaac R17 S3: with the torso camera pitched a few degrees more than the IMU says (SONIC sway), floor points 0.6-0.7 m away rise
    above the costmap's 0.10 m band and become an obstacle. Heights from the frame's own floor fit remove that; a 0.15 m box stays."""
    import math as _m

    def run(boxes, rel, pitch_err_deg=6.0):
        r = PipelineRunner(dataclasses.replace(default_runner_config(), costmap_corridor="footprint", costmap_floor_relative=rel))
        o = None
        for i in range(12):
            t = i * 0.1
            fd = DepthFrame(t, noisy(render(DOWN, boxes, pitch_j=_m.radians(pitch_err_deg)), i), DK, DM)   # true camera pitched more
            o = r.tick(tick_in(t, None, cmd=(0.2, 0.0, 0.0), down=fd))
        return o, r
    o, r = run([], False)
    assert r.costmap.nearest_raw(0.37, 3.0) is not None               # the tilt makes the floor an obstacle
    o, r = run([], True)
    assert r.costmap.nearest_raw(0.37, 3.0) is None and o.command_out[0] > 0.0
    o, r = run([Box(0.55, 0.7, -0.1, 0.1, 0.15)], True)
    assert r.costmap.nearest_raw(0.37, 3.0) is not None                # still an obstacle (placed ~0.1 m farther by the tilt error itself)


def test_stale_near_field_memory_does_not_block_but_a_present_box_does():
    """Isaac R20: the 'blocked' cells had no points in the current frame (1 s decay memory near the feet). With near_fresh_radius_m a
    near cell needs this frame's points; an object still in view keeps stopping the robot."""
    def run(seq, **kw):
        r = PipelineRunner(dataclasses.replace(default_runner_config(), costmap_corridor="footprint", **{"footprint_subtract_inflation": True, **kw}))
        o = None
        for i, boxes in enumerate(seq):
            t = i * 0.1
            o = r.tick(tick_in(t, None, cmd=(0.2, 0.0, 0.0), down=DepthFrame(t, noisy(render(DOWN, boxes), i), DK, DM)))
        return o, r
    box = [Box(0.35, 0.45, -0.35, -0.28, 0.12)]                       # a transient return at the footprint edge (feet / misfit)
    seq = [box] * 3 + [[]] * 6                                         # gone after 0.3 s, within the 1 s decay
    o, r = run(seq)
    assert r.costmap.nearest_raw(0.37, 3.0) is not None                # old behaviour: remembered
    o, r = run(seq, near_fresh_radius_m=0.6)
    ign = r.costmap.fresh_near_mask(0.6)
    assert r.costmap.nearest_raw(0.37, 3.0, ignore=ign) is None
    real = [Box(0.40, 0.55, -0.10, 0.10, 0.15)]
    o, r = run([real] * 9, near_fresh_radius_m=0.6)
    assert r.costmap.nearest_raw(0.37, 3.0, ignore=r.costmap.fresh_near_mask(0.6)) is not None and o.command_out == (0.0, 0.0, 0.0)
