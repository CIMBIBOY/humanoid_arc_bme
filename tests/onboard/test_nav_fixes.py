"""Nav stack review 2026-11-28, fixes 1 and 2 (fix 3 is tests/navmap/test_replan_remaining.py; fix 4 was in the removed click-to-go Isaac harness).

Fix 1: every distance term (camera, lidar, cost map) is a distance AHEAD from the body axis, the same reference as the stage's d_stop / hard floor;
the cost-map term no longer loses the 0.30 m inflation radius (a wall at raw 0.73 m read 0.43 = d_stop and stopped the robot 0.3 m early).
Fix 2: the stage memory releases after the live reading stayed > 0.15 m beyond it for 3 s, but only for remembered points the camera could see.
"""
import dataclasses
import math

import pytest

from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame
from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner, RunnerConfig
from humanoid_arc_bme.onboard.stack import default_runner_config
from test_pipeline_lidar import run as lidar_run
from tests.onboard._depth_render import noisy, render
from tests.onboard.test_door_relaxations import DK, DM, DOWN, Box
from tests.onboard.test_pipeline_runner import tick_in

TABLE = ((0.30, 0.162), (0.40, 0.196), (0.50, 0.337))       # config/obstacle_stopdist_example.yaml: d_stop(0.3 m/s) = 0.432 m


FWD_CFG = dataclasses.replace(RunnerConfig(), costmap_corridor="footprint")      # forward camera + lidar (the test_pipeline_lidar rig)


def wall(d):
    """A wide, 0.6 m high wall whose front face is d m ahead of the body axis."""
    return [Box(d, d + 0.1, -0.7, 0.7, 0.6)]


def _stage(src, **kw):
    t = [0.0]
    st = ObstacleStage(distance=src, mode="stopdist", stop_table=TABLE, reaction_s=0.4, stop_margin_m=0.15, memory_confirm_frames=3,
                       memory_confirm_s=0.3, measured_yaw=0.0, clock=lambda: t[0], **kw)

    def run(cmd, secs, dt=0.02, yaw_rate=0.0):
        r = None
        for _ in range(int(round(secs / dt))):
            t[0] += dt
            if yaw_rate and st.measured_yaw is not None:
                st.measured_yaw += yaw_rate * dt
            r = st.apply(cmd)
        return r
    return st, run, t


# ------------------------------------------------------------------------------------------------ fix 1: one reference for every term
def _down_parts(d, **cfg):
    r = PipelineRunner(dataclasses.replace(default_runner_config(), costmap_corridor="footprint", **cfg))
    o = None
    for i in range(8):
        t = i * 0.1
        o = r.tick(tick_in(t, None, cmd=(0.2, 0.0, 0.0), down=DepthFrame(t, noisy(render(DOWN, wall(d)), i), DK, DM)))
    return r._parts, o


@pytest.mark.parametrize("d", (0.35, 0.45, 0.55, 0.65, 0.73, 0.85))
def test_camera_and_costmap_terms_are_axis_distances_of_the_same_wall(d):
    p, _ = _down_parts(d)
    cam, cm = p["camera_obstacle"], p["costmap"]
    assert d - 0.02 <= cam <= d + 0.02                                   # camera: the wall face
    assert d - 0.06 <= cm <= d + 0.005                                   # cost map: the wall's 5 cm cell, near edge: never farther than the wall
    assert abs(cam - cm) <= 0.065                                        # one cell apart, not the 0.30 m inflation


@pytest.mark.parametrize("d", (0.35, 0.45, 0.55, 0.65, 0.73, 0.85))
def test_old_reading_is_still_available_and_reads_030_less(d):
    new, _ = _down_parts(d)
    old, _ = _down_parts(d, footprint_subtract_inflation=True)
    assert old["costmap"] == pytest.approx(max(0.0, new["costmap"] - 0.30), abs=1e-6)


@pytest.mark.parametrize("d", (0.35, 0.40, 0.48, 0.60, 0.73, 0.90))
def test_a_real_wall_stops_the_stage_at_the_same_distance_through_every_term(d):
    """Each term alone feeds the stage (stopdist, d_stop 0.432 m at 0.3 m/s). The three agree on the stop distance within one cell (5 cm)."""
    p, _ = _down_parts(d)
    lidar = lidar_run(d, 0, 70.0, cfg=FWD_CFG, boxes=wall(d))[0]._parts["lidar"]
    stops = {}
    for name, v in (("camera", p["camera_obstacle"]), ("costmap", p["costmap"]), ("lidar", lidar)):
        assert v not in (None, "inf"), (name, d)
        st, run, _ = _stage(lambda dr, v=v: v if dr == 1 else None, memory_s=0.0)
        stops[name] = run((0.3, 0.0, 0.0), 0.1).reason == "stopdist"
    if d <= 0.38:
        assert all(stops.values()), (d, stops)                          # inside d_stop by any measure: every term stops
    if d >= 0.55:
        assert not any(stops.values()), (d, stops)                      # clear by any measure: no term stops (the old costmap stopped at 0.73)
    # never LESS protection than d_stop: a term may stop early (cell edge), never late
    if d < 0.432 - 0.02:
        assert stops["costmap"] and stops["camera"]


def test_the_review_wall_at_0_725_no_longer_reads_below_d_stop():
    """n1#2 / n3#1: a cell at raw 0.725 m read 0.425 (7 mm under d_stop 0.432) and stopped the robot; it now reads ~0.70 (the cell edge)."""
    p_old, _ = _down_parts(0.73, footprint_subtract_inflation=True)
    p_new, _ = _down_parts(0.73)
    assert p_old["costmap"] < 0.45 and 0.65 <= p_new["costmap"] <= 0.735
    st, run, _ = _stage(lambda d: p_new["costmap"] if d == 1 else None, memory_s=0.0)
    assert run((0.3, 0.0, 0.0), 0.2).reason == "clear"


def test_a_real_close_obstacle_is_never_given_less_than_the_hard_floor():
    """Reading < hard floor (0.30 m) stays a HARD cut through the cost-map term; a wall at 0.33 m reads under it."""
    p, o = _down_parts(0.33)
    assert p["costmap"] < 0.33 and o.command_out[0] < 0.01
    st, run, _ = _stage(lambda d, v=p["costmap"]: v if d == 1 else None, memory_s=0.0, hard_floor_m=0.30)
    r = run((0.3, 0.0, 0.0), 0.1)
    assert r.reason == "stopdist" and r.distance < 0.33 and r.cmd[0] == 0.0


def test_lidar_term_through_the_runner_matches_the_wall():
    for d in (0.45, 0.55, 0.65):
        r = lidar_run(d, 0, 70.0, cfg=FWD_CFG, boxes=wall(d))[0]
        assert d - 0.06 <= r._parts["lidar"] <= d + 0.02 and d - 0.06 <= r._parts["costmap"] <= d + 0.005


# ------------------------------------------------------------------------------------------------ fix 2: memory release by far readings
def _n3_stage(mem=0.425, **kw):
    """The live source reads `mem` for 0.5 s (latches), then whatever x['v'] says."""
    x = {"v": mem}
    st, run, t = _stage(lambda d: x["v"] if d == 1 else None, **kw)
    run((0.3, 0.0, 0.0), 0.5)
    assert st._mem and st._mem[1]["d0"] == pytest.approx(mem)
    return st, run, x


def test_n3_1_memory_0425_released_after_3_s_of_live_0_7_to_0_9():
    st, run, x = _n3_stage(0.425)
    x["v"] = 0.8
    waited, r = 0.0, None
    while waited < 8.0:                                                  # the review: constant for 6-10 s, 'no motion' STOP
        r = run((0.3, 0.0, 0.0), 0.1)
        waited += 0.1
        if r.reason == "clear":
            break
        assert r.reason == "stopdist"
    assert 2.9 <= waited <= 3.6, waited                                  # memory_release_s 3.0 s from the first far reading
    assert r.cmd[0] > 0.0


def test_release_clock_restarts_on_a_nearer_reading_and_a_blip_does_not_release():
    st, run, x = _n3_stage(0.60)
    x["v"] = 0.9
    run((0.0, 0.0, 0.0), 2.0)
    x["v"] = 0.62                                                        # within memory (0.54 after the latch walk) + 0.15: not 'well beyond'
    run((0.0, 0.0, 0.0), 0.5)
    x["v"] = 0.9
    run((0.0, 0.0, 0.0), 2.0)
    assert st._mem and st._mem[1]["d0"] == pytest.approx(0.60)          # 2.0 + 0.5 + 2.0: no 3 s run in a row
    run((0.0, 0.0, 0.0), 1.2)
    assert not st._mem or st._mem[1]["d0"] != pytest.approx(0.60)


def test_memory_inside_the_camera_blind_zone_is_not_released_by_far_readings():
    for mem in (0.30, 0.39):                                             # the camera is blind (blind_until ~0.38 m) and the lidar inside ~1 m
        st, run, x = _n3_stage(mem, turn_memory_close_s=0.0)
        x["v"] = math.inf                                               # the live sensors say 'nothing' (they cannot see a low box here)
        run((0.0, 0.0, 0.0), 12.0)
        assert st._mem and st._mem[1]["d0"] == pytest.approx(mem), mem
        assert run((0.3, 0.0, 0.0), 0.1).cmd[0] == 0.0
    st, run, x = _n3_stage(0.41)                                         # just above the blind zone: the camera sees it
    x["v"] = math.inf
    run((0.0, 0.0, 0.0), 3.5)
    assert not st._mem


def test_measured_turn_release_is_unchanged_for_the_blind_zone():
    st, run, x = _n3_stage(0.30, turn_memory_close_s=0.0)
    x["v"] = math.inf
    run((0.0, 0.0, 0.0), 1.0, yaw_rate=1.7)                              # measured 1.7 rad > pi/2: beside the robot
    assert not st._mem


def test_a_real_obstacle_that_reappears_relatches_and_stops_again():
    st, run, x = _n3_stage(0.50)
    x["v"] = 0.9
    run((0.0, 0.0, 0.0), 3.5)
    assert not st._mem or st._mem[1]["d0"] > 0.8                         # released
    x["v"] = math.inf
    run((0.3, 0.0, 0.0), 0.5)
    x["v"] = 0.40                                                        # the obstacle is read again, nearer than d_stop
    assert run((0.3, 0.0, 0.0), 0.02).reason == "stopdist"               # the live reading stops at once ...
    run((0.3, 0.0, 0.0), 0.5)
    assert st._mem and st._mem[1]["d0"] == pytest.approx(0.40)           # ... and re-latches after the 3-tick debounce
    x["v"] = math.inf                                                    # then leaves the view (blind zone): the memory holds it
    assert run((0.3, 0.0, 0.0), 0.2).reason == "stopdist"


def test_release_is_off_with_memory_release_s_zero_and_validated():
    st, run, x = _n3_stage(0.60, memory_release_s=0.0)
    x["v"] = math.inf
    run((0.0, 0.0, 0.0), 20.0)
    assert st._mem and st._mem[1]["d0"] == pytest.approx(0.60)
    with pytest.raises(ValueError):
        ObstacleStage(memory_release_s=-1.0)
    with pytest.raises(ValueError):
        ObstacleStage(memory_travel_gain=0.0)


def test_travel_away_is_not_over_integrated_from_the_sent_command():
    """Backing away at 0.3 m/s for 1.1 s: the sent command says 0.33 m (> memory_clear_back_m 0.30 = released); SONIC walks ~0.77x."""
    def back(**kw):
        x = {"v": 0.6}
        st, run, t = _stage(lambda d: x["v"] if d == 1 else math.inf, memory_release_s=0.0, **kw)
        run((0.0, 0.0, 0.0), 0.5)
        run((-0.3, 0.0, 0.0), 1.1)
        run((0.0, 0.0, 0.0), 0.1)                                         # the next forward reading evaluates the release
        return bool(st._mem)
    assert back(memory_travel_gain=1.0) is False                          # the old integration released it
    assert back() is True                                                 # default gain 0.75: 0.25 m: kept
    assert back(measured_speed=0.1) is True                               # a measured speed (when wired) caps it further


def test_travel_toward_keeps_the_full_command():
    x = {"v": 0.9}
    st, run, t = _stage(lambda d: x["v"] if d == 1 else math.inf, memory_release_s=0.0)
    run((0.0, 0.0, 0.0), 0.5)
    run((0.3, 0.0, 0.0), 1.0)
    assert st._mem[1]["travel"] == pytest.approx(0.3, abs=0.03)
