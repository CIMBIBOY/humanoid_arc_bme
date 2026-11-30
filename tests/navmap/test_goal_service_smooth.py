"""GoalService in the SMOOTH mode (default): the whole polyline goes to the executor once as Route(continuous=True)."""
import math

from humanoid_arc_bme.navmap.service import FAILED, SUCCEEDED, GoalConfig
from humanoid_arc_bme.onboard.command.types import Route

from tests.navmap.test_goal_service import blocked, finish_leg, make, start


def smooth(**cfg):
    cfg["smooth_path"] = True
    out = make(**cfg)
    out[2].mid = [(2.0, 0.0), (2.0, 2.0)]
    return out


def test_default_config_is_smooth_and_yaml_section_is_read(tmp_path):
    assert GoalConfig().smooth_path is True
    p = tmp_path / "a.yaml"
    p.write_text("nav:\n  smooth_path: false\n  unknown_key: 3\n")
    assert GoalConfig.from_autonomy(p).smooth_path is False
    assert GoalConfig.from_autonomy().smooth_path is True        # config/autonomy.yaml ships smooth_path: true


def test_whole_polyline_is_one_continuous_route():
    svc, gw, pl, env, clock, _ = smooth()
    start(svc, goal=(2.0, 3.0, 0.0))
    assert len(gw.routes) == 1
    r = gw.routes[0]
    assert isinstance(r, Route) and r.continuous and r.relax and r.waypoints[0] == (2.0, 0.0) and r.waypoints[-1] == (2.0, 3.0)


def test_old_flag_keeps_leg_by_leg():
    svc, gw, pl, env, clock, _ = make(smooth_path=False)
    pl.mid = [(2.0, 0.0), (2.0, 2.0)]
    start(svc, goal=(2.0, 3.0, 0.0))
    assert len(gw.routes) == 1 and not gw.routes[0].continuous and len(gw.routes[0].waypoints) == 1
    finish_leg(svc, gw, env, to=(2.0, 0.0))
    assert len(gw.routes) == 2


def test_no_leg_resubmit_and_no_final_approach_hop():
    svc, gw, pl, env, clock, _ = smooth()
    start(svc, goal=(2.0, 3.0, 0.0))
    env["pose"] = (2.0, 2.3, math.pi / 2)                       # the executor ends 0.7 m short (beyond the 0.45 tolerance, inside final_approach_max)
    gw.state = "succeeded"
    svc.tick()
    assert svc.s.state == FAILED and len(gw.routes) == 1         # the old mode would have replanned a final-approach hop here
    svc2, gw2, pl2, env2, clock2, _ = smooth()
    start(svc2, goal=(2.0, 3.0, 0.0))
    env2["pose"] = (2.0, 2.8, math.pi / 2)
    gw2.state = "succeeded"
    svc2.tick()
    assert svc2.s.state == SUCCEEDED


def test_live_arrival_works_in_smooth_mode():
    svc, gw, pl, env, clock, _ = smooth()
    start(svc, goal=(2.0, 3.0, 0.0))
    gw.phase = "path"
    env["pose"] = (2.0, 2.5, 1.57)                               # 0.5 m away: not yet (0.45 - 0.10)
    svc.tick()
    assert svc.s.state == "RUNNING"
    env["pose"] = (2.0, 2.7, 1.57)
    svc.tick()
    assert svc.s.state == SUCCEEDED and gw.stops


def test_off_path_replans_from_the_polyline_not_the_leg_line():
    svc, gw, pl, env, clock, _ = smooth()
    start(svc, goal=(2.0, 3.0, 0.0))
    gw.phase = "path"
    env["pose"] = (1.0, 0.3, 0.0)                                # 0.3 m off the first segment: fine
    svc.tick()
    assert len(pl.calls) == 1
    env["pose"] = (1.0, 0.5, 0.0)                                # 0.5 m off: replan; the new polyline is submitted the same way
    svc.tick()
    assert len(pl.calls) == 2 and gw.routes[-1].continuous and svc.s.replans == 1


def test_blocked_replan_submits_a_new_continuous_route():
    svc, gw, pl, env, clock, _ = smooth()
    start(svc, goal=(2.0, 3.0, 0.0))
    gw.phase = "path"
    env["pose"] = (1.0, 0.0, 0.0)
    pl.mid = [(1.0, 1.0)]
    blocked(svc, gw, clock)
    assert svc.s.replans == 1 and gw.routes[-1].continuous and gw.routes[-1].waypoints[0] == (1.0, 1.0)


def test_long_or_many_point_polyline_is_chunked_and_continued():
    svc, gw, pl, env, clock, _ = smooth(chunk_max_m=3.0)
    pl.mid = []
    start(svc, goal=(8.0, 0.0, 0.0))
    assert svc.s.chunked and math.isclose(gw.routes[0].waypoints[-1][0], 3.0)
    finish_leg(svc, gw, env, to=(3.0, 0.0))
    assert len(gw.routes) == 2 and math.isclose(gw.routes[1].waypoints[-1][0], 6.0)
    svc3, gw3, pl3, env3, c3, _ = smooth(route_max_points=2)
    pl3.mid = [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)]
    start(svc3, goal=(4.0, 0.0, 0.0))
    assert len(gw3.routes[0].waypoints) == 2 and svc3.s.chunked
