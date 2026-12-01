"""Early replan on a local-avoidance 'boxed' report (GoalConfig.avoid_replan_s): steering cannot clear it, replan while still walking."""
from humanoid_arc_bme.navmap.service import GoalConfig

from tests.navmap.test_goal_service import make, start


def boxed(gw, state="boxed", cell=(1.5, 0.0)):
    base = gw.status
    gw.status = lambda: {**base(), "avoid": {"state": state, "bias": 0.4, "run": 0.7, "boxed_s": 0.3, "cell": list(cell)}}


def smooth(**cfg):
    svc, gw, pl, env, clock, dyn = make(smooth_path=True, **cfg)
    pl.mid = [(2.0, 0.0), (2.0, 2.0)]
    return svc, gw, pl, env, clock, dyn


def test_default_is_off_and_boxed_report_does_nothing():
    assert GoalConfig().avoid_replan_s == 0.0
    svc, gw, pl, env, clock, _ = smooth()
    start(svc, goal=(2.0, 3.0, 0.0))
    gw.phase = "path"
    env["pose"] = (1.0, 0.0, 0.0)
    boxed(gw)
    for _ in range(6):
        clock.t += 0.5
        svc.tick()
    assert svc.s.replans == 0 and len(gw.routes) == 1


def test_boxed_for_half_a_second_while_walking_replans_early_and_paints_the_cell():
    svc, gw, pl, env, clock, dyn = smooth(avoid_replan_s=0.5)
    start(svc, goal=(2.0, 3.0, 0.0))
    gw.phase = "path"
    env["pose"] = (1.0, 0.0, 0.0)
    pl.mid = [(1.0, 1.0)]
    boxed(gw)
    svc.tick()
    clock.t += 0.3
    svc.tick()
    assert svc.s.replans == 0                                    # not yet 0.5 s
    clock.t += 0.3
    svc.tick()
    assert svc.s.replans == 1 and len(gw.routes) == 2 and gw.routes[-1].continuous
    assert any(e["kind"] == "avoid_early_replan" for e in svc.events)
    assert any(k[2] == "blocked" for k in svc.s.dynamic)         # the reported cell was added as a blocked cell
    assert gw.safety == "ok"                                      # no runner stop was needed (no 3 s wait)


def test_a_steering_state_or_a_clear_gap_resets_the_clock():
    svc, gw, pl, env, clock, _ = smooth(avoid_replan_s=0.5)
    start(svc, goal=(2.0, 3.0, 0.0))
    gw.phase = "path"
    env["pose"] = (1.0, 0.0, 0.0)
    base = gw.status
    state = {"s": "boxed"}
    gw.status = lambda: {**base(), "avoid": {"state": state["s"], "cell": [1.5, 0.0]}}
    for s in ("boxed", "steer", "boxed", "steer", "boxed", "partial"):
        state["s"] = s
        clock.t += 0.4
        svc.tick()
    assert svc.s.replans == 0


def test_a_runner_stop_is_not_double_handled():
    svc, gw, pl, env, clock, _ = smooth(avoid_replan_s=0.5)
    start(svc, goal=(2.0, 3.0, 0.0))
    gw.phase = "path"
    env["pose"] = (1.0, 0.0, 0.0)
    boxed(gw)
    gw.safety, gw.reasons = "stop", ["obstacle_stop"]              # the runner already stops: the normal blocked_s path decides
    for _ in range(4):
        clock.t += 0.4
        svc.tick()
    assert svc.s.replans == 0


# ---- a STAGE-level stop (obstacle stage cut the walk to zero; the runner's safety stays ok) is a blocked trigger too
def cut(gw, cut_s=1.2, reason="stopdist", cell=(1.5, 0.0)):
    base = gw.status
    gw.status = lambda: {**base(), "stage_cut": {"reason": reason, "cut_s": cut_s, "cell": None if cell is None else list(cell)}}


def test_stage_cut_does_nothing_when_off_by_default():
    svc, gw, pl, env, clock, _ = smooth()
    start(svc, goal=(2.0, 3.0, 0.0))
    gw.phase = "path"
    env["pose"] = (1.0, 0.0, 0.0)
    cut(gw, cut_s=30.0)
    for _ in range(6):
        clock.t += 0.5
        svc.tick()
    assert svc.s.replans == 0 and len(gw.routes) == 1


def test_stage_cut_for_avoid_replan_s_replans_and_paints_the_reported_cell():
    svc, gw, pl, env, clock, dyn = smooth(avoid_replan_s=1.0)
    start(svc, goal=(2.0, 3.0, 0.0))
    gw.phase = "path"
    env["pose"] = (1.0, 0.0, 0.0)
    pl.mid = [(1.0, 1.0)]
    cut(gw, cut_s=0.4)
    svc.tick()
    clock.t += 0.6
    cut(gw, cut_s=0.9)
    svc.tick()
    assert svc.s.replans == 0                                      # the executor says it has been cut only 0.9 s
    clock.t += 0.6
    cut(gw, cut_s=1.5)
    svc.tick()
    assert svc.s.replans == 1 and len(gw.routes) == 2 and gw.routes[-1].continuous
    assert any(e["kind"] == "stage_cut_early_replan" for e in svc.events)
    assert any(k[2] == "blocked" for k in svc.s.dynamic)
    assert gw.safety == "ok"


def test_stage_cut_that_ends_resets_the_clock_and_a_runner_stop_is_not_double_handled():
    svc, gw, pl, env, clock, _ = smooth(avoid_replan_s=1.0)
    start(svc, goal=(2.0, 3.0, 0.0))
    gw.phase = "path"
    env["pose"] = (1.0, 0.0, 0.0)
    base = gw.status
    n = {"i": 0}

    def flicker():
        n["i"] += 1
        return {**base(), "stage_cut": {"reason": "hold", "cut_s": 2.0, "cell": [1.5, 0.0]} if n["i"] % 2 else None}
    gw.status = flicker
    for _ in range(8):
        clock.t += 0.6
        svc.tick()
    assert svc.s.replans == 0
    cut(gw, cut_s=5.0)
    gw.safety, gw.reasons = "stop", ["obstacle_stop"]                # the runner stops: the normal blocked_s path decides
    for _ in range(3):
        clock.t += 0.4
        svc.tick()
    assert svc.s.replans == 0

