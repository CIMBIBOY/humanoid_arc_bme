"""Sim c2g f1/f2 (2026-11-28): the runner's clearance used to be 0.0 on a fail-closed tick (no depth, costmap unhealthy after a reset,
...), reported as if measured; the runtime stage's memory latched it and blocked forward motion with the stack 'ok' and no reason.
Now: a fail-closed tick gives None (no reading, still a stop) with a WHY in the status and a log event; a measured 0.0 stays 0.0."""
from __future__ import annotations

import math

from test_pipeline_down_guard import CFG_DOWN, DT, down_frame, tick

from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage
from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner, RunnerClearance


def _warm(r, n=5, t0=0.0):
    for i in range(n):
        tick(r, t0 + i * DT, down_frame(t0 + i * DT, seed=i))
    return t0 + (n - 1) * DT


def test_fail_closed_tick_gives_no_reading_with_a_reason():
    r = PipelineRunner(CFG_DOWN)
    assert r.clearance_ahead(0.0) is None and r.clearance_why(0.0) == "runner has not ticked"
    t = _warm(r)
    assert r.clearance_ahead(t) == math.inf and r.clearance_why(t) is None
    t += DT
    out = tick(r, t, None)                                                # depth missing: the runner stops ...
    assert out.command_out == (0.0, 0.0, 0.0) and "no_down_depth" in out.safety.reasons
    assert r.clearance_ahead(t) is None                                   # ... and the clearance says "no reading", not a stale value or 0.0
    assert r.clearance_why(t) == "fail-closed: no_down_depth"
    t += DT
    tick(r, t, down_frame(t))
    assert r.clearance_why(t) is None and r.clearance_ahead(t) is not None
    assert "stale" in r.clearance_why(t + 2.0)


def test_after_a_reset_the_unhealthy_costmap_is_not_a_zero_distance():
    r = PipelineRunner(CFG_DOWN)
    t = _warm(r)
    r.reset()
    seen = []
    for i in range(1, 6):
        tt = t + i * DT
        out = tick(r, tt, down_frame(tt, seed=i))
        seen.append((r.clearance_ahead(tt), r.clearance_why(tt), out.safety.reasons))
    assert all(d is None or d > 0.0 for d, _, _ in seen), seen              # never a fail-closed 0.0
    assert all((d is None) == bool(w) for d, w, _ in seen)
    assert all(d is None for d, _, rs in seen if any(x not in ("hold", "obstacle_stop") for x in rs))


def test_a_measured_obstacle_at_the_body_is_still_zero_and_stops():
    r = PipelineRunner(CFG_DOWN)
    t = 0.0
    for i in range(6):
        t = i * DT
        out = tick(r, t, down_frame(t, [__import__("_depth_render").Box(0.35, 0.6, -0.3, 0.3, 0.30)], seed=i))
    d = r.clearance_ahead(t)
    assert out.safety.reasons == ("obstacle_stop",) and r.clearance_why(t) is None
    assert d is not None and d < 0.45, d                                     # measured: a value (0.0 when inside the inflation), not None


class FakeRunner:
    def __init__(self):
        self.d, self.why = math.inf, None

    def clearance_ahead(self, now, max_age_s=0.5):
        return None if self.why else self.d

    def clearance_why(self, now, max_age_s=0.5):
        return self.why


def test_stage_memory_no_longer_latches_a_fail_closed_reading():
    t = [0.0]
    fr = FakeRunner()
    st = ObstacleStage(RunnerClearance(fr, clock=lambda: t[0]), clock=lambda: t[0])
    fr.why = "fail-closed: costmap_unhealthy"                           # the scenario reset: costmap not healthy yet
    for _ in range(5):
        r = st.apply((0.0, 0.0, 0.0))
        t[0] += 0.02
    assert r.reason == "no_reading" and r.warning == "fail-closed: costmap_unhealthy"   # status says WHY
    fr.why, fr.d = None, 2.0                                              # healthy, nothing near
    for _ in range(10):
        r = st.apply((0.3, 0.0, -0.1))
        t[0] += 0.02
    assert r.cmd == (0.3, 0.0, -0.1) and r.reason == "clear"              # walks: no 0.0 latched in the memory
    assert st._mem == {}


def test_old_behaviour_reproduced_a_zero_latch():
    """What the sim saw: a single 0.0 reading latched in the memory blocks walking although the reading is clear again."""
    t = [0.0]
    x = {"d": 0.0}
    st = ObstacleStage(lambda d: x["d"] if d > 0 else None, clock=lambda: t[0])
    st.apply((0.0, 0.0, 0.0))
    x["d"] = 2.0
    for _ in range(50):
        r = st.apply((0.3, 0.0, -0.1))
        t[0] += 0.02
    assert r.reason == "blocked" and r.distance == 0.0                    # the stage still latches a 0.0 SOURCE value by design
                                                                          # (a measured contact): the runner must not send fail-closed 0.0


def test_autonomy_loop_logs_the_clearance_state(tmp_path):
    from tests.onboard.test_autonomy import StubHub, StubStack, drive
    from tests.onboard.test_operator_runtime import arm, make, release_once, run

    from humanoid_arc_bme.onboard.runtime.autonomy import AutonomyLoop
    rt, clock, _ = make(tmp_path)
    stack = StubStack(base=(0.0, 0.0, 0.0))
    stack.runner = FakeRunner()
    logs = []
    orig = rt._safe_log
    rt._safe_log = lambda k, d=None: (logs.append((k, d)), orig(k, d))
    auto = AutonomyLoop(rt, stack, StubHub(), clock=clock)
    run(rt, clock, 1.2)
    assert arm(rt)[0]
    release_once(rt, clock)
    stack.runner.why = "fail-closed: depth_stale"
    drive(rt, clock, auto, 0.5)
    stack.runner.why = None
    drive(rt, clock, auto, 0.5)
    ev = [d for k, d in logs if k == "clearance_state"]
    assert ev == [{"state": "fail_closed", "why": "fail-closed: depth_stale"}, {"state": "ok", "why": None}]   # once per change
    rt.close()


def test_runtime_status_carries_the_source_detail(tmp_path):
    from tests.onboard.test_operator_runtime import make, run
    rt, clock, _ = make(tmp_path)
    r = PipelineRunner(CFG_DOWN)
    t = _warm(r)
    rt.obstacle = ObstacleStage(RunnerClearance(r, clock=lambda: t), clock=lambda: clock.t)
    run(rt, clock, 0.2)
    st = rt.status()["obstacle_source"]
    assert st["process"] == "runner" and st["parts"]["result"] == "inf" and "lidar" in st["parts"]
    rt.close()
