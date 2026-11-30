"""'open the door' through the command grammar, the TaskExecutor and the DoorRunner (dry run, STOP, HOLD pause, refusals), against the
kinematic stand-in. numpy only; the gateway test needs fastapi and is skipped without it."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.command import LocalGrammarParser, OpenDoor, Reject, Stop, intent_of
from humanoid_arc_bme.onboard.manipulation import grasp_search as GS
from humanoid_arc_bme.onboard.manipulation.dex3 import Dex3Hand
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
from humanoid_arc_bme.onboard.skills.door import DoorSkillConfig
from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner
from humanoid_arc_bme.onboard.skills.door_sim import KinematicDoorWorld
from humanoid_arc_bme.onboard.skills.door_task import DoorGeometry, DoorTask
from humanoid_arc_bme.onboard.task.executor import FAILED, RUNNING, SUCCEEDED, TaskExecutor, TaskObservation

LIM = dataclasses.replace(load_limits(DEFAULT_LIMITS), base_vel_max=(0.5, 0.5, 0.5))
TASK = DoorTask(mode="pull", hinge_side="right", door_width_m=0.906, handle_backset_m=0.06, handle_height_m=1.0)
BAR, NORMAL, POSE = (0.952, 2.39, 1.0), (0.0, -1.0, 0.0), (0.95, 1.55, math.pi / 2)
HAND = Dex3Hand("right")
_REAL = GS.iter_candidates
_CACHE: dict = {}


@pytest.fixture(autouse=True)
def cached_search(monkeypatch):
    def cached(bar, axis, normal, **kw):
        key = (tuple(np.round(bar, 4)), tuple(np.round(normal, 4)))
        if key not in _CACHE:
            _CACHE[key] = list(_REAL(bar, axis, normal, **kw))
        return iter(_CACHE[key])
    monkeypatch.setattr(GS, "iter_candidates", cached)


def setup(dry_run=False, tmp_path=None, cfg=None):
    geo = DoorGeometry.from_handle(TASK, BAR, (0, 0, 1), NORMAL, 0.04)
    world = KinematicDoorWorld(geo, POSE)
    runner = DoorRunner(None, LIM, cfg=cfg or DoorSkillConfig(allow_reverse=True, plan_candidates_per_tick=200, plan_in_thread=False, plan_budget_s=10.0), dry_run=dry_run,
                        log_path=None if tmp_path is None else tmp_path / "door.jsonl")
    runner.task_override = TASK
    runner.handle = lambda *a, **k: world.handle_estimate()               # perception is tested in test_handle_detect.py
    ex = TaskExecutor(None, door=runner)
    return world, runner, ex


def obs_of(world, safe=True, held=True):
    return TaskObservation(world.t, tuple(world.pose), (), dict(world.joints), 0.0, False, safe, (), None, 0.0, 0.0, held)


def drive(world, ex, t_max=200.0, hook=None):
    outs = []
    while world.t < t_max:
        if hook:
            hook(world, ex)
        out = ex.tick(obs_of(world, held=getattr(world, "held", True)), 0.05)
        outs.append(out)
        if out.status.state != RUNNING:
            break
        world.step(0.05, out.base, out.arm)
    return outs


def test_grammar_door_sentences():
    g = LocalGrammarParser()
    assert g.parse("open the door") == OpenDoor(None)
    assert g.parse("please pull the door open") == OpenDoor("pull")
    assert g.parse("push the door") == OpenDoor("push")
    assert intent_of(OpenDoor()) == "door"
    assert isinstance(g.parse("open the door now stop"), Stop)               # STOP still wins
    for bad in ("open", "open the window", "push and pull the door", "do not open the door", "open the door 2 meters"):
        assert isinstance(g.parse(bad), Reject), bad
    with pytest.raises(ValueError):
        OpenDoor("kick")


def test_executor_opens_the_door_through_the_runtime_path():
    world, runner, ex = setup()
    st = ex.submit(OpenDoor(None), obs_of(world))
    assert st.state == RUNNING, st
    outs = drive(world, ex)
    assert outs[-1].status.state == SUCCEEDED, outs[-1].status
    assert math.degrees(world.door) >= TASK.open_target_deg - 1
    assert outs[-1].arm is None                                     # upper body handed back to SONIC
    for o in outs:                                                  # the executor's slew ramps the base; S1 caps still hold
        assert all(abs(v) <= m + 1e-9 for v, m in zip(o.base, LIM.base_vel_max))


def test_mode_mismatch_and_missing_runner_refused():
    world, runner, ex = setup()
    st = ex.submit(OpenDoor("push"), obs_of(world))
    assert st.state == FAILED and "says pull" in st.message
    st = TaskExecutor(None).submit(OpenDoor(), obs_of(world))
    assert st.state == FAILED and "no door task" in st.message


def test_stop_opens_the_hand_and_holds_the_arm():
    world, runner, ex = setup()
    ex.submit(OpenDoor(), obs_of(world))
    seen = {"t": None}

    def hook(w, e):
        if e.status.phase == "door:open":
            seen["t"] = seen["t"] or w.t
            if w.t - seen["t"] > 1.0:
                e.stop("operator stop")
    outs = drive(world, ex, hook=hook)
    assert outs[-1].status.state == FAILED and outs[-1].base == (0.0, 0.0, 0.0)
    after = ex.tick(obs_of(world), 0.05)                            # idle ticks keep streaming the held arm with the hand open
    assert after.arm is not None and HAND.joints_to_closure(after.arm.right) < 0.01
    assert after.base == (0.0, 0.0, 0.0)


def test_unsafe_frame_is_a_stop_for_the_skill():
    world, runner, ex = setup()
    ex.submit(OpenDoor(), obs_of(world))
    for _ in range(40):
        out = ex.tick(obs_of(world), 0.05)
        world.step(0.05, out.base, out.arm)
    out = ex.tick(obs_of(world, safe=False), 0.05)
    assert out.status.state == FAILED and "STOP" in out.status.message


def test_hold_released_pauses_the_door():
    world, runner, ex = setup()
    ex.submit(OpenDoor(), obs_of(world))
    for _ in range(30):
        out = ex.tick(obs_of(world), 0.05)
        world.step(0.05, out.base, out.arm)
    phase = runner_phase = ex._door_skill.phase
    frozen = ex._arm_targets
    mags = []
    for _ in range(15):
        out = ex.tick(obs_of(world, held=False), 0.05)
        assert out.arm == frozen and out.status.phase.endswith(":paused")
        mags.append(max(abs(v) for v in out.base))
        world.step(0.05, out.base, out.arm)
    # the executor's existing slew ramps the base to zero (the runtime itself already sends zero while HOLD is released)
    assert all(b <= a + 1e-12 for a, b in zip(mags, mags[1:])) and mags[-1] == 0.0
    assert ex._door_skill.phase == runner_phase == phase


def test_dry_run_logs_every_command_and_sends_none(tmp_path):
    world, runner, ex = setup(dry_run=True, tmp_path=tmp_path)
    ex.submit(OpenDoor(), obs_of(world))
    for _ in range(60):
        out = ex.tick(obs_of(world), 0.05)
        assert out.base == (0.0, 0.0, 0.0) and out.arm is None
        world.step(0.05, out.base, out.arm)
    lines = [json.loads(x) for x in (tmp_path / "door.jsonl").read_text().splitlines()]
    assert lines[0]["kind"] == "start" and lines[0]["dry_run"] is True and lines[0]["hinge"] is not None
    steps = [x for x in lines if x["kind"] == "step"]
    assert len(steps) == 60
    assert any(any(abs(v) > 0 for v in s["base"]) for s in steps)   # the would-be walk commands are in the log


def test_shipped_autonomy_config_builds_a_dry_run_door_runner():
    from humanoid_arc_bme.onboard.runtime.autonomy_main import build_door, load_config

    r = build_door(load_config(CONFIG_DIR / "autonomy.yaml"))
    assert r is not None and r.dry_run is True
    assert r.task().mode in ("pull", "push")
    assert r.cfg().allow_reverse is False


def test_gateway_requires_confirm_for_open_the_door():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from humanoid_arc_bme.onboard.runtime.command_gateway import create_app

    class Svc:
        def __init__(self):
            self.parser, self.submitted, self.stops = LocalGrammarParser(), [], []

        def parse(self, text):
            return self.parser.parse(text)

        def submit(self, cmd):
            from humanoid_arc_bme.onboard.task.executor import TaskStatus
            self.submitted.append(cmd)
            return TaskStatus(RUNNING, "door:plan", "", "OpenDoor")

        def stop(self, why):
            self.stops.append(why)

        def status(self):
            return {}

        def scene(self):
            return []

        def ready(self):
            return True, ""

    svc = Svc()
    c = TestClient(create_app(svc, "tok"))
    h = {"Authorization": "Bearer tok"}
    r = c.post("/api/command", json={"text": "open the door"}, headers=h).json()
    assert r["needs_confirm"] and r["command"]["intent"] == "door" and not svc.submitted
    r2 = c.post("/api/confirm", json={"id": r["id"]}, headers=h).json()
    assert r2["executed"] and svc.submitted == [OpenDoor(None)]
    assert c.post("/api/stop").json() == {"ok": True} and svc.stops


def test_review_fixes_pause_checks_no_slew_and_exception_holds_the_arm():
    """Review findings: (a) while HOLD is released the skill's checks still run (a tilt ends it at once, hand open, arm held);
    (b) the executor passes the door skill's base command unslewed (0 or >= min walk); (c) an internal error keeps the arm held."""
    world, runner, ex = setup()
    ex.submit(OpenDoor(), obs_of(world))
    walked = []
    for _ in range(200):
        out = ex.tick(obs_of(world), 0.05)
        sp = math.hypot(out.base[0], out.base[1])
        walked.append(sp)
        sub = [v for v in walked[-16:] if 0.0 < v < 0.3 - 1e-9]
        assert len(sub) <= 13                                             # below the floor only during a ramp from rest (0.6 s)
        world.step(0.05, out.base, out.arm)
        if ex._door_skill is not None and ex._door_skill.phase == "approach":
            break
    assert max(walked) >= 0.3
    obs = obs_of(world, held=False)
    obs = dataclasses.replace(obs, roll=math.radians(21.0))              # above the hard tilt limit
    out = ex.tick(obs, 0.05)
    assert out.status.state == FAILED and "HOLD was released" in out.status.message
    assert out.arm is not None and HAND.joints_to_closure(out.arm.right) < 0.01 and out.base == (0.0, 0.0, 0.0)
    assert ex._door_residue                                              # walking is refused until disarm
    from humanoid_arc_bme.onboard.command import Move
    assert "disarm first" in ex.submit(Move(1.0, 0.0), obs_of(world)).message
    ex.clear_door_arm()
    assert ex._arm_targets is None

    world, runner, ex = setup()
    ex.submit(OpenDoor(), obs_of(world))
    for _ in range(400):
        out = ex.tick(obs_of(world), 0.05)
        world.step(0.05, out.base, out.arm)
        if ex._door_skill is not None and ex._door_skill.phase == "open":
            break
    sk = ex._door_skill
    sk._p_open = lambda now, o: (_ for _ in ()).throw(FloatingPointError("boom"))
    out = ex.tick(obs_of(world), 0.05)
    # not released to SONIC: the arm is held and, by design, the grip is kept on the error tick (the release opens it once the base is still)
    assert out.arm is not None and HAND.joints_to_closure(out.arm.right) > 0.9
    world.step(0.05, out.base, out.arm)
    out = ex.tick(obs_of(world), 0.05)                                   # base speed 0 in obs_of: the hand opens
    assert out.arm is not None and HAND.joints_to_closure(out.arm.right) < 0.01
