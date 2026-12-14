"""G1_FETCH: the guard process passes camera pictures on, the hands are pretended, and the task system builds from the new config."""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.runtime.autonomy_main import build_autonomy, load_config
from humanoid_arc_bme.onboard.runtime.cli import refuse_sim_only
from humanoid_arc_bme.onboard.runtime.fetch_support import GuardCamera, StandInHands
from test_autonomy_main import Cam, Loc, NullSemantics, make
from test_footprint_process import cfg as fp_cfg
from test_footprint_process import rt_with_state, wait
from humanoid_arc_bme.onboard.runtime.footprint_wiring import build_footprint_worker

ROOT = Path(__file__).resolve().parents[2]


class PictureCamera:
    def __init__(self):
        self.n = 0

    def latest(self):
        self.n += 1
        return np.zeros((4, 4, 3), np.uint8), None

    def close(self):
        pass


def pictures(_cfg):
    return PictureCamera()


def test_the_guard_process_hands_its_pictures_over_only_when_asked():
    src = SimpleNamespace(hub=SimpleNamespace(lidar=SimpleNamespace(latest=lambda: None), localizer=None))
    worker, closers = build_footprint_worker(rt_with_state(), src, fp_cfg(require_depth=True), separate_process=True, camera_factory=pictures)
    try:
        camera = GuardCamera(SimpleNamespace(obstacle=SimpleNamespace(distance=worker)))
        assert wait(lambda: camera.latest()[0] is not None or None)
        assert camera.latest()[0].shape == (4, 4, 3)
    finally:
        for c in closers:
            c()


def test_hands_follow_the_command_and_stall():
    h = StandInHands(load_limits(ROOT / "config" / "g1_limits.yaml"))
    assert h.latest() == ((0.0,) * 7, (0.0,) * 7)
    h.command(None, [10.0] * 7)
    left, right = h.latest()
    assert left == (0.0,) * 7 and max(map(abs, right)) < 2.0


def test_the_fetch_config_builds_the_task_system(tmp_path):
    rt, _clock, _fake = make(tmp_path)
    c = load_config(ROOT / "config" / "autonomy_fetch.yaml")
    refuse_sim_only(c, "autonomy_fetch.yaml")
    assert c["detector"]["enabled"] is True
    loop = build_autonomy(rt, c, camera=Cam(), lidar=SimpleNamespace(latest=lambda: None), localizer=Loc(),
                          hands=StandInHands(load_limits(ROOT / "config" / "g1_limits.yaml")), semantics=NullSemantics(), arm=SimpleNamespace())
    assert hasattr(loop.hub.hands, "command")
    rt.autonomy = loop
    assert rt.say({"text": "bring me the cup"})["reason"] == "ARM first"
    assert rt.say({})["state"] == "idle"


def test_what_do_you_see_answers_with_the_objects(tmp_path):
    rt, _clock, _fake = make(tmp_path)
    c = load_config(ROOT / "config" / "autonomy_fetch.yaml")
    loop = build_autonomy(rt, c, camera=Cam(), lidar=SimpleNamespace(latest=lambda: None), localizer=Loc(),
                          hands=StandInHands(load_limits(ROOT / "config" / "g1_limits.yaml")), semantics=NullSemantics(), arm=SimpleNamespace())
    rt.tick()
    loop.clock = _clock
    rt.autonomy = loop
    out = rt.say({"text": "what do you see"})
    assert out["ok"] and out["message"] == "I see nothing I know (cup, bottle, bowl)", out


def test_pick_up_the_cup_starts_the_tested_from_above_pick(tmp_path):
    from humanoid_arc_bme.onboard.perception.scene import SceneObject

    rt, clock, _fake = make(tmp_path)
    c = load_config(ROOT / "config" / "autonomy_fetch.yaml")
    loop = build_autonomy(rt, c, camera=Cam(), lidar=SimpleNamespace(latest=lambda: None), localizer=Loc(),
                          hands=StandInHands(load_limits(ROOT / "config" / "g1_limits.yaml")), semantics=NullSemantics(), arm=SimpleNamespace(holding=False))
    ex = loop.stack.executor
    assert ex.cfg.pick_skill == "pick_object" and ex.cfg.pick_grasp_style == "top"
    rt.tick()
    loop.clock = clock
    cup = SceneObject("cup", "black", 0.9, (0.6, 0.2, 0.92), 500, None, 0.63)

    def see(f):
        loop.stack._scene, loop.stack._scene_t = (cup,), f.stamp

    loop.stack._perceive = see
    rt.autonomy = loop
    type(rt.sup).armed, was = property(lambda self: True), type(rt.sup).armed
    try:
        asked = rt.say({"text": "pick up the cup"})
        assert not asked["ok"] and "0.30 m/s" in asked["confirm"], asked
        out = rt.say({"text": "pick up the cup", "accept": True})
        assert out["ok"] and out["state"] == "running", out
    finally:
        type(rt.sup).armed = was


def test_a_long_pause_does_not_leave_the_task_loop_stopped(tmp_path):
    rt, clock, _fake = make(tmp_path)
    loop = build_autonomy(rt, load_config(ROOT / "config" / "autonomy_fetch.yaml"), camera=Cam(), lidar=SimpleNamespace(latest=lambda: None),
                          localizer=Loc(), hands=StandInHands(load_limits(ROOT / "config" / "g1_limits.yaml")), semantics=NullSemantics(), arm=SimpleNamespace())
    runner = loop.stack.runner
    runner._stamp_fault = True
    loop._unlatch_stamp(10.0)
    assert not runner._stamp_fault


def test_grabbing_turns_the_guard_off_only_for_the_grab_and_not_for_ever(tmp_path):
    rt, clock, _fake = make(tmp_path)
    loop = build_autonomy(rt, load_config(ROOT / "config" / "autonomy_fetch.yaml"), camera=Cam(), lidar=SimpleNamespace(latest=lambda: None),
                          localizer=Loc(), hands=StandInHands(load_limits(ROOT / "config" / "g1_limits.yaml")), semantics=NullSemantics(), arm=SimpleNamespace())
    ex = loop.stack.executor
    assert not ex.grabbing()
    ex.status = SimpleNamespace(state="running")
    for name, phase, want in (("Pick", "approach", True), ("Fetch", "grasp_obj", True), ("Fetch", "search", False), ("Fetch", "return", False), ("Move", "go", False)):
        ex._cmd_text, ex._phase = name, phase
        assert ex.grabbing() is want, (name, phase)
    rt.set_grabbing(True)
    assert rt.clock() <= rt._grab_until <= rt.clock() + 0.3
    rt.set_grabbing(False)
    assert rt._grab_until < 0
