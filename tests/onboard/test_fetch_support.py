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
    assert ex.cfg.pick_skill == "pick_object" and ex.cfg.pick_grasp_style == "top" and ex.cfg.pick_arm_error_m == 0.15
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
    assert rt.clock() <= rt._grab_until <= rt.clock() + 2.0
    rt.set_grabbing(False)
    assert rt._grab_until < 0


def test_a_blocked_arm_is_no_longer_pushed():
    from humanoid_arc_bme.onboard.g1_layout import UPPER_BODY_JOINTS
    from humanoid_arc_bme.onboard.runtime.groot_controller import STEADY_BODY, GrootPlannerController

    c = GrootPlannerController.__new__(GrootPlannerController)
    c._blocked_s, c._yield, c._steady = 0.0, None, list(STEADY_BODY)
    c.follow_arms = False                                        # built without __init__: the Follow-hand switch is off
    held = [v + (0.8 if i == 16 else 0.0) for i, v in enumerate(STEADY_BODY)]          # right wrist held 0.8 rad off
    state = SimpleNamespace(joint_names=UPPER_BODY_JOINTS, joint_pos=held)
    assert not any(c._arms_blocked(list(STEADY_BODY), state, 0.1) for _ in range(29))  # under 3 s: still steady
    assert c._arms_blocked(list(STEADY_BODY), state, 0.2) and c._steady == held        # then: hold where it is
    state.joint_pos = list(STEADY_BODY)
    assert c._arms_blocked(c._steady, state, 0.1) and c._steady == held                # stays yielded


def test_arm_motion_skips_detection_and_guard_work(tmp_path):
    rt, clock, _fake = make(tmp_path)
    loop = build_autonomy(rt, load_config(ROOT / "config" / "autonomy_fetch.yaml"), camera=Cam(), lidar=SimpleNamespace(latest=lambda: None),
                          localizer=Loc(), hands=StandInHands(load_limits(ROOT / "config" / "g1_limits.yaml")), semantics=NullSemantics(), arm=SimpleNamespace())
    stack = loop.stack
    stack._perceive = stack.runner.tick = lambda *a: (_ for _ in ()).throw(AssertionError("not during arm motion"))
    stack.executor._phase = "grasp_obj"
    stack.executor.busy = lambda: True
    stack.executor.tick = lambda obs, dt: SimpleNamespace(arm=None, status=SimpleNamespace(state="running"), info="")
    stack._obs = lambda f: None
    out = stack.step(SimpleNamespace(stamp=1.0), 0.1)
    assert out.safety == "ok" and out.base == (0.0, 0.0, 0.0)


def test_the_table_is_found_in_the_depth_picture():
    from humanoid_arc_bme.onboard.perception import table as T

    xs, ys = np.meshgrid(np.linspace(0.30, 0.80, 40), np.linspace(-0.4, 0.3, 40))
    top = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.76)], 1)
    original, T.depth_to_points = T.depth_to_points, lambda *a, **k: top
    try:
        height, edge = T.find_table(object(), 0.5, -0.2, 0.9)
        assert abs(height - 0.76) < 0.01 and abs(edge - 0.31) < 0.03, (height, edge)
        assert T.find_table(object(), 0.5, -0.2, 0.5) is None
    finally:
        T.depth_to_points = original


def test_the_executor_hands_the_table_to_the_arm_for_a_real_object_spec(tmp_path):
    from humanoid_arc_bme.onboard.task.executor import grasp_spec

    rt, clock, _fake = make(tmp_path)
    loop = build_autonomy(rt, load_config(ROOT / "config" / "autonomy_fetch.yaml"), camera=Cam(), lidar=SimpleNamespace(latest=lambda: None),
                          localizer=Loc(), hands=StandInHands(load_limits(ROOT / "config" / "g1_limits.yaml")), semantics=NullSemantics(), arm=SimpleNamespace())
    ex = loop.stack.executor
    obs = SimpleNamespace(pose=(1.0, 2.0, 0.0), depth=None)
    height, edge = ex._table_under(obs, grasp_spec("bottle", (1.42, 1.82, 0.91)))
    assert abs(height - 0.81) < 0.01 and edge is None                      # nothing seen: the bottle's underside
    assert grasp_spec("cup", (1.42, 1.82, 0.85)) is not None and ex._table_under(obs, grasp_spec("cup", (1.42, 1.82, 0.85)))[0] < 0.85


def test_the_grab_step_runs_from_the_executor(tmp_path):
    """The line that builds the arm skill (table, tolerances) runs here: a crash in it once reached the robot (2026-12-15)."""
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS

    rt, clock, _fake = make(tmp_path)
    loop = build_autonomy(rt, load_config(ROOT / "config" / "autonomy_fetch.yaml"), camera=Cam(), lidar=SimpleNamespace(latest=lambda: None),
                          localizer=Loc(), hands=StandInHands(load_limits(ROOT / "config" / "g1_limits.yaml")), semantics=NullSemantics(), arm=SimpleNamespace(holding=False))
    ex = loop.stack.executor
    ex._target, ex._cmd_text, ex._phase = ("bottle", "green", (0.42, -0.18, 0.91)), "Pick", "grasp_obj"
    ex.status = SimpleNamespace(state="running")
    q = {n: 0.0 for n in UPPER_BODY_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS}
    for i in range(3):
        obs = SimpleNamespace(stamp=1.0 + 0.1 * i, pose=(0.0, 0.0, 0.0), joints=q, roll=0.0, pitch=0.0, safe=True, base_speed=0.0, held=True, depth=None)
        ex._p_grasp_obj(obs, 0.1)
    assert ex._obj_skill is not None and ex._obj_skill.cfg.table_z_m is not None and ex._obj_skill.status == "running"


def test_a_disarm_leaves_the_arms_where_they_are_until_arms_down():
    import threading

    from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController

    limits = load_limits(ROOT / "config" / "g1_limits.yaml")
    sent = []
    c = GrootPlannerController(SimpleNamespace(send=sent.append), enabled=True, limits=limits, threaded=False, stand_on_disarm="burst")
    c._synced = True
    arm = {"body": [0.1] * 17}
    c._ub = c._ub_goal = arm
    c._message_builder = None
    import humanoid_arc_bme.onboard.runtime.groot_controller as G
    built = []
    real, G.build_planner_message = G.build_planner_message, lambda *a, **k: built.append(k) or b"m"
    try:
        c.on_disarm(1.0, "state_stale")
        c.release_upper_body()                                   # the task loop letting go must not drop them
        c.pump(100.0)                                            # far past the burst: still sending
        assert c._ub == arm and "upper_body_position" in built[-1]
        c.lower_arms()
        c.pump(200.0)
        assert c._ub is None and built[-1] == {}
    finally:
        G.build_planner_message = real


def test_an_arm_a_task_left_out_stops_pushing_when_blocked():
    from humanoid_arc_bme.onboard.g1_layout import UPPER_BODY_JOINTS
    from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController

    c = GrootPlannerController(SimpleNamespace(send=lambda m: None), enabled=True, limits=load_limits(ROOT / "config" / "g1_limits.yaml"),
                               threaded=False)
    c._ub, c._hold_arms = {"body": [0.0] * 17}, True
    held = [0.0] * 16 + [0.8]                                              # the right wrist resting on a table
    state = SimpleNamespace(joint_names=UPPER_BODY_JOINTS, joint_pos=held)
    for i in range(25):
        c._yield_arms(state, 0.1 * i)
    assert c._ub["body"][16] == 0.0                                        # under 3 s
    for i in range(25, 40):
        c._yield_arms(state, 0.1 * i)
    assert c._ub["body"][16] == 0.8                                        # then it rests where it is
