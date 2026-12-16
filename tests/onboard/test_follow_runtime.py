"""Follow hand wiring: the hand's wish moves the target only where that mode allows it."""
from types import SimpleNamespace

from humanoid_arc_bme.onboard.runtime.operator_runtime import OperatorRuntime


def fake(mode, held=False, armed=True, keys=False, tab="teleop"):
    sent = []
    sup = SimpleNamespace(armed=armed, inhibited=False, _need_neutral=False, ramp=SimpleNamespace(reset=lambda: None),
                          heartbeat_age=lambda now: 0.05, motion_authorised=lambda now: held, set_target=lambda t, s: sent.append(t))
    rt = SimpleNamespace(follow_mode=mode, sup=sup, mode=tab, controller=SimpleNamespace(follow_arms=True, steady_upper_body=True),
                         state=None, follow=SimpleNamespace(update=lambda *a: (0.3, 0.0), info={}, reset=lambda: None, trip=None, ref=[0.0] * 17, arm="left"),
                         lim=SimpleNamespace(deadman_timeout_s=0.3), _follow_keys=keys, _follow_moving=False, _follow_log=0.0,
                         _follow_steady=False, _safe_log=lambda *a: None)
    rt._follow_off = lambda why: OperatorRuntime._follow_off(rt, why)
    rt.clock = lambda: 1.0
    rt._release_arms = lambda: OperatorRuntime._release_arms(rt)
    rt._lower_arm = lambda now: OperatorRuntime._lower_arm(rt, now)
    rt._guide_side = lambda: OperatorRuntime._guide_side(rt)
    OperatorRuntime._follow_tick(rt, 1.0)
    return rt, sent


def test_only_the_allowed_modes_move():
    assert fake("measure", held=True)[1] == [(0.0, 0.0, 0.0)]
    assert fake("hold")[1] == [(0.0, 0.0, 0.0)] and fake("hold", held=True)[1] == [(0.3, 0.0, 0.0)]
    assert fake("free")[1] == [(0.3, 0.0, 0.0)]
    assert fake("free", keys=True)[1] == []              # drive keys win


def test_disarm_or_another_tab_switches_it_off():
    for kw in ({"armed": False}, {"tab": "waypoints"}):
        rt, sent = fake("free", **kw)
        assert rt.follow_mode == "off" and sent == []
        # disarmed: released at once; still armed: the arms are held while they go down slowly
        assert rt.controller.follow_arms == (kw.get("armed", True))


def test_the_push_guard_switch_off_passes_the_command_through():
    calls = []
    g = SimpleNamespace(reset=lambda: calls.append("reset"), update=lambda *a: calls.append("update") or "held", cfg=None)
    rt = SimpleNamespace(push_guard=g, push_on=False)
    assert OperatorRuntime._push_stop(rt, 1.0, (0.3, 0.0, 0.0)) == (0.3, 0.0, 0.0) and calls == ["reset"]


def test_the_side_box_follows_the_switch_and_goes_off_with_follow():
    guard = SimpleNamespace(guide_side=0)
    rt = SimpleNamespace(follow_mode="free", follow_box=True, follow=SimpleNamespace(arm="right"), obstacle=SimpleNamespace(distance=guard))
    OperatorRuntime._guide_side(rt)
    assert guard.guide_side == -1
    rt.follow_mode = "off"
    OperatorRuntime._guide_side(rt)
    assert guard.guide_side == 0


def test_the_person_is_read_from_the_guards_lidar():
    import numpy as np

    from humanoid_arc_bme.onboard.g1_layout import WAIST_JOINTS
    from humanoid_arc_bme.onboard.nav.person_track import PersonTrack

    pts = np.tile([0.5, 0.6, 1.2], (20, 1))
    guard = SimpleNamespace(lidar=SimpleNamespace(latest=lambda: SimpleNamespace(stamp=1.0, points=pts)), cfg=SimpleNamespace(pelvis_height_m=0.78))
    rt = SimpleNamespace(obstacle=SimpleNamespace(distance=guard), person=PersonTrack(), follow=SimpleNamespace(arm="left"),
                         state=SimpleNamespace(joint_names=WAIST_JOINTS, joint_pos=(0.0, 0.0, 0.0), imu=SimpleNamespace(quat=(1.0, 0.0, 0.0, 0.0))))
    assert OperatorRuntime._find_person(rt, 1.1) == [0.5, 0.6]
    assert OperatorRuntime._find_person(rt, 9.0) is None          # an old scan


def test_switching_off_lets_the_arm_down_slowly_then_releases():
    from humanoid_arc_bme.onboard.nav.hand_follow import HANG

    goal = [0.0, 0.0, 0.0, *HANG["left"], *HANG["right"]]
    up = list(goal)
    up[3] -= 0.4
    ctl = SimpleNamespace(follow_arms=True, follow_ref=up, steady_upper_body=True)
    rt = SimpleNamespace(controller=ctl, sup=SimpleNamespace(armed=True), _follow_lower=(up, 0.0), _follow_steady=False)
    rt._release_arms = lambda: OperatorRuntime._release_arms(rt)
    OperatorRuntime._lower_arm(rt, 0.1)
    assert ctl.follow_arms and abs(ctl.follow_ref[3] - (up[3] + 0.02)) < 1e-9          # 0.2 rad/s
    for i in range(2, 40):
        OperatorRuntime._lower_arm(rt, 0.1 * i)
    assert not ctl.follow_arms and ctl.follow_ref is None and ctl.steady_upper_body is False
