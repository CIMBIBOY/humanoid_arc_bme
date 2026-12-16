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
        assert rt.follow_mode == "off" and sent == [] and not rt.controller.follow_arms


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
