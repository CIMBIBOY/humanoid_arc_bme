from types import SimpleNamespace

from humanoid_arc_bme.onboard.nav.disturbance_guard import DisturbanceGuard
from humanoid_arc_bme.onboard.runtime.operator_runtime import OperatorRuntime


def stub(pose_fn):
    log, calls = [], {"inhibit": 0, "brake": 0}
    sup = SimpleNamespace(_inhibit=lambda now: calls.__setitem__("inhibit", calls["inhibit"] + 1))
    ctrl = SimpleNamespace(brake_now=lambda now: calls.__setitem__("brake", calls["brake"] + 1))
    rt = SimpleNamespace(push_guard=DisturbanceGuard(), push_pose=pose_fn, pushed=None, _push_blind_log=-1e9, sup=sup, controller=ctrl,
                         _safe_log=lambda k, v=None: log.append((k, v)))
    return rt, log, calls


def drive(rt, seconds, v, t0=0.0, x0=0.0, cmd=(0.35, 0, 0), permit=None, dt=0.05):
    out, x = None, x0
    for i in range(int(seconds / dt)):
        t = t0 + (i + 1) * dt
        x += v * dt
        rt.cur = (x, 0.0, 0.0)
        out = OperatorRuntime._push_stop(rt, t, cmd, permit)
        if out == (0.0, 0.0, 0.0) and cmd != (0.0, 0.0, 0.0):
            return out, t
    return out, t


def test_held_robot_is_stopped_inhibited_and_braked():
    rt, log, calls = stub(None)
    rt.push_pose = lambda: rt.cur
    rt.cur = (0.0, 0.0, 0.0)
    out, _ = drive(rt, 6.0, 0.0)
    assert out == (0.0, 0.0, 0.0)
    assert rt.pushed and rt.pushed["why"].startswith("held_back")
    assert calls == {"inhibit": 1, "brake": 1} and any(k == "pushed_stop" for k, _ in log)


def test_normal_walk_passes_the_command_through():
    rt, log, calls = stub(None)
    rt.push_pose = lambda: rt.cur
    out, _ = drive(rt, 6.0, 0.25)
    assert out == (0.35, 0, 0) and rt.pushed is None and calls == {"inhibit": 0, "brake": 0}




def test_nav_permit_is_judged_a_door_permit_is_not():
    rt, log, calls = stub(None)
    rt.push_pose = lambda: rt.cur
    out, _ = drive(rt, 8.0, 0.0, permit=SimpleNamespace(skill="door"))
    assert out == (0.35, 0, 0) and calls["inhibit"] == 0
    rt2, log2, calls2 = stub(None)
    rt2.push_pose = lambda: rt2.cur
    out, _ = drive(rt2, 8.0, 0.0, permit=SimpleNamespace(skill="nav"))
    assert out == (0.0, 0.0, 0.0) and calls2["inhibit"] == 1


def test_no_pose_while_walking_is_logged_not_stopped():
    rt, log, calls = stub(lambda: None)
    out, _ = drive(rt, 3.0, 0.25)
    assert out == (0.35, 0, 0) and any(k == "push_guard_blind" for k, _ in log) and calls["inhibit"] == 0


def test_broken_check_stops_only_while_moving():
    def boom():
        raise RuntimeError("x")
    rt, log, calls = stub(boom)
    assert OperatorRuntime._push_stop(rt, 1.0, (0.0, 0.0, 0.0)) == (0.0, 0.0, 0.0) and calls["inhibit"] == 0
    assert OperatorRuntime._push_stop(rt, 1.05, (0.35, 0.0, 0.0)) == (0.0, 0.0, 0.0) and calls["inhibit"] == 1
    assert rt.pushed["why"].startswith("push_check_error")
