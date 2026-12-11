import math

from humanoid_arc_bme.onboard.nav.disturbance_guard import DisturbanceConfig, DisturbanceGuard


def run(g, seconds, cmd, v=(0.0, 0.0, 0.0), start=(0.0, 0.0, 0.0), t0=0.0, dt=0.05, sway=0.0):
    """Robot moves at body-frame velocity v (+ a sway of side speed `sway` at 2 Hz); returns (first reason, final pose, final t)."""
    x, y, yaw = start
    t, first = t0, None
    for i in range(int(seconds / dt)):
        t = t0 + (i + 1) * dt
        vy = v[1] + sway * math.sin(2 * math.pi * 2.0 * t)
        x += (math.cos(yaw) * v[0] - math.sin(yaw) * vy) * dt
        y += (math.sin(yaw) * v[0] + math.cos(yaw) * vy) * dt
        yaw += v[2] * dt
        r = g.update(t, (x, y, yaw), cmd)
        first = first or r
    return first, (x, y, yaw), t


def test_normal_walk_with_sway_and_slower_than_commanded():
    g = DisturbanceGuard()
    assert run(g, 6.0, (0.35, 0, 0), v=(0.24, 0, 0), sway=0.4)[0] is None      # 70 % of the command, gait sway


def test_standing_is_quiet():
    assert run(DisturbanceGuard(), 3.0, (0, 0, 0))[0] is None


def test_sideways_shove_trips():
    g = DisturbanceGuard()
    first, pose, t = run(g, 3.0, (0.35, 0, 0), v=(0.25, 0, 0))
    assert first is None
    first, *_ = run(g, 1.0, (0.35, 0, 0), v=(0.25, 0.9, 0), start=pose, t0=t)
    assert first and first.startswith("pushed_sideways")


def test_pushed_back_trips():
    g = DisturbanceGuard()
    first, *_ = run(g, 3.5, (0.35, 0, 0), v=(-0.4, 0, 0))
    assert first and first.startswith("pushed_back")


def test_pushed_on_and_turned_by_hand():
    assert run(DisturbanceGuard(), 3.5, (0.35, 0, 0), v=(0.95, 0, 0))[0].startswith("pushed_on")
    assert run(DisturbanceGuard(), 3.5, (0.35, 0, 0), v=(0.25, 0, 1.6))[0].startswith("turned_by_hand")


def test_commanded_turn_is_not_a_disturbance():
    assert run(DisturbanceGuard(), 4.0, (0.2, 0, 0.5), v=(0.15, 0, 0.45))[0] is None


def test_no_pose_or_gap_gives_no_judgement():
    g = DisturbanceGuard()
    assert g.update(0.0, None, (0.35, 0, 0)) is None
    run(g, 1.0, (0.35, 0, 0), v=(0.25, 0, 0))
    assert g.update(5.0, (50.0, 0.0, 0.0), (0.35, 0, 0)) is None               # 4 s gap restarts the window, no jump judged
    assert g.update(5.05, (50.0, 0.0, 0.0), (0.35, 0, 0)) is None


def test_yaw_wraps():
    g = DisturbanceGuard()
    assert run(g, 3.0, (0, 0, 0.5), v=(0, 0, 0.45), start=(0, 0, 3.0))[0] is None


def test_start_up_lurch_is_not_judged():
    g = DisturbanceGuard()
    assert run(g, 1.8, (0.35, 0, 0), v=(0.0, 0.9, 0.0))[0] is None             # inside the 2 s start grace


def test_stopping_resets():
    g = DisturbanceGuard()
    run(g, 3.0, (0.35, 0, 0), v=(0.25, 0, 0))
    assert run(g, 1.0, (0, 0, 0), v=(0.3, 0.8, 0.0))[0] is None                # command zero: standing, nothing compared


def test_held_back_standing_in_place_while_commanded_to_walk():
    first, *_ = run(DisturbanceGuard(), 8.0, (0.35, 0, 0), v=(0.0, 0, 0))
    assert first and first.startswith("held_back")


def test_gentle_sideways_push_over_one_second():
    g = DisturbanceGuard()
    first, pose, t = run(g, 3.0, (0.35, 0, 0), v=(0.25, 0, 0))
    first, *_ = run(g, 1.2, (0.35, 0, 0), v=(0.25, 0.32, 0), start=pose, t0=t)
    assert first and first.startswith("pushed_sideways")


def test_one_zero_tick_does_not_reopen_the_grace():
    g = DisturbanceGuard()
    first, pose, t = run(g, 3.0, (0.35, 0, 0), v=(0.25, 0, 0))
    assert g.update(t + 0.05, (pose[0], pose[1], pose[2]), (0, 0, 0)) is None     # a key flicker: one zero tick
    first, *_ = run(g, 6.0, (0.35, 0, 0), v=(0.0, 0, 0), start=pose, t0=t + 0.05)  # robot held still
    assert first and first.startswith("held_back")


def test_gap_does_not_reopen_the_grace():
    g = DisturbanceGuard()
    first, pose, t = run(g, 3.0, (0.35, 0, 0), v=(0.25, 0, 0))
    first, *_ = run(g, 6.0, (0.35, 0, 0), v=(0.0, 0, 0), start=pose, t0=t + 0.6)   # 0.6 s without samples, then held still
    assert first and first.startswith("held_back")


def test_low_command_stepping_in_place_is_not_pushed_back():
    assert run(DisturbanceGuard(), 6.0, (0.25, 0, 0), v=(-0.03, 0, 0))[0] is None


def test_old_pose_is_no_pose():
    g = DisturbanceGuard()
    assert g.update(10.0, (0, 0, 0), (0.35, 0, 0), pose_t=9.0) is None
    assert not g._w


def test_sway_that_does_not_cancel_over_the_window():
    # side speed 0.3 m/s for 0.4 s then back: a window of 0.5 s sees up to ~0.2 m/s, below the 0.5 limit
    g = DisturbanceGuard()
    assert run(g, 6.0, (0.35, 0, 0), v=(0.25, 0, 0), sway=0.5)[0] is None


def test_missing_pose_sample_does_not_reopen_the_grace():
    g = DisturbanceGuard()
    first, pose, t = run(g, 3.0, (0.35, 0, 0), v=(0.25, 0, 0))
    assert g.update(t + 0.05, None, (0.35, 0, 0)) is None
    first, *_ = run(g, 6.0, (0.35, 0, 0), v=(0.0, 0, 0), start=pose, t0=t + 0.05)
    assert first and first.startswith("held_back")


def test_turn_that_continues_after_the_command_drops_is_not_a_hand():
    g = DisturbanceGuard()
    first, pose, t = run(g, 3.0, (0.3, 0, 0.5), v=(0.25, 0, 0.5))
    first, pose, t = run(g, 1.0, (0.3, 0, 0.0), v=(0.25, 0, 0.45), start=pose, t0=t)     # still turning ~1 s after the command stopped
    assert first is None
