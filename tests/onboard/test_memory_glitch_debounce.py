"""Sim c2g C1#0 / C3#1 / C5#1: a one-frame ~0.5 m camera/costmap glitch (lidar inf) latched in the stage memory, capped the speed below the
walk dead band (0.3 m/s) and the robot sent IDLE forever. The memory now needs persistence; real obstacles are still remembered."""
import math

from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage

INF = math.inf


class Clock:
    t = 100.0

    def __call__(self):
        return self.t


def _run(readings, cmd=(0.4, 0.0, 0.0), dt=0.1, **kw):
    kw.setdefault("memory_confirm_frames", 3)
    kw.setdefault("memory_confirm_s", 0.3)
    clk = Clock()
    it = iter(readings)
    cur = {"d": INF}

    def src(direction):
        return cur["d"] if direction > 0 else INF
    st = ObstacleStage(src, clock=clk, measured_yaw=0.0, **kw)
    out = []
    for d in readings:
        cur["d"] = d
        out.append(st.apply(cmd))
        clk.t += dt
    return st, out, cur, clk


def test_one_frame_glitch_does_not_latch_and_robot_keeps_walking():
    for glitch in (0.50, 0.475):
        st, out, _, _ = _run([INF, INF, glitch, INF, INF, INF, INF])
        assert not st._mem, glitch                       # nothing latched
        assert out[2].cmd[0] < 0.3                       # the live frame itself is still capped (fail safe for that frame)
        assert all(r.cmd[0] >= 0.3 for r in out[3:]), [r.cmd for r in out]   # later frames are clear: not capped below the walk floor


def test_two_frame_glitch_and_flicker_with_inf_does_not_latch():
    st, out, _, _ = _run([INF, 0.5, 0.5, INF, 0.5, INF, 0.5, 0.5, INF, INF, INF])
    assert not st._mem and out[-1].cmd[0] >= 0.3
    # and a flicker that alternates near/inf never builds a run
    st, out, _, _ = _run([0.6, INF] * 10)
    assert not st._mem


def test_persistent_real_obstacle_is_remembered_and_still_holds_in_blind_zone():
    # 0.9 m seen on 5 consecutive ticks (0.4 s), then the lidar loses it (inf): the memory must hold the robot
    st, out, cur, clk = _run([INF, 0.6, 0.6, 0.6, 0.6, 0.6], cmd=(0.0, 0.0, 0.0))
    assert 1 in st._mem
    cur["d"] = INF
    clk.t += 0.5
    r = st.apply((0.4, 0.0, 0.0))
    assert r.cmd[0] < 0.3 and r.reason in ("capped", "blocked") and r.distance <= 0.6
    # a closer persistent reading (0.55 m) holds the robot completely
    st2, out2, cur2, clk2 = _run([0.55] * 5, cmd=(0.3, 0.0, 0.0))
    cur2["d"] = INF
    clk2.t += 0.5
    r2 = st2.apply((0.4, 0.0, 0.0))
    assert r2.cmd[0] < 0.3 and st2._mem and r2.distance <= 0.55


def test_live_near_reading_still_stops_in_the_first_frame():
    st, out, _, _ = _run([0.45])
    assert out[0].cmd == (0.0, 0.0, 0.0)


def test_closer_glitch_does_not_tighten_an_existing_memory():
    st, out, cur, clk = _run([0.9] * 5, cmd=(0.0, 0.0, 0.0))
    assert abs(st._mem[1]["d0"] - 0.9) < 1e-9
    for d in (INF, 0.5, INF, INF):
        cur["d"] = d
        st.apply((0.0, 0.0, 0.0))
        clk.t += 0.1
    assert abs(st._mem[1]["d0"] - 0.9) < 1e-9


def test_debounce_off_restores_old_behaviour_and_validation():
    st, _, _, _ = _run([INF, 0.5, INF], memory_confirm_frames=1, memory_confirm_s=0.0)
    assert 1 in st._mem
    for bad in (0, 51, True, 2.5):
        try:
            ObstacleStage(lambda d: INF, memory_confirm_frames=bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_class_default_is_old_behaviour_and_wiring_enables_debounce():
    assert ObstacleStage(lambda d: INF).memory_confirm_frames == 1
    import inspect
    from humanoid_arc_bme.isaac import session
    from humanoid_arc_bme.onboard.runtime import cli
    assert "RECOMMENDED_CONFIRM_FRAMES" in inspect.getsource(session) and "RECOMMENDED_CONFIRM_FRAMES" in inspect.getsource(cli)
