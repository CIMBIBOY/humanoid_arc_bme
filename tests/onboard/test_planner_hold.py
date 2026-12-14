from humanoid_arc_bme.onboard.runtime.planner_hold import PlannerHold


def make(enabled=True):
    t = [100.0]
    return t, PlannerHold(clock=lambda: t[0], enabled=enabled, lead_s=0.0)


def test_off_passes_everything():
    _t, h = make(False)
    assert h(1, 0.4, 0.0, 0.0) == (0.4, 0.0, 0.0) and h(1, 0.401, 0.001, 0.0) == (0.401, 0.001, 0.0)


def test_small_changes_are_held_then_sent_after_the_interval():
    t, h = make()
    first = h(1, 0.4, 0.0, 0.0)
    t[0] += 0.5
    assert h(1, 0.41, 0.08, 0.0) == first                       # too soon
    t[0] += 0.6
    assert h(1, 0.41, 0.08, 0.0) == (0.41, 0.08, 0.0)           # due
    t[0] += 5.0
    assert h(1, 0.41, 0.10, 0.0) == (0.41, 0.08, 0.0)           # a turn below the threshold: never sent


def test_slowing_and_large_turns_go_out_at_once():
    t, h = make()
    h(1, 0.5, 0.0, 0.0)
    t[0] += 0.05
    assert h(1, 0.35, 0.0, 0.0)[0] == 0.35
    t[0] += 0.05
    assert h(1, 0.35, 0.3, 0.0)[1] == 0.3
    t[0] += 0.05
    assert h(2, 0.35, 0.3, 0.0) and h(1, 0.45, 0.3, 0.0)[0] == 0.45   # a mode change takes everything


def test_a_reached_speed_is_sent_after_the_ramp():
    t, h = make()
    h(1, 0.31, 0.0, 0.0)
    t[0] += 1.1
    assert h(1, 0.35, 0.0, 0.0)[0] == 0.35


def test_facing_and_direction_together_count_as_one_turn():
    t, h = make()
    h(1, 0.35, 0.0, 0.0)
    t[0] += 0.05
    assert h(1, 0.35, 0.15, 0.15) == (0.35, 0.15, 0.15)


def _controller(enabled):
    from humanoid_arc_bme.onboard.runtime.groot_controller import FakeTransport, GrootPlannerController, decode_message
    t = [10.0]
    c = GrootPlannerController(FakeTransport(), enabled=True, threaded=False, clock=lambda: t[0], min_walk_speed=0.3)
    c.hold.enabled, c.hold.lead_s = enabled, 0.0
    c.on_arm(t[0], None)

    def run(vx, wz, ticks):
        for _ in range(ticks):
            t[0] += 0.05
            c.step(t[0], 0.05, None, (vx, 0.0, wz))
        return decode_message(c.tx.sent[-1])[1]
    return t, c, run


def test_controller_stop_does_not_turn_to_a_heading_never_sent():
    import math
    for stop in ("zero command", "disarm"):
        t, c, run = _controller(True)
        walking = run(0.35, 0.0, 5)
        walking = run(0.35, 0.4, 8)                              # turning: held back below the urgent threshold
        sent = math.atan2(walking["facing"][1], walking["facing"][0])
        assert c.yaw - sent > 0.05
        if stop == "disarm":
            c.on_disarm(t[0], "stop")
            msg = decode_message_last(c)
        else:
            msg = run(0.0, 0.0, 2)
        assert abs(math.atan2(msg["facing"][1], msg["facing"][0]) - sent) < 1e-6 and msg["mode"] == 0


def test_controller_slows_at_once():
    _t, _c, run = _controller(True)
    assert abs(run(0.35, 0.0, 30)["speed"] - 0.35) < 1e-6
    assert abs(run(0.33, 0.0, 2)["speed"] - 0.33) < 1e-6
    assert run(0.0, 0.0, 2)["mode"] == 0


def decode_message_last(c):
    from humanoid_arc_bme.onboard.runtime.groot_controller import decode_message
    return decode_message(c.tx.sent[-1])[1]


def test_speed_sent_never_exceeds_the_request_by_more_than_the_margin():
    t, h = make()
    h(1, 0.5, 0.0, 0.0)
    for k in range(200):
        t[0] += 0.05
        want = 0.5 - 0.002 * k
        assert h(1, want, 0.0, 0.0)[0] <= want + 0.002 + 1e-9


def test_reset_after_a_stop():
    t, h = make()
    h(1, 0.4, 0.0, 0.0)
    h.reset()
    t[0] += 0.01
    assert h(1, 0.4, 0.1, 0.0) == (0.4, 0.1, 0.0)


def test_the_facing_sent_leads_the_turn_and_is_capped():
    t, h = make()
    h.lead_s = 0.7
    assert abs(h(1, 0.35, 0.0, 0.0, 0.2)[1] - 0.14) < 1e-9
    t[0] += 5.0
    assert abs(h(1, 0.35, 0.0, 0.0, 1.0)[1] - 0.35) < 1e-9          # capped
    assert h.release() is None                                      # with a lead the stop keeps the commanded facing


def test_a_steady_turn_changes_the_message_about_once_a_second():
    t, h = make()
    h.lead_s = 0.7
    for k in range(200):                                            # 10 s at 0.2 rad/s
        t[0] += 0.05
        h(1, 0.35, 0.01 * k, 0.0, 0.2)
    assert h.changes <= 11


def test_command_clock_defaults_and_slot():
    t = [100.0]
    h = PlannerHold(clock=lambda: t[0], command_clock=True)
    assert h.enabled and h.lead_s == 1.0 and h.lead_max == 0.5
    sp, f, _r = h(1, 0.4, 0.0, 0.0, 0.8)
    assert sp == 0.4 and abs(f - 0.5) < 1e-9                    # lead 1.0 s * 0.8 rad/s, capped at 0.5 rad
    t[0] += 0.5
    assert h(1, 0.45, 0.0, 0.0, 0.8)[0] == 0.4                  # an increase waits for the slot
    assert h(1, 0.30, 0.0, 0.0, 0.8)[0] == 0.30                 # slowing goes out at once
    t[0] += 1.1
    assert h(1, 0.45, 0.0, 0.0, 0.8)[0] == 0.45                 # slot due


def test_command_clock_off_by_default_and_env(monkeypatch):
    monkeypatch.delenv("G1_MESSAGE_CLOCK", raising=False)
    monkeypatch.delenv("G1_MESSAGE_HOLD", raising=False)
    assert not PlannerHold().enabled
    monkeypatch.setenv("G1_MESSAGE_CLOCK", "1")
    h = PlannerHold()
    assert h.enabled and h.command_clock and h.lead_s == 1.0
