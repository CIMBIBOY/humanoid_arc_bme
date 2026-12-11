"""A walk starts at the speed the robot steps at, not ramped up from zero (CommandShaper.v_start, click-to-go)."""

from humanoid_arc_bme.onboard.nav.limits import CommandShaper, NavLimits

L = NavLimits(v_fwd_max=0.35, v_back_max=0.33, v_min=0.31, wz_max=0.45)


def shaper(v_start=0.3):
    s = CommandShaper(L)
    s.v_start = v_start
    return s


def test_forward_request_starts_at_start_speed():
    assert 0.3 <= shaper()(0.35, 0.0, 0.05)[0] <= 0.35


def test_off_by_default_ramps_from_zero():
    assert CommandShaper(L)(0.35, 0.0, 0.05)[0] < 0.1


def test_stop_turn_and_reverse_are_not_raised():
    assert shaper()(0.0, 0.3, 0.05)[0] == 0.0
    assert shaper()(-0.33, 0.0, 0.05)[0] > -0.1
    assert shaper()(0.1, 0.0, 0.05, floor=False)[0] < 0.1


def test_tight_turn_below_start_speed_still_ramps():
    assert shaper()(0.35, 2.0, 0.05)[0] < 0.1          # saturated by the turn rate: the request itself is below 0.3


def test_switches_are_off_unless_set(monkeypatch):
    import importlib

    from humanoid_arc_bme.onboard.runtime import path_follow as PF
    for env, key, want_on in (("G1_WALK_START", "start_speed", 0.3), ("G1_WALK_FLOOR", "walk_floor", True)):
        for k in ("G1_WALK_START", "G1_WALK_FLOOR"):
            monkeypatch.delenv(k, raising=False)
        PF = importlib.reload(PF)
        assert not PF.TUNE[key]
        monkeypatch.setenv(env, "1")
        PF = importlib.reload(PF)
        assert PF.TUNE[key] == want_on
    for k in ("G1_WALK_START", "G1_WALK_FLOOR"):
        monkeypatch.delenv(k, raising=False)
    importlib.reload(PF)
