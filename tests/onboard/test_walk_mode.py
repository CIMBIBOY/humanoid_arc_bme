"""SONIC planner speed ranges (localmotion_kplanner.hpp l.80-82): 1 SLOW_WALK 0.1-0.8, 2 WALK 0.8-2.5, 3 RUN 2.5-7.5 m/s."""
from __future__ import annotations

import dataclasses

import pytest

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
from humanoid_arc_bme.onboard.runtime import groot_controller as G

LIM = load_limits(DEFAULT_LIMITS)                                  # vx cap 0.2


def _ctl(walk_mode, vx_cap=None, clock=None):
    lim = LIM if vx_cap is None else dataclasses.replace(LIM, base_vel_max=(vx_cap, LIM.base_vel_max[1], LIM.base_vel_max[2]))
    t = clock or [0.0]
    tx = G.FakeTransport()
    c = G.GrootPlannerController(tx, enabled=True, threaded=False, clock=lambda: t[0], limits=lim, walk_mode=walk_mode,
                                 allow_walk_mode_2=walk_mode == "auto")
    c.on_arm(0.0, None)
    return c, tx, t


def _last(tx):
    return [f for k, f in tx.decoded() if k == "planner"][-1]


def test_mode_and_cap_mismatch_is_refused_at_config_time():
    with pytest.raises(ValueError, match="will not move"):
        _ctl(2, vx_cap=0.5)                                         # the robot's mistake: WALK with commands below 0.8
    with pytest.raises(ValueError, match="cap vx at <= 0.8"):
        _ctl(1, vx_cap=1.2)
    _ctl(1, vx_cap=0.8)
    _ctl(2, vx_cap=1.5)
    _ctl("auto", vx_cap=1.5)
    with pytest.raises(ValueError):
        _ctl(3, vx_cap=3.0)                                         # RUN is never selectable


def test_fixed_mode_keeps_the_sent_speed_inside_the_range():
    c, tx, t = _ctl(1, vx_cap=0.8)
    c.step(0.05, 0.05, None, (0.6, 0.0, 0.0))
    f = _last(tx)
    assert f["mode"] == 1 and f["speed"] == pytest.approx(0.6)
    c, tx, t = _ctl(2, vx_cap=1.5)
    c.step(0.05, 0.05, None, (0.5, 0.0, 0.0))                       # below WALK's range: stand (friday-demo rule 2026-12-11: never raised to 0.8)
    assert _last(tx)["mode"] == 0
    c.step(0.10, 0.05, None, (1.2, 0.0, 0.0))                       # inside the range: sent as commanded
    assert _last(tx)["mode"] == 2 and _last(tx)["speed"] == pytest.approx(1.2)


def test_auto_switches_with_hysteresis_and_dwell_and_never_runs():
    c, tx, t = _ctl("auto", vx_cap=2.0)
    modes = []
    for k, v in enumerate([0.5] * 10 + [0.82] * 10 + [0.9] * 30 + [0.78] * 10 + [0.7] * 30 + [2.4] * 10):
        t[0] = 0.05 * (k + 1)
        c.step(t[0], 0.05, None, (v, 0.0, 0.0))
        f = _last(tx)
        modes.append((v, f["mode"], f["speed"]))
        lo, hi = G.MODE_SPEED_RANGE[f["mode"]]
        assert lo - 1e-6 <= f["speed"] <= hi + 1e-6 or (f["mode"] == 1 and f["speed"] < lo)
    assert all(m == 1 for v, m, s in modes if v in (0.5, 0.82))     # 0.82 is inside the hysteresis band: stays SLOW_WALK
    assert modes[20][1] == 2 and modes[-1][1] == 2 and 3 not in {m for _, m, _ in modes}
    assert all(m == 2 for v, m, s in modes if v == 0.78)            # 0.78 > the 0.75 down threshold: stays WALK
    switches = sum(1 for a, b in zip(modes, modes[1:]) if a[1] != b[1])
    assert switches == 3                                            # up, down, up: no chatter


def test_auto_dwell_blocks_an_immediate_switch_back():
    c, tx, t = _ctl("auto", vx_cap=2.0)
    seq = [0.9] * 2 + [0.5] * 5
    out = []
    for k, v in enumerate(seq):
        t[0] = 0.05 * (k + 1)
        c.step(t[0], 0.05, None, (v, 0.0, 0.0))
        out.append(_last(tx)["mode"])
    assert out[1] == 2 and all(m == 2 for m in out[2:])            # within 1 s of the switch up: no switch down yet


def test_auto_above_0_8_needs_the_explicit_walk_mode_2_flag():
    lim = dataclasses.replace(LIM, base_vel_max=(1.5, LIM.base_vel_max[1], LIM.base_vel_max[2]))
    with pytest.raises(ValueError, match="allow_walk_mode_2"):
        G.GrootPlannerController(G.FakeTransport(), threaded=False, limits=lim, walk_mode="auto")
    lim8 = dataclasses.replace(LIM, base_vel_max=(0.8, LIM.base_vel_max[1], LIM.base_vel_max[2]))
    G.GrootPlannerController(G.FakeTransport(), threaded=False, limits=lim8, walk_mode="auto")       # capped at 0.8: fine
