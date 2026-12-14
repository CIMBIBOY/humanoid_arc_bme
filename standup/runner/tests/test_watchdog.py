"""Every watchdog trigger, and what the runner does for each (damping / freeze / stop publishing), on synthetic replay traces."""
import numpy as np
import pytest

import getup_runner as g
from getup_helpers import SUPINE, UPRIGHT, ConstPolicy, concat, lying, quat_pitch, run, segment, standing


def first_fault_phase(r):
    """Phase entered right after the first fault."""
    for _t, msg in r.events:
        if msg.startswith("-> DAMP") or msg.startswith("-> ESTOP_HOLD") or msg.startswith("-> RELEASED"):
            return msg.split()[1]
    return None


def published_after(link, t):
    return [c for ts, c in link.published if ts > t]


@pytest.mark.parametrize("reason, posture, phase, expected", [
    # PROTOCOL.md section 4: never damp an upright robot by itself (damping drops it like a plank, floor at 1.1-1.25 s)
    ("foreign_lowcmd", "upright", "HOLD_FOR_SONIC", "release"), ("foreign_lowcmd", "lying", "RAMP", "release"),
    ("key_d", "upright", "POLICY", "damp"), ("remote_L2B", "upright", "HOLD_FOR_SONIC", "damp"),   # operator's explicit choice
    ("key", "lying", "POLICY", "damp"), ("key", "rising", "POLICY", "damp"),
    ("key", "upright", "POLICY", "policy_hold"), ("remote_B", "upright", "HOLD_FOR_SONIC", "policy_hold"),
    ("key", "upright", "POLICY_HOLD", "policy_hold"),      # a second stop is only noted
    ("key", "upright", "GATE_OPEN", "policy_hold"), ("tilt", "upright", "GATE_OPEN", "policy_hold"),
    ("tilt", "upright", "POLICY", "policy_hold"), ("overrun_period", "upright", "HOLD_FOR_SONIC", "policy_hold"),
    ("motor_temp", "upright", "POLICY", "policy_hold"), ("joint_range", "upright", "POLICY", "policy_hold"),
    ("stale_lowstate", "upright", "POLICY", "hold"), ("tick_frozen", "upright", "POLICY", "hold"),
    ("nonfinite", "upright", "POLICY", "hold"), ("exception", "upright", "POLICY_HOLD", "hold"),
    ("mode_pr", "upright", "POLICY", "hold"),
    ("stale_lowstate", "rising", "POLICY", "damp"), ("joint_velocity", "rising", "POLICY", "damp"),
    ("tilt", "lying", "POLICY_HOLD", "damp"),              # down
    ("ramp_only", "lying", "RAMP", "hold"), ("done_no_handover", "upright", "POLICY", "policy_hold"),
    ("standing", "standing", "POLICY", "damp"),            # an unknown posture word never counts as upright
])
def test_decide_estop_table(reason, posture, phase, expected):
    assert g.decide_estop(reason, posture, phase) == expected


def test_posture_classes(lay):
    sc = lay.safety
    assert g.classify_posture(90, 0.05, sc) == "lying"
    assert g.classify_posture(40, 0.40, sc) == "rising"
    assert g.classify_posture(5, 0.45, sc) == "rising"     # upright but low (kneeling / squat)
    assert g.classify_posture(5, 0.75, sc) == "standing"


def test_key_while_lying_damps(lay):
    tr = concat(lying(0, 4.0))
    r, link, code = run(tr, lay, keys=[(1.0, "x")])
    assert r.fault == "key" and code == 2
    assert first_fault_phase(r) == "DAMP"
    after = published_after(link, 1.0)
    assert after and all(np.all(c.kp == 0) and np.all(c.kd == 8.0) for c in after)


def test_key_while_standing_keeps_policy_second_key_only_noted(lay):
    tr = concat(lying(0, 3.0), standing(3.0, 3.0))
    pol = ConstPolicy(0.0)
    r, link, code = run(tr, lay, policy=pol, keys=[(3.5, "x"), (4.5, "x"), (4.5, "x")], handover=True)
    assert r.fault == "key" and code == 2
    assert [m.split()[1] for _t, m in r.events if m.startswith("-> ")] == ["RAMP", "POLICY", "POLICY_HOLD"]
    held = [c for ts, c in link.published if ts > 3.55]
    assert held and all(np.allclose(c.kp, lay.kp) for c in held)       # policy gains to the end: never damped
    assert held[-1] is link.published[-1][1] and link.published[-1][0] > 5.9
    assert r.phase == "POLICY_HOLD"


def test_d_while_standing_damps_at_once(lay):
    tr = concat(lying(0, 3.0), standing(3.0, 3.0))
    r, link, _ = run(tr, lay, keys=[(3.5, "d")])
    assert r.fault == "key_d" and first_fault_phase(r) == "DAMP"


def test_stale_lowstate_lying_damps(lay):
    a, b = lying(0, 3.0), lying(3.3, 1.0)   # 0.3 s with no lowstate
    r, link, _ = run(concat(a, b), lay)
    assert r.fault == "stale_lowstate" and first_fault_phase(r) == "DAMP"
    t_fault = [t for t, m in r.events if m.startswith("-> DAMP")][0]
    assert 3.09 <= t_fault <= 3.14  # within one tick after 100 ms


def test_stale_lowstate_standing_freezes_then_damps_after_2s(lay):
    a, b = lying(0, 3.0), standing(3.0, 1.0)
    c = standing(7.0, 0.5)   # 3 s gap
    r, link, _ = run(concat(a, b, c), lay)
    assert r.fault == "stale_lowstate" and first_fault_phase(r) == "ESTOP_HOLD"
    t_hold = [t for t, m in r.events if m.startswith("-> ESTOP_HOLD")][0]
    t_damp = [t for t, m in r.events if m.startswith("-> DAMP")][0]
    assert 4.09 < t_hold < 4.14 and 6.05 < t_damp < 6.15          # frozen up to stale_hold_max_s, then damping
    frozen = [c for ts, c in link.published if t_hold <= ts < t_damp]
    assert frozen and all(np.allclose(c.kp, lay.kp) and np.allclose(c.q, frozen[0].q) for c in frozen)


def test_short_stale_standing_policy_takes_back_over(lay):
    a, b = lying(0, 3.0), standing(3.0, 1.0)
    c = standing(4.4, 1.5)   # 0.4 s gap
    r, link, _ = run(concat(a, b, c), lay)
    ph = [m.split()[1] for _t, m in r.events if m.startswith("-> ")]
    assert ph == ["RAMP", "POLICY", "HOLD_FOR_SONIC", "ESTOP_HOLD", "POLICY_HOLD"] and r.phase == "POLICY_HOLD"
    assert all(np.allclose(c.kp, lay.kp) for ts, c in link.published if ts > 3.0)   # never damped


def test_tick_frozen(lay):
    tr = concat(lying(0, 4.0))
    tr["tick"][1000:] = tr["tick"][1000]   # new timestamps, same tick: firmware stuck
    r, _, _ = run(tr, lay)
    assert r.fault == "tick_frozen"


def test_overrun_period(lay):
    r, _, _ = run(concat(lying(0, 4.0)), lay, delays={1.0: 0.05})
    assert r.fault == "overrun_period" and first_fault_phase(r) == "DAMP"


def test_joint_out_of_range(lay):
    tr = concat(lying(0, 4.0))
    tr["q"][1000:, 3] = -0.3   # knee below -0.087 - 0.1
    r, _, _ = run(tr, lay)
    assert r.fault == "joint_range"


def test_joint_velocity(lay):
    tr = concat(lying(0, 4.0))
    tr["dq"][1000:, 3] = 19.0   # knee motor limit 20 rad/s, fault above 18
    r, _, _ = run(tr, lay)
    assert r.fault == "joint_velocity"


def test_motor_temperature_and_error_bits(lay):
    tr = concat(lying(0, 4.0))
    tr["temp"][1000:, 5] = 76
    r, _, _ = run(tr, lay)
    assert r.fault == "motor_temp"
    tr = concat(lying(0, 4.0))
    tr["err"][1000:, 2] = 1
    r, _, _ = run(tr, lay)
    assert r.fault == "motor_error"


def test_tilt_only_after_standing(lay):
    # lying at 90 deg for the whole get-up: no tilt fault (the get-up passes through large tilts)
    r, _, _ = run(concat(lying(0, 4.0)), lay)
    assert r.fault is None
    # stood, then tilts 35 deg: the policy keeps balancing (not damped: PROTOCOL section 4)
    tr = concat(lying(0, 3.0), standing(3.0, 1.0), segment(4.0, 1.0, g.SONIC_DEFAULT, quat_pitch(35)))
    r, link, _ = run(tr, lay)
    assert r.fault is None and r.phase == "HOLD_FOR_SONIC" and first_fault_phase(r) is None   # still waiting for SONIC
    assert any(reason == "tilt" for _t, reason in r.notes)
    assert all(np.allclose(c.kp, lay.kp) for ts, c in link.published if ts > 3.0)
    # then down (tilt 80 deg): damping once it has been down for 0.5 s
    tr = concat(lying(0, 3.0), standing(3.0, 1.0), segment(4.0, 0.5, g.SONIC_DEFAULT, quat_pitch(35)),
                segment(4.5, 1.5, g.SONIC_DEFAULT, quat_pitch(80)))
    r, link, _ = run(tr, lay)
    t_damp = [t for t, m in r.events if m.startswith("-> DAMP")][0]
    assert r.phase == "DAMP" and 4.99 <= t_damp <= 5.03 and r.fault == "down" and r.exit_code == 2
    # and down by height (sitting on the floor upright, FK height < 0.4 m) also counts
    sit = g.SONIC_DEFAULT.copy()
    sit[[0, 6]], sit[[3, 9]], sit[[4, 10]] = -2.0, 2.6, -0.6
    assert g.estimate_height(sit, UPRIGHT)[0] < 0.4
    tr = concat(lying(0, 3.0), standing(3.0, 1.0), segment(4.0, 0.3, g.SONIC_DEFAULT, quat_pitch(35)),
                segment(4.3, 1.5, sit, UPRIGHT))
    r, _, _ = run(tr, lay)
    assert r.phase == "DAMP"


def test_getup_timeout(lay):
    lay.safety.getup_timeout_s = 3.0
    r, _, _ = run(concat(lying(0, 8.0)), lay)
    assert r.fault == "getup_timeout" and first_fault_phase(r) == "DAMP"


def test_remote_buttons(lay):
    tr = concat(lying(0, 4.0))
    tr["buttons"][1000:] = g.BTN_B
    r, _, _ = run(tr, lay)
    assert r.fault == "remote_B" and first_fault_phase(r) == "DAMP"
    tr = concat(lying(0, 3.0), standing(3.0, 2.0))
    tr["buttons"][1750:] = g.BTN_B | g.BTN_L2      # at 3.5 s, while standing
    r, _, _ = run(tr, lay)
    assert r.fault == "remote_L2B" and first_fault_phase(r) == "DAMP"


def test_foreign_writer_before_done_stops_publishing(lay):
    tr = concat(lying(0, 4.0), foreign=[2.5])
    r, link, code = run(tr, lay)
    assert r.fault == "foreign_lowcmd" and code == 4 and r.phase in ("RELEASED", "FINISHED")
    assert not published_after(link, 2.5 + 1e-9)


def test_nonfinite_policy_output_damps(lay):
    r, link, code = run(concat(lying(0, 4.0)), lay, policy=ConstPolicy(np.nan))
    assert r.fault == "nonfinite" and first_fault_phase(r) == "DAMP" and code == 2
    t_fault = [t for t, m in r.events if m.startswith("-> DAMP")][0]
    assert 2.0 <= t_fault <= 2.05   # first POLICY tick after the 2 s ramp


def test_dry_run_never_publishes_and_logs_foreign(lay):
    tr = concat(lying(0, 3.0), standing(3.0, 3.0), foreign=[1.0])
    r, link, _ = run(tr, lay, live=False, keys=[(5.5, "x")])
    assert link.published == []
    assert any("dry run: logged only" in m for _t, m in r.events)
    assert r.done_t is not None   # done detection still runs in a dry run
