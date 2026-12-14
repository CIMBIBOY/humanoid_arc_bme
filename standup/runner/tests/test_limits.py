import numpy as np
import pytest

import getup_runner as g
from getup_helpers import UPRIGHT


def sample(q=None, dq=None):
    return g.Sample(t=0, q=g.SONIC_DEFAULT.copy() if q is None else q, dq=np.zeros(29) if dq is None else dq, tau=np.zeros(29),
                    quat=UPRIGHT, gyro=np.zeros(3), acc=np.zeros(3))


def test_range_clamp(lay):
    s = sample()
    des = s.q.copy()
    des[3] = 5.0           # knee far beyond 2.88
    des[13] = -2.0         # waist roll beyond -0.52
    c = {}
    lay.safety.torque_scale = 1e6  # isolate the range clamp
    q = g.limit_command(lay, des, lay.kp, lay.kd, s, None, c)
    assert q[3] == pytest.approx(lay.joint_range[3, 1] - 0.02)
    assert q[13] == pytest.approx(lay.joint_range[13, 0] + 0.02)
    assert c["range"] == 2


def test_rate_clamp(lay):
    s = sample()
    prev = s.q.copy()
    des = prev + 1.0
    lay.safety.torque_scale = 1e6
    c = {}
    q = g.limit_command(lay, des, lay.kp, lay.kd, s, prev, c)
    step = lay.safety.max_target_rate * lay.dt
    moved = np.abs(q - prev)
    assert np.all(moved <= step + 1e-12)
    assert c["rate"] > 20


def test_torque_clamp_bounds_predicted_torque(lay):
    rng = np.random.default_rng(1)
    for _ in range(200):
        q_meas = g.SONIC_DEFAULT + rng.uniform(-0.3, 0.3, 29)
        dq = rng.uniform(-8, 8, 29)
        s = sample(q_meas, dq)
        des = q_meas + rng.uniform(-3, 3, 29)
        q = g.limit_command(lay, des, lay.kp, lay.kd, s, None, {})
        tau = lay.kp * (q - s.q) - lay.kd * s.dq
        lo, hi = lay.joint_range[:, 0] + 0.02, lay.joint_range[:, 1] - 0.02
        # Either the torque is within the limit, or the range clamp (applied last) pulled the target further:
        # then the target sits on a range edge.
        on_edge = np.isclose(q, lo) | np.isclose(q, hi)
        assert np.all((np.abs(tau) <= lay.effort + 1e-6) | on_edge)
        assert np.all((q >= lo - 1e-12) & (q <= hi + 1e-12))


def test_torque_clamp_exact_value(lay):
    s = sample()
    des = s.q.copy()
    des[3] += 2.0  # knee: kp 99.1 * 2 = 198 Nm > 139
    c = {}
    q = g.limit_command(lay, des, lay.kp, lay.kd, s, None, c)
    assert lay.kp[3] * (q[3] - s.q[3]) == pytest.approx(139.0)
    assert c["torque"] == 1


def test_zero_gain_joint_not_torque_clamped(lay):
    s = sample()
    kp = lay.kp.copy()
    kp[3] = 0.0
    des = s.q.copy()
    des[3] += 1.0
    q = g.limit_command(lay, des, kp, lay.kd, s, None, {})
    assert q[3] == pytest.approx(s.q[3] + 1.0)


def test_non_finite_target_raises(lay):
    s = sample()
    des = s.q.copy()
    des[0] = np.nan
    with pytest.raises(FloatingPointError):
        g.limit_command(lay, des, lay.kp, lay.kd, s, None, {})


def test_policy_step_clip_and_ema(lay):
    from getup_helpers import ConstPolicy
    r = g.Runner(lay, ConstPolicy(100.0), link=None, live=False, verbose=False)
    s = sample(np.zeros(29))
    q, a = r.policy_step(s)
    assert np.all(a == lay.action_clip) and r.counts["action_clip"] == 29
    des = lay.default + 0.5 * 5.0
    lo, hi = lay.joint_range[:, 0] + 0.02, lay.joint_range[:, 1] - 0.02
    np.testing.assert_allclose(q, np.clip(lay.action_ema * des, lo, hi))   # EMA from the measured pose (0)


def test_damping_command():
    c = g.Cmd.damping()
    assert np.all(c.kp == 0) and np.all(c.kd == 8.0)
