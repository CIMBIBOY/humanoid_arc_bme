"""pose_interp.SampleBuffer: the display of a robot whose state arrives in discrete samples from another process. No Isaac."""

import numpy as np
import pytest

from humanoid_arc_bme.isaac.pose_interp import SampleBuffer


def _vec(x, yaw=0.0):
    return np.array([x, 0.0, 0.75, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2), 1.0, 0, 0, 0, 0, 0, x * 0.1])


def test_linear_motion_is_shown_at_the_query_time_minus_the_delay():
    b = SampleBuffer(delay_s=0.04)
    out = []
    for k in range(400):                                     # render process: 5 ms steps; samples (1 m/s) every 20 ms with a little arrival jitter
        q = k * 0.005
        t_s = int(q / 0.02) * 0.02
        b.push(t_s, _vec(t_s))
        out.append(b.at(q)[0])
    out = np.array(out[100:])
    assert np.abs(np.diff(out) - 0.005).max() < 0.0005       # 1 m/s shown as 5 mm per step: no 20 ms staircase
    assert np.abs(np.diff(out, 2)).max() < 0.0005


def test_a_render_stall_does_not_make_the_motion_jump():
    b = SampleBuffer(delay_s=0.04)
    out = []
    for k in range(1200):
        q = k * 0.005                                         # this process's simulation time
        wall = q + (0.2 if k >= 200 else 0.0)                 # it stalled 200 ms at q = 1 s: the physics process's samples ran on meanwhile
        t_s = int(wall / 0.02) * 0.02
        b.push(t_s, _vec(t_s))
        out.append(b.at(q)[0])
    d2 = np.abs(np.diff(out, 2))[20:]                         # (the first 0.1 s is the start from rest)
    assert d2.max() < 0.002                                   # m per step^2 (1 m/s): the shown motion keeps its speed, no jump, no freeze
    assert np.diff(out)[-100:] == pytest.approx(0.005, abs=0.0003)


def test_quaternion_takes_the_short_arc_and_stays_unit():
    b = SampleBuffer(delay_s=0.0)
    b.push(0.0, _vec(0.0, yaw=3.0))
    b.push(0.02, _vec(0.0, yaw=-3.0))                          # +3 rad to -3 rad is 0.28 rad the short way (through pi)
    q = b.at(0.01)[3:7]
    assert np.linalg.norm(q) == pytest.approx(1.0)
    assert abs(q[3]) > 0.99                                    # about the pole of the short arc (yaw ~ pi), not yaw 0


def test_discontinuity_starts_over_and_duplicates_are_ignored():
    b = SampleBuffer()
    b.push(1.0, _vec(1.0))
    b.push(1.0, _vec(9.0))
    assert len(b) == 1
    b.push(0.5, _vec(0.5))                                     # time went backwards: the physics process restarted
    assert len(b) == 1 and b.at(0.5)[0] == 0.5
    b.push(2.0, _vec(2.0))                                     # a gap beyond max_gap_s: a reset
    assert len(b) == 1
    assert SampleBuffer().at(0.0) is None
