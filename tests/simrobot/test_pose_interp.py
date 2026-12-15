"""pose_interp.SampleBuffer: the robot is shown at the NEWEST physics sample, whatever the render process's speed. No Isaac."""

import numpy as np
import pytest

from humanoid_arc_bme.isaac.pose_interp import SampleBuffer

PERIOD = 0.02                                                  # the physics process publishes at 50 Hz


def _vec(x, yaw=0.0):
    return np.array([x, 0.0, 0.75, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2), 1.0, 0, 0, 0, 0, 0, x * 0.1])


@pytest.mark.parametrize("ratio", [1.0, 1.0 / 0.7, 1.6, 3.0])
def test_the_shown_state_never_trails_the_newest_sample_by_more_than_one_period(ratio):
    """The render process's clock runs 1/ratio of the physics clock (a loaded PC: rtf 0.7, or worse), and it also stalls for 0.4 s now and then."""
    b = SampleBuffer()
    q_wall = 0.0
    for k in range(8000):
        q_wall += 0.005 * (80 if k % 1500 == 700 else 1)       # a stall: the physics ran on meanwhile
        t_phys = q_wall * ratio
        t_s = int(t_phys / PERIOD) * PERIOD
        b.push(t_s, _vec(t_s))
        shown = b.at(k * 0.005)
        assert t_s - shown[0] < PERIOD + 1e-9                  # x = t (1 m/s): the shown x is the shown time
        assert b.shown_time() == pytest.approx(shown[0])


def test_the_delay_is_at_most_one_sample_period_and_interpolates_inside_the_window():
    b = SampleBuffer(delay_s=0.01)
    b.push(0.0, _vec(0.0))
    b.push(0.02, _vec(0.02))
    assert b.at()[0] == pytest.approx(0.01)
    b.push(0.04, _vec(0.04))
    assert b.at()[0] == pytest.approx(0.03)
    b2 = SampleBuffer(delay_s=0.5)                             # a delay beyond the window is capped at the older kept sample
    b2.push(0.0, _vec(0.0))
    b2.push(0.02, _vec(0.02))
    assert b2.at()[0] == pytest.approx(0.0)


def test_quaternion_takes_the_short_arc_and_stays_unit():
    b = SampleBuffer(delay_s=0.01)
    b.push(0.0, _vec(0.0, yaw=3.0))
    b.push(0.02, _vec(0.0, yaw=-3.0))                          # +3 rad to -3 rad is 0.28 rad the short way (through pi)
    q = b.at()[3:7]
    assert np.linalg.norm(q) == pytest.approx(1.0)
    assert abs(q[3]) > 0.99                                    # about the pole of the short arc (yaw ~ pi), not yaw 0


def test_discontinuity_starts_over_and_duplicates_are_ignored():
    b = SampleBuffer()
    b.push(1.0, _vec(1.0))
    b.push(1.0, _vec(9.0))
    assert len(b) == 1
    b.push(0.5, _vec(0.5))                                     # time went backwards: the physics process restarted
    assert len(b) == 1 and b.at()[0] == 0.5
    b.push(2.0, _vec(2.0))                                     # a gap beyond max_gap_s: a reset
    assert len(b) == 1
    assert SampleBuffer().at() is None
