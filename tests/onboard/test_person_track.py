import numpy as np

from humanoid_arc_bme.onboard.nav.person_track import PersonTrack


def blob(x, y, z=1.2, n=30, w=0.15):
    rng = np.random.default_rng(1)
    return np.c_[x + rng.uniform(-w, w, n), y + rng.uniform(-w, w, n), np.full(n, z)]


def test_picks_the_person_beside_the_hand_and_follows_them_ahead():
    t = PersonTrack()
    other, own_arm = blob(0.6, -0.6), blob(0.4, 0.3, z=0.9)
    assert t.update(0.0, np.vstack([other, own_arm]), 1) is None             # wrong side, and the arm is too low
    x = 0.3
    for i in range(20):                                                      # the person walks ahead, 1 m/s
        at = t.update(0.1 * (i + 1), np.vstack([blob(x + 0.1 * i, 0.55), other]), 1)
        assert at is not None and abs(at[0] - (x + 0.1 * i)) < 0.1 and abs(at[1] - 0.55) < 0.1


def test_a_wall_is_not_a_person_and_a_lost_one_is_dropped():
    t = PersonTrack()
    wall = np.c_[np.linspace(-0.3, 1.5, 200), np.full(200, 0.7), np.full(200, 1.2)]
    assert t.update(0.0, wall, 1) is None
    assert t.update(0.1, blob(0.3, 0.6), 1) is not None
    assert t.update(0.5, np.zeros((0, 3)), 1) is not None                    # briefly hidden
    assert t.update(2.0, np.zeros((0, 3)), 1) is None
