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


def test_following_walks_and_turns_but_never_backwards_and_stops_when_lost():
    t = PersonTrack()
    assert t.update(0.0, blob(0.8, 0.7), 0) is None                     # not in front
    assert t.update(0.1, blob(0.6, 0.0), 0) is not None and t.drive(0.1) == (0.0, 0.0)
    for i, x in enumerate((1.0, 1.4, 1.8)):
        t.update(0.2 + 0.1 * i, blob(x, 0.0), 0)
    vx, wz = t.drive(0.4)
    assert vx == 0.4 and wz == 0.0
    assert t.drive(1.2) == (0.0, 0.0)                                   # not seen for 0.8 s
    assert t.update(10.0, blob(1.5, 0.0), 0) is None and t.lost          # gone: never picks up somebody else
    t.reset()
    t.update(3.0, blob(0.45, 0.0), 0)
    assert t.drive(3.0) == (0.0, 0.0)                                   # close: stands, never backwards
    t.update(3.1, blob(0.45, 0.3), 0)
    assert t.drive(3.1)[1] > 0                                          # to the left: turns left


def test_the_person_followed_is_not_an_obstacle_and_may_always_be_turned_to():
    from types import SimpleNamespace

    from humanoid_arc_bme.onboard.nav.footprint_guard import without_person
    from humanoid_arc_bme.onboard.nav.obstacle_stage import StageResult
    from humanoid_arc_bme.onboard.runtime.operator_runtime import OperatorRuntime

    cells = np.array([[0.5, 0.0, 1.0], [0.6, 0.2, 0.2], [1.6, 0.0, 0.5]])
    assert len(without_person(cells, (0.55, 0.0))) == 1 and len(without_person(cells, None)) == 3

    def stage(mode, reason):
        res = StageResult((0.0, 0.0, 0.0), 0.0, reason, 0.2, 0.0, 1, None)
        rt = SimpleNamespace(obstacle=SimpleNamespace(apply=lambda c: res, has_sensor=True), controller=SimpleNamespace(), follow_mode=mode,
                             _obstacle_key=None, _safe_log=lambda *a: None)
        return OperatorRuntime._obstacle_stage(rt, 1.0, (0.3, 0.0, 0.4))

    assert stage("person", "blocked") == (0.0, 0.0, 0.4)
    assert stage("person", "no_reading") == (0.0, 0.0, 0.0) and stage("off", "blocked") == (0.0, 0.0, 0.0)


def test_faces_first_steps_back_only_with_room_and_waits_for_a_lost_person():
    t = PersonTrack()
    t.update(0.0, blob(1.2, 0.0), 0)
    t.update(0.1, blob(1.1, 0.45), 0)
    vx, wz = t.drive(0.1)
    assert vx == 0.0 and wz > 0                                          # 22 deg off: turn first
    t.reset()
    t.update(0.0, blob(0.42, 0.0, w=0.02), 0)
    t.at = (0.37, 0.0)
    assert t.drive(0.0)[0] == 0.0 and t.drive(0.0, room_behind=True)[0] == -0.31
    assert t.update(5.0, np.zeros((0, 3)), 0) is not None and t.drive(5.0) == (0.0, 0.0) and not t.lost
    assert t.update(9.0, blob(0.6, 0.0), 0) is None and t.lost
