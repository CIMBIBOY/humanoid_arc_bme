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


def test_a_flipping_detour_is_held_and_given_up_and_the_follow_distance_applies():
    from humanoid_arc_bme.onboard.nav.person_track import PersonTrack

    t = PersonTrack()
    seen = lambda now, at=(1.5, 0.0): (setattr(t, "at", at), setattr(t, "_seen", now))
    turns = []
    for i in range(16):                                   # the detour point jumps left / right every 0.1 s
        seen(i * 0.1)
        turns.append(t.drive(i * 0.1, via=(0.3, 0.5 if i % 2 == 0 else -0.5))[1])
    assert all(w > 0 for w in turns)                      # held on one side for VIA_HOLD_S
    for i in range(16, 80):
        seen(i * 0.1)
        vx, wz = t.drive(i * 0.1, via=(0.3, 0.5 if i % 2 == 0 else -0.5))
    assert t._no_via_until > 0                            # never stepped: detours dropped, it faces the person
    t.reset()
    t.stop_m = 1.5
    seen(0.0, (1.4, 0.0))
    assert t.drive(0.0) == (0.0, 0.0)                     # closer than the distance set: stands


def test_route_following_settles_after_a_large_turn_and_turns_a_bit_faster():
    from types import SimpleNamespace

    from humanoid_arc_bme.onboard.runtime import path_follow as P

    me = SimpleNamespace()
    cls = next(c for c in vars(P).values() if isinstance(c, type) and "_turn_then_settle" in vars(c))
    step = lambda now, vx, wz: cls._turn_then_settle(me, now, vx, wz)
    assert step(0.0, 0.0, 0.3) == (0.0, 0.39)
    for i in range(1, 20):
        step(i * 0.1, 0.0, 0.3)
    assert step(2.0, 0.33, 0.1) == (0.0, 0.0) and step(2.5, 0.33, 0.1) == (0.0, 0.0)      # settling
    assert step(2.8, 0.33, 0.1) == (0.33, 0.1)


def _blob(x, y, n=24):
    import numpy as np

    g = np.random.default_rng(0)
    return np.column_stack([x + g.uniform(-0.12, 0.12, n), y + g.uniform(-0.12, 0.12, n), g.uniform(1.05, 1.45, n)])


def test_a_chair_that_stays_put_is_not_taken_over_when_the_person_walks_off_fast():
    import numpy as np

    from humanoid_arc_bme.onboard.nav.person_track import PersonTrack

    def run(pose):
        t = PersonTrack()
        for i in range(40):                                    # 4 s: the person 1.5 m ahead, a chair beside it
            t.update(i * 0.1, np.vstack([_blob(1.5, 0.0), _blob(1.5, 0.45)]), 0, 0.0, pose)
        assert t.at is not None and abs(t.at[1]) < 0.1
        for i in range(40, 60):                                # the person is gone (walked off); only the chair remains
            t.update(i * 0.1, _blob(1.5, 0.45), 0, 0.0, pose)
        return t.at

    assert run(None)[1] > 0.3                                  # without a pose: the old behaviour, it jumps to the chair
    with_pose = run((0.0, 0.0, 0.0))
    assert with_pose is None or abs(with_pose[1]) < 0.1        # with one: it does not


def test_the_search_circle_grows_and_follows_the_walking_direction():
    import numpy as np

    from humanoid_arc_bme.onboard.nav.person_track import PersonTrack

    t = PersonTrack()
    for i in range(10):                                        # walking away at 1 m/s
        t.update(i * 0.1, _blob(1.5 + i * 0.1, 0.0), 0, 0.0)
    t.update(1.0, np.zeros((0, 3)), 0, 0.0)                    # one dropout
    got = t.update(1.8, _blob(3.3, 0.0), 0, 0.0)               # 0.9 s later he is 1.4 m further: outside the old 0.5 m circle
    assert got is not None and got[0] > 3.0
