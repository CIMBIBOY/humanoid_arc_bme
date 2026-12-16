from humanoid_arc_bme.onboard.nav.hand_follow import JOINTS, HandFollow

REST = dict(zip(JOINTS, (-0.04, 0.37, 0.02, -0.37)))


def run(f, q, t0, seconds, standing=True):
    out, t = (0.0, 0.0), t0
    while t < t0 + seconds:
        out = f.update(t, q, standing)
        t += 0.02
    return out, t


def pulled(**d):
    q = dict(REST)
    for k, v in d.items():
        q[k + "_joint"] += v
    return q


def test_learns_rest_then_follows_the_pull_and_stops_when_let_go():
    f = HandFollow()
    out, t = run(f, REST, 0.0, 2.5)
    assert out == (0.0, 0.0) and not f.info["ready"]
    out, t = run(f, REST, t, 1.0)
    assert f.info["ready"] and out == (0.0, 0.0)
    out, t = run(f, pulled(left_shoulder_pitch=-0.3), t, 1.5)
    assert out == (0.3, 0.0)
    out, t = run(f, pulled(right_shoulder_pitch=0.3), t, 1.5)
    assert out == (-0.3, 0.0)
    out, t = run(f, pulled(right_shoulder_roll=0.3), t, 1.5)
    assert out == (0.0, 0.3)
    out, t = run(f, REST, t, 1.5)
    assert out == (0.0, 0.0)


def test_a_yank_or_a_missing_joint_stands():
    f = HandFollow()
    _, t = run(f, REST, 0.0, 3.5)
    out, t = run(f, pulled(left_shoulder_pitch=-1.2), t, 1.0)
    assert out == (0.0, 0.0) and f.info["yank"]
    assert f.update(t, {}, True) == (0.0, 0.0) and not f.info["ready"]
