from humanoid_arc_bme.onboard.runtime.path_follow import PIVOT_AFTER_S, NavSessionAdapter

LIMIT = 0.15


def _ticks(rule, wz, start, seconds, vx=0.4):
    out, t = [], start
    while t <= start + seconds + 1e-9:
        out.append(rule._pivot_wanted(t, vx, wz, LIMIT))
        t += 0.02
    return out, t


def test_a_short_turn_request_is_walked_through():
    g = NavSessionAdapter.__new__(NavSessionAdapter)
    a, t = _ticks(g, 0.5, 0.0, PIVOT_AFTER_S - 0.1)
    b, t = _ticks(g, 0.2, t, 0.1)
    c, _ = _ticks(g, 0.5, t, PIVOT_AFTER_S - 0.1)        # two short ones do not add up
    assert not any(a + b + c)


def test_a_lasting_turn_request_pivots_until_back_within_the_limit():
    g = NavSessionAdapter.__new__(NavSessionAdapter)
    a, t = _ticks(g, -0.5, 0.0, PIVOT_AFTER_S + 0.1)
    assert not a[0] and a[-1]
    assert g._pivot_wanted(t, 0.4, -0.2, LIMIT)          # still above the limit: keep turning
    assert not g._pivot_wanted(t + 0.02, 0.4, -0.15, LIMIT)
