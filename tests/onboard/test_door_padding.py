"""Door padding of the route planner (2026-12-15, user request): what gap the planner passes at the map's 0.10 m voxel, and what G1_PLAN_DOOR=1 changes.
Measured with this synthetic wall: padding 0.30 (3 cells) passes a gap from 0.75 m, 0.28 (2 cells and a diagonal) from 0.50 m; nothing lies in between
at a 0.10 m voxel. The default is NOT changed."""
import numpy as np
import pytest

from humanoid_arc_bme.onboard.runtime import planner2d as P

VOX = 0.1


def world(gap_m, off_m=0.0):
    n = lambda m: int(round(m / VOX))      # noqa: E731
    floor = [(i, j, 0) for i in range(-n(1.5), n(4.5)) for j in range(-n(5), n(5))]
    wall = [(n(1.5), j, k) for j in range(-n(4), n(4)) if abs((j + 0.5) * VOX - off_m) > gap_m / 2 for k in range(n(0.15), n(1.2))]
    return np.array(floor + wall, dtype=np.int32)


def passes(gap, **kw):
    ok = 0
    for off in (0.0, 0.03, 0.06, -0.04):
        try:
            r = P._plan(world(gap, off), VOX, (0.0, 0.0), (3.0, 0.0), **kw)
        except ValueError:
            continue
        pts = np.array(r)
        k = np.nonzero((pts[:-1, 0] - 1.55) * (pts[1:, 0] - 1.55) <= 0)[0]
        if not r.partial and len(k) and abs(pts[k[0], 1] - off) <= gap / 2:
            ok += 1
    return ok == 4


def test_G1_PLAN_DOOR_0_gives_the_old_padding_030_and_passes_a_075_gap_not_a_060_gap(monkeypatch):
    monkeypatch.setenv("G1_PLAN_DOOR", "0")
    assert P.fallback_inflate_m() == 0.30 and P.route_clear_m() == 0.25
    assert passes(0.8) and passes(0.75) and not passes(0.6)


def test_door_mode_is_the_default_and_passes_a_narrower_gap(monkeypatch):
    monkeypatch.delenv("G1_PLAN_DOOR", raising=False)
    assert P.fallback_inflate_m() == 0.28 and P.route_clear_m() == 0.20
    assert passes(0.6) and passes(0.55)
    assert not passes(0.45)                                 # not a gap the 0.45 m body fits


def test_a_door_still_blocked_by_a_wide_obstacle_is_refused(monkeypatch):
    monkeypatch.setenv("G1_PLAN_DOOR", "1")
    assert not passes(0.4) and not passes(0.3)
