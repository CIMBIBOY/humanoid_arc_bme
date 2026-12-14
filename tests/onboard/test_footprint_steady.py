"""Anti-flicker (operator, 2026-12-14): a one-frame reading does not count, a repeated one does."""
import numpy as np

from humanoid_arc_bme.onboard.nav.footprint_guard import FootprintConfig, FootprintGuard


def guard(n=2):
    g = FootprintGuard.__new__(FootprintGuard)
    g.cfg = FootprintConfig(live_confirm=n)
    return g


def cells(*xy):
    return np.array([(x, y, 0.5) for x, y in xy], float).reshape(-1, 3)


def test_a_one_frame_speck_is_ignored_and_a_repeating_one_counts():
    g = guard()
    g._steady(cells())
    assert len(g._steady(cells((0.6, 0.0)))) == 0                 # first sight
    assert len(g._steady(cells((0.63, 0.0)))) == 1                # again, 3 cm on
    assert len(g._steady(cells((0.3, 0.2)))) == 0                 # a new speck elsewhere


def test_every_other_frame_still_counts_and_the_first_update_passes():
    g = guard()
    assert len(g._steady(cells((0.6, 0.0)))) == 1
    g._steady(cells())
    assert len(g._steady(cells((0.6, 0.0)))) == 1


def test_off_by_default():
    g = guard(1)
    g._steady(cells())
    assert len(g._steady(cells((0.6, 0.0)))) == 1
