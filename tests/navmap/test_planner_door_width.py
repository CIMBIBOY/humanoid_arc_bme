"""Door clear width with blurred wall edges: sub-cell edge location + median over scan lines, not the minimum over blurred/inflated cells."""
import numpy as np
import pytest
from humanoid_arc_bme.navmap import Scene, Planner, NavMapConfig, OBSTACLE, FLOOR
from humanoid_arc_bme.navmap.trav import TravGrid

PHASES = (0.0, 0.0125, 0.025, 0.0375)     # door centre offsets: different grid phases of the gap edges


def blur(a, sigma_cells):
    if sigma_cells <= 0:
        return a
    r = int(4 * sigma_cells) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_cells) ** 2)
    k /= k.sum()
    for ax in (0, 1):
        a = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), ax, a)
    return a


def door_map(width, sigma=0.0, phase=0.0, peak=100.0, wall_t=0.10, noisy=False, seed=0):
    """Two rooms, a door of TRUTH width `width`; the hit counts of the walls are Gaussian-blurred by `sigma` cells and the class
    re-thresholded at obs_min_hits like the real classifier would (so blur widens the obstacle band)."""
    s = Scene((0, 0, 10, 4))
    s.wall(0, 0, 10, 0.1).wall(0, 3.9, 10, 4).wall(0, 0, 0.1, 4).wall(9.9, 0, 10, 4)
    dc = 2.0 + phase
    s.wall_with_door(5.0, 0, 4, dc - width / 2, dc + width / 2, wall_t)
    g = s.rasterise()
    occ = (g.obs_n > 0).astype(float) * peak
    if noisy:
        occ = occ * np.random.default_rng(seed).uniform(0.4, 1.0, occ.shape)
    on = np.round(blur(occ, sigma)).astype(np.uint8)
    cls = g.cls.copy()
    cls[cls == OBSTACLE] = FLOOR
    cls[on >= 3] = OBSTACLE
    return TravGrid(g.origin_x, g.origin_y, g.res, cls, g.floor_z, on, g.carve_n, g.slope_deg, g.step_m, g.level_z, g.meta)


def raster_gap(width, phase):
    """the gap as the sharp raster really has it (door edges snap to cell centres: up to one cell off the nominal width)"""
    g = door_map(width, 0.0, phase)
    ix, _ = g.world_to_cell(5.0, 2.0)
    col = g.cls[:, ix]
    return float((col[10:-10] != OBSTACLE).sum()) * g.res


def plan(g, cfg=None):
    return Planner(g, cfg).plan((1.0, 1.0), (8.0, 3.0, 0.0))


@pytest.mark.parametrize("sigma", [0.0, 1.0, 2.0])
@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("width", [0.86, 0.90])
def test_wide_doors_pass_with_blurred_edges(width, phase, sigma):
    r = plan(door_map(width, sigma, phase))
    assert r.ok, (width, phase, sigma, r.reason)
    assert r.narrow and abs(r.narrow[0]["width_m"] - width) <= 0.09, r.narrow


@pytest.mark.parametrize("sigma", [0.0, 1.0, 2.0])
@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("width", [0.66, 0.70])
def test_narrow_doors_refused_even_blurred(width, phase, sigma):
    r = plan(door_map(width, sigma, phase))
    assert not r.ok and r.code == "narrow_passage", (width, phase, sigma, r.code)
    assert "0.74" in r.reason


@pytest.mark.parametrize("sigma", [0.0, 1.0, 2.0])
@pytest.mark.parametrize("width", [0.78, 0.82, 0.95])
def test_nominal_rule_boundary_above(width, sigma):
    """0.78 m and wider pass for every phase (the nominal rule is ~0.74 m)."""
    for phase in PHASES:
        assert plan(door_map(width, sigma, phase)).ok, (width, phase, sigma)


def test_sweep_monotone_pass_refuse():
    """Across 0.66-0.95 m and the phases there is one threshold: nothing below 0.74 passes, nothing from 0.78 refuses."""
    for sigma in (0.0, 1.0, 2.0):
        for w in np.arange(0.66, 0.951, 0.02):
            for phase in PHASES:
                ok = plan(door_map(w, sigma, phase)).ok
                gap = raster_gap(w, phase)
                if gap < 0.735:
                    assert not ok, (w, phase, sigma, gap)
                if gap > 0.775:
                    assert ok, (w, phase, sigma, gap)


def test_sim_like_map_090_truth_blurred_noisy_counts():
    """Like the sim map: 0.90 m truth door, ragged hit counts, 2-cell blur on both edges. The old minimum-over-cells rule read ~0.65-0.70 and
    refused it; the half-peak edge keeps the door."""
    for seed in range(3):
        g = door_map(0.90, 2.0, 0.0, noisy=True, seed=seed)
        r = plan(g)
        assert r.ok, (seed, r.reason)
        assert 0.85 <= r.narrow[0]["width_m"] <= 0.98, r.narrow
        # without the sub-cell edge rule (edge_rel = 0, every obstacle cell lethal) the same map is refused: the blur costs the door
        assert not plan(g, NavMapConfig(edge_rel=0.0)).ok


def test_width_is_median_not_minimum():
    """A one-cell nub on one door jamb (a notch in the straight part) must not change the reported width."""
    g = door_map(0.90, 0.0, 0.0)
    ix, iy0 = g.world_to_cell(5.0, 2.0)
    iy = g.world_to_cell(5.0, 2.0 + 0.45 - 0.03)[1]          # in the door gap, next to the upper jamb, mid-thickness
    g.cls[iy, ix] = OBSTACLE
    g.obs_n[iy, ix] = 100
    r = plan(g)
    assert r.ok and abs(r.narrow[0]["width_m"] - 0.90) <= 0.08, r.narrow


def test_sharp_gap_width_reported_to_subcell():
    g = door_map(0.90, 0.0, 0.0125)
    pl = Planner(g)
    w = pl._gap_width(np.array([5.0, 2.0125]), np.array([1.0, 0.0]), pl._base)[0]
    assert abs(w - raster_gap(0.90, 0.0125)) <= 0.02, w
