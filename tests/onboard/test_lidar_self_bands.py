"""Sim click-to-go 2026-11-28: the lidar sees SONIC's own hanging hands. Side-band self-hit mask (nav/self_bands.py) for the runner's
lidar path (on in autonomy.yaml) and the guard process (OFF by default on the teleop path), never the centre line; plus the floor-fit
hysteresis and the SONIC pelvis height that caused the ground_not_ok flapping."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from _depth_render import CFG, Box, noisy, render
from _lidar_render import LidarSpec, scan
from humanoid_arc_bme.onboard.nav.guard_process import Corridor, corridor_distances
from humanoid_arc_bme.onboard.nav.self_bands import HAND_BANDS, band_keep, parse_bands
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame
from humanoid_arc_bme.onboard.pipeline.perception.lidar import LidarFrame
from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner, RunnerConfig
from test_pipeline_lidar import _tick

SP = LidarSpec(pitch_deg=70.0)
# the Isaac hand hits, moved just beyond the teleop guard's 0.4 m min_range so both paths are exercised (worst case for the real robot)
HANDS = [Box(0.42, 0.50, 0.15, 0.30, 0.95, z0=0.60), Box(0.42, 0.50, -0.30, -0.15, 0.95, z0=0.60)]
SIM_HANDS = [Box(0.30, 0.38, 0.14, 0.27, 0.95, z0=0.60), Box(0.30, 0.38, -0.27, -0.14, 0.95, z0=0.60)]   # where Isaac saw them


def _pts(boxes, seed=0):
    """A lidar scan of the floor + floor-standing boxes, plus FLOATING boxes (z0 > 0: the hands; the lidar renderer has no z0) as
    surface samples."""
    stand = [b for b in boxes if b.z0 <= 0.0]
    pts = [scan(SP, stand, seed=seed)]
    rng = np.random.default_rng(seed)
    for b in boxes:
        if b.z0 > 0.0:
            n = 120
            pts.append(np.column_stack([rng.uniform(b.x0, b.x1, n), rng.uniform(b.y0, b.y1, n), rng.uniform(b.z0, b.z1, n)]))
    return np.vstack(pts)


def test_bands_never_mask_the_centre_line():
    for bad in ([[0.0, 0.55, 0.0, 0.35, 0.45, 1.4]], [[0.0, 0.55, 0.05, 0.35, 0.45, 1.4]], [[0.0, 0.9, 0.12, 0.35, 0.45, 1.4]],
                [[0.0, 0.55, 0.12, 0.35, 0.05, 1.4]], [[0.0, 0.55, 0.12]]):
        with pytest.raises(ValueError):
            parse_bands(bad)
    with pytest.raises(ValueError):
        PipelineRunner(RunnerConfig(lidar_self_bands=((0.0, 0.55, 0.0, 0.35, 0.45, 1.4),)))
    assert parse_bands([[0.0, 0.55, 0.12, 0.35, 0.45, 1.40]]) == HAND_BANDS
    p = np.array([[0.4, 0.0, 0.8], [0.4, 0.2, 0.8], [0.4, -0.2, 0.8], [0.4, 0.2, 0.3], [0.7, 0.2, 0.8], [0.4, 0.4, 0.8]])
    assert band_keep(p, HAND_BANDS).tolist() == [True, False, False, True, True, True]


def test_guard_hand_points_masked_centre_box_and_wall_still_block():
    c0, cb = Corridor(), Corridor(self_bands=HAND_BANDS)
    for s in range(3):
        raw = corridor_distances(_pts(HANDS, s), c0)[(1, 0)]
        assert 0.4 <= raw <= 0.55                                            # without the mask the hands read ~0.42-0.5 m: cap < dead band
        det = {}
        assert corridor_distances(_pts(HANDS, s), cb, detail=det)[(1, 0)] == math.inf and det["masked"] > 0
        box = [Box(0.50, 0.60, -0.10, 0.10, 0.80)]                           # a box on the centre line at 0.5 m
        d = corridor_distances(_pts(HANDS + box, s), cb)[(1, 0)]
        assert d == pytest.approx(0.5, abs=0.06)
        wall = [Box(0.50, 0.55, -1.0, 1.0, 1.6)]
        assert corridor_distances(_pts(HANDS + wall, s), cb)[(1, 0)] == pytest.approx(0.5, abs=0.06)


def test_trade_off_a_leg_beside_the_path_is_masked_inside_the_band_and_seen_beyond_it():
    cb = Corridor(self_bands=HAND_BANDS)
    leg_in = [Box(0.48, 0.56, 0.26, 0.34, 0.95)]                             # a person's leg, lateral 0.3, 0.5 m ahead
    leg_out = [Box(0.62, 0.70, 0.26, 0.34, 0.95)]                            # the same leg at 0.62 m
    seen_in = [corridor_distances(_pts(leg_in, s), cb)[(1, 0)] for s in range(3)]
    seen_out = [corridor_distances(_pts(leg_out, s), cb)[(1, 0)] for s in range(3)]
    assert all(math.isfinite(d) and d < 0.75 for d in seen_out)            # seen as soon as it is beyond 0.55 m (the memory keeps it)
    # inside the band only its part BELOW 0.45 m is seen: this lidar model (1.2 m, 70 deg) sees it, so the leg still blocks; the real
    # head lidar is blind below ~0.55 m at 0.5 m ahead, so THERE the leg would be hidden while inside the band (documented trade-off)
    assert all(math.isfinite(d) and d < 0.55 for d in seen_in), seen_in
    floating = [Box(0.45, 0.53, 0.26, 0.34, 1.0, z0=0.6)]                    # something at hand height beside the path (a table corner)
    assert all(corridor_distances(_pts(floating, s), cb)[(1, 0)] == math.inf for s in range(3))   # masked: the trade-off


def test_guard_status_shows_the_nearest_reading_point_and_side():
    det = {}
    corridor_distances(_pts(HANDS), Corridor(), headings_deg=(0,), detail=det)
    x, y, z = det["near"]
    assert 0.4 <= x <= 0.55 and 0.12 <= abs(y) <= 0.35 and 0.55 <= z <= 1.0    # a self-hit is visible as such in the status


def _runner_lidar(boxes, bands, n=5):
    cfg = dataclasses.replace(RunnerConfig(), lidar_self_bands=bands)
    r = PipelineRunner(cfg)
    for i in range(n):
        t = i * 0.1
        r.tick(_tick(t, noisy(render(CFG, []), i), LidarFrame(t, _pts(boxes, seed=i))))
    return r._parts["lidar"]


def test_runner_lidar_path_masks_the_sim_hand_hits_but_not_a_centre_box():
    assert _runner_lidar(SIM_HANDS, ()) not in (None, "inf")                # the Isaac case: a near lidar reading from the hands
    assert _runner_lidar(SIM_HANDS, HAND_BANDS) == "inf"
    d = _runner_lidar(SIM_HANDS + [Box(0.50, 0.60, -0.10, 0.10, 0.80)], HAND_BANDS)
    assert d not in (None, "inf") and d == pytest.approx(0.5, abs=0.08)


def test_shipped_defaults():
    from humanoid_arc_bme.onboard.paths import CONFIG_DIR
    from humanoid_arc_bme.onboard.runtime.autonomy_main import load_config
    assert Corridor().self_bands == ()                                       # teleop guard: OFF (see docs: Monday step 1 decides)
    cfg = load_config(CONFIG_DIR / "autonomy.yaml")
    assert parse_bands(cfg["runner"]["lidar_self_bands"]) == HAND_BANDS       # runner / autonomy path: on
    assert cfg["runner"]["ground_fail_ticks"] == 3 and cfg["runner"]["ground_recover_ticks"] == 3
    assert RunnerConfig().ground_fail_ticks == 1 and RunnerConfig().lidar_self_bands == ()   # class defaults: the old behaviour


# ------------------------------------------------------------------------------------------------------------------- ground gate
def _ground_run(z_off, fail, recover, n=60, seed=0, jitter_deg=1.0):
    from test_r22_nav import DK, DM, DOWN
    from test_pipeline_runner import tick_in
    from humanoid_arc_bme.onboard.stack import default_runner_config
    rng = np.random.default_rng(seed)
    r = PipelineRunner(dataclasses.replace(default_runner_config(), ground_fail_ticks=fail, ground_recover_ticks=recover))
    bad = flips = 0
    prev = None
    for i in range(n):
        t = i * 0.1
        fd = DepthFrame(t, noisy(render(DOWN, [], pitch_j=math.radians(rng.normal(0, jitter_deg)), z_off=z_off), i), DK, DM)
        b = "ground_not_ok" in r.tick(tick_in(t, None, cmd=(0.0, 0.0, 0.0), down=fd)).safety.reasons
        bad += b
        flips += prev is not None and b != prev
        prev = b
    return bad, flips


def test_a_pelvis_height_068_low_in_the_config_makes_the_floor_fit_fail_or_flap():
    assert _ground_run(0.0, 1, 1) == (0, 0)                                 # right height: never
    bad, flips = _ground_run(0.06, 1, 1)                                     # marginal: flaps like the sim (old gate)
    assert bad > 0 and flips > 0
    assert _ground_run(0.068, 1, 1)[0] == 60                                 # the sim's 0.72 vs SONIC 0.788: fails closed always


def test_ground_hysteresis_reduces_flapping_without_relaxing_the_fit():
    old = _ground_run(0.06, 1, 1)
    new = _ground_run(0.06, 3, 3)
    assert new[1] <= old[1]
    assert _ground_run(0.068, 3, 3)[0] >= 58                                 # a real failure still fails closed (after 2 ticks of grace)
    assert _ground_run(0.0, 3, 3) == (0, 0)


def test_grace_tick_uses_the_last_good_distance_shrunk_and_never_grows():
    r = PipelineRunner(dataclasses.replace(RunnerConfig(), ground_fail_ticks=3))
    r._g_last = (1.0, 0.0)
    ok, d = r._ground_gate(False, 0.1)
    assert ok and d == pytest.approx(1.0 - 0.05)
    ok, d = r._ground_gate(False, 0.2)
    assert ok and d == pytest.approx(0.9)
    ok, d = r._ground_gate(False, 0.3)
    assert not ok and d is None                                              # third bad fit: fail closed
    assert r._ground_gate(True, 0.4)[0] is True                          # recover_ticks 1 (class default): back at the first good fit
    r2 = PipelineRunner(dataclasses.replace(RunnerConfig(), ground_fail_ticks=3, ground_recover_ticks=3))
    r2._g_last = (1.0, 0.0)
    for t in (0.1, 0.2, 0.3):
        r2._ground_gate(False, t)
    assert [r2._ground_gate(True, 0.4 + 0.1 * k)[0] for k in range(3)] == [False, False, True]   # 3 good fits to recover


def test_sim_sonic_pelvis_height_is_available():
    from humanoid_arc_bme.onboard.sensors.mounts import load_mounts
    m = load_mounts()
    assert m.pelvis_height("sim_sonic") == pytest.approx(0.788) and m.pelvis_height("sim") == pytest.approx(0.72)
    o = m.autonomy_overrides("sim_sonic")
    assert o["pelvis_height_m"] == pytest.approx(0.788) and o["lidar"]["mounts_where"] == "sim"
    assert o["camera"]["mount_torso_xyz"] == m.autonomy_overrides("sim")["camera"]["mount_torso_xyz"]
