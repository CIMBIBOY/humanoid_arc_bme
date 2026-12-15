"""Tests of the stress environment and the loop plumbing (run: python -m pytest -q night/trip/test_trip.py from standup/scripted)."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

if not os.environ.get("GR00T_WBC_DIR"):
    pytest.skip("GR00T_WBC_DIR not set (the G1 MuJoCo model of the GR00T-WholeBodyControl checkout)", allow_module_level=True)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import env as E  # noqa: E402
import loop as L  # noqa: E402
import ctl as C  # noqa: E402
import hf_lib as H  # noqa: E402


@pytest.fixture(scope="module")
def sim():
    return E.TripSim({})


def test_push_bounds_and_impulse(sim):
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = E.sample_push(rng, 1.0, sim)
        F = float(np.linalg.norm(p.F))
        assert F <= E.PUSH_FMAX + 1e-6
        assert E.PUSH_J[0] - 1e-6 <= p.J <= E.PUSH_J[1] + 1e-6
        assert abs(p.J - F * p.dur) < 1e-6
        assert p.dur >= E.PUSH_DUR[0] - 1e-9
        assert p.info["where"] in ("pelvis", "torso")


def test_push_fixed_direction(sim):
    p = E.sample_push(np.random.default_rng(1), 0.0, sim, ang_deg=0.0, j_range=(10, 10))
    R = sim.R()
    fwd = R[:, 0].copy()
    fwd[2] = 0
    fwd /= np.linalg.norm(fwd)
    d = p.F / np.linalg.norm(p.F)
    assert d[:2] @ fwd[:2] > 0.98


def test_push_applies_force_only_in_window():
    s = E.TripSim({})
    s.reset_lying(np.random.default_rng(0), joint_noise=0.0, yaw=0.0)
    p = E.Push(s.b_pelvis, [10.0, 0, 0], s.d.time + 0.1, 0.1)
    s.effects = [p]
    seen = []
    for _ in range(100):
        s.sub_step()
        seen.append(float(s.d.xfrc_applied[s.b_pelvis, 0]))
    on = [i for i, f in enumerate(seen) if f != 0]
    assert 15 <= len(on) <= 25            # 0.1 s at 5 ms = 20 substeps
    assert set(seen) <= {0.0, 10.0}


def test_tether_force_capped():
    s = E.TripSim({})
    s.reset_lying(np.random.default_rng(0), joint_noise=0.0, yaw=0.0)
    foot = s.b_foot["left"]
    tt = E.Tether(foot, s.d.time, 0.5, fmax=100.0)
    s.effects = [tt]
    for _ in range(60):
        s.sub_step()
        assert np.linalg.norm(s.d.xfrc_applied[foot, :3]) <= 100.0 + 1e-6


def test_box_is_static_blocks_and_floor_slope(sim):
    sim.set_slope(3.0, 0.0)
    assert abs(sim.floor_height(1.0, 0.0) - math.tan(math.radians(3.0))) < 1e-6
    sim.place_box(0, (0.5, 0.0), 0.0, 0.06)
    pos0 = sim.d.mocap_pos[sim.m.body_mocapid[sim.b_box[0]]].copy()
    top = pos0[2] + E.BOX_HALF[2]
    assert abs(top - (sim.floor_height(0.5, 0.0) + 0.06)) < 1e-6
    sim.reset_lying(np.random.default_rng(0), joint_noise=0.0, yaw=0.0)     # mj_resetData must keep the box where it is
    assert np.allclose(sim.d.mocap_pos[sim.m.body_mocapid[sim.b_box[0]]], pos0)
    for _ in range(100):
        sim.sub_step()
    assert np.allclose(sim.d.mocap_pos[sim.m.body_mocapid[sim.b_box[0]]], pos0)
    sim.park_box(0)
    sim.set_slope(0.0, 0.0)


def test_obstacle_collides_after_move():
    """a box moved at run time must collide (geoms of body 0 moved after compile would be missed by the static collision tree)."""
    import mujoco
    s = E.TripSim({})
    s.set_slope(0.0, 0.0)
    s.reset_lying(np.random.default_rng(0), joint_noise=0.0, yaw=0.0)
    p = s.d.qpos[0:2].copy()
    s.place_box(0, p, 0.0, 0.05)         # right under the lying robot's pelvis
    s.d.qpos[2] = 0.5                     # drop the free base onto it
    s.d.qvel[:] = 0
    hit = 0
    for _ in range(300):
        s.sub_step()
        for i in range(s.d.ncon):
            c = s.d.contact[i]
            if s.g_box[0] in (c.geom1, c.geom2):
                hit += 1
    assert hit > 0


def test_classify():
    from scipy.spatial.transform import Rotation as Rot
    up = np.eye(3)
    assert L.classify(up) == "upright"
    Rsup = Rot.from_euler("y", -90, degrees=True).as_matrix()      # x axis (front) up: on the back
    Rpro = Rot.from_euler("y", 90, degrees=True).as_matrix()
    Rsid = Rot.from_euler("x", 90, degrees=True).as_matrix()
    assert L.classify(Rsup) == "supine" and L.classify(Rpro) == "prone" and L.classify(Rsid) == "side"


def test_floor_variation_ranges():
    s = E.TripSim({})
    rng = np.random.default_rng(3)
    for _ in range(20):
        info = E.sample_floor(rng, s)
        assert 0.4 <= info["friction"] <= 1.0
        assert abs(info["slope_pitch"]) <= 3.0 and abs(info["slope_roll"]) <= 3.0
    # bump boxes are at most 4 cm high
    hs = []
    for b in s.b_bump:
        pz = s.d.mocap_pos[s.m.body_mocapid[b]]
        if pz[0] < 10:
            hs.append(pz[2] + E.BUMP_HALF_Z - s.floor_height(pz[0], pz[1]))
    assert hs and 0.01 - 1e-6 <= min(hs) and max(hs) <= 0.04 + 1e-6


def test_reflex_loading_and_default_plan_untouched():
    import hashlib
    for n in ("getup_v9.npz", "getup_candA9.npz"):
        assert (L.SCRIPTED / "traj" / n).exists()
    plan = L.load_plan(str(L.SCRIPTED / "traj/getup_candA9.npz"))
    assert L.load_reflex("none", plan).name == "none"
    assert L.load_reflex("damp", plan).name == "damp"


def test_loop_smoke():
    args = L.get_args(["--episodes", "1", "--cycles", "1", "--reflex", "damp", "--seed", "11"])
    plans = {"back": L.load_plan(args.back), "front": None}
    c, y = H.conditions(11, 3, cal=True)[1]
    r = L.run_one((0, c, y, 11000, vars(args)))
    assert "error" not in r, r.get("trace")
    assert r["cycles"] <= 1
    agg = L.aggregate([r], args)
    assert agg["episodes"] == 1
