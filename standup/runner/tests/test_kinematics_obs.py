import math
import os
from pathlib import Path

import numpy as np
import pytest

import getup_runner as g
from getup_helpers import PRONE, SUPINE, UPRIGHT, quat_pitch

MJCF = Path(os.environ.get("GR00T_WBC_DIR", "/nonexistent")) / "gear_sonic_deploy" / "g1" / "g1_29dof.xml"   # GR00T-WholeBodyControl checkout


def test_height_zero_pose_matches_model_spawn_height():
    h, feet = g.estimate_height(np.zeros(29), UPRIGHT)
    assert abs(h - 0.793) < 0.005 and feet < 1e-9  # g1_29dof.xml spawns the pelvis at 0.793 with all joints at 0


def test_height_default_pose_and_squat():
    h_def, _ = g.estimate_height(g.SONIC_DEFAULT, UPRIGHT)
    assert 0.74 < h_def < 0.77
    q = g.SONIC_DEFAULT.copy()
    q[[0, 6]], q[[3, 9]], q[[4, 10]] = -1.0, 2.0, -0.8   # deep squat
    h_sq, _ = g.estimate_height(q, UPRIGHT)
    assert h_sq < h_def - 0.2


def test_height_invariant_to_yaw_and_lying_is_low():
    a = math.radians(70)
    yaw = np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)])
    assert abs(g.estimate_height(g.SONIC_DEFAULT, yaw)[0] - g.estimate_height(g.SONIC_DEFAULT, UPRIGHT)[0]) < 1e-9
    assert g.estimate_height(np.zeros(29), SUPINE)[0] < 0.15


def test_one_foot_lifted_shows_in_feet_diff():
    q = g.SONIC_DEFAULT.copy()
    q[0], q[3] = -0.8, 1.4  # left knee up
    _, feet = g.estimate_height(q, UPRIGHT)
    assert feet > 0.05


def test_tilt_and_gravity():
    assert g.tilt_deg(UPRIGHT) == pytest.approx(0.0, abs=1e-6)
    assert g.tilt_deg(SUPINE) == pytest.approx(90.0, abs=1e-6)
    assert g.tilt_deg(quat_pitch(25)) == pytest.approx(25.0, abs=1e-6)
    np.testing.assert_allclose(g.projected_gravity(UPRIGHT), [0, 0, -1], atol=1e-12)
    assert g.projected_gravity(SUPINE)[0] == pytest.approx(-1.0)   # face up
    assert g.projected_gravity(PRONE)[0] == pytest.approx(1.0)     # face down


@pytest.mark.skipif(not MJCF.exists(), reason="SONIC model not present")
def test_leg_chain_matches_mjcf():
    import xml.etree.ElementTree as ET
    root = ET.parse(MJCF).getroot()
    bodies = {b.get("name"): b for b in root.iter("body")}
    for side in ("left", "right"):
        names = [f"{side}_{n}_link" for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        for (pos, quat, axis), n in zip(g._LEG[side], names):
            b = bodies[n]
            np.testing.assert_allclose(pos, [float(x) for x in b.get("pos").split()], atol=1e-9)
            if quat is None:
                assert b.get("quat") is None
            else:
                np.testing.assert_allclose(quat, [float(x) for x in b.get("quat").split()], atol=1e-9)
            np.testing.assert_allclose(axis, [float(x) for x in b.find("joint").get("axis").split()])
        spheres = [g_ for g_ in bodies[names[-1]].findall("geom") if g_.get("size") == "0.005"]
        got = sorted(tuple(float(x) for x in s.get("pos").split()) for s in spheres)
        assert got == sorted(map(tuple, g._SOLE))
    for j in root.iter("joint"):  # ranges and efforts of the runner's table
        n = j.get("name")
        if n in g.JIDX and j.get("range"):
            i = g.JIDX[n]
            np.testing.assert_allclose(g.JOINT_RANGE[i], [float(x) for x in j.get("range").split()], atol=1e-6)
            assert g.EFFORT[i] == float(j.get("actuatorfrcrange").split()[1])


def test_obs_history_orders(lay):
    s = g.Sample(t=0, q=g.SONIC_DEFAULT + 0.1, dq=np.full(29, 2.0), tau=np.zeros(29), quat=UPRIGHT, gyro=np.array([1.0, 2, 3]),
                 acc=np.zeros(3))
    ob = g.ObsBuilder(lay)
    o1 = ob.build(s, np.full(29, 0.5))
    assert o1.shape == (lay.obs_dim(),) and o1.dtype == np.float32
    # term-major: [ang_vel x5][gravity x5][qrel x5][dq x5][act x5]; history filled with the first frame
    np.testing.assert_allclose(o1[:15], np.tile([0.25, 0.5, 0.75], 5))
    np.testing.assert_allclose(o1[15:30], np.tile([0, 0, -1], 5), atol=1e-7)
    np.testing.assert_allclose(o1[30:30 + 145], 0.1, atol=1e-6)
    np.testing.assert_allclose(o1[175:175 + 145], 0.1, atol=1e-7)       # 2.0 * 0.05
    np.testing.assert_allclose(o1[320:], 0.5)
    s2 = g.Sample(t=0.02, q=s.q, dq=s.dq, tau=s.tau, quat=UPRIGHT, gyro=np.array([4.0, 4, 4]), acc=np.zeros(3))
    o2 = ob.build(s2, np.full(29, 0.5))
    np.testing.assert_allclose(o2[:15], np.r_[np.tile([0.25, 0.5, 0.75], 4), [1, 1, 1]])  # newest last
    lay.history_order = "frame_major"
    ob = g.ObsBuilder(lay)
    o = ob.build(s, np.zeros(29))
    frame = 3 + 3 + 29 * 3
    np.testing.assert_allclose(o[:3], [0.25, 0.5, 0.75])
    np.testing.assert_allclose(o[frame:frame + 3], [0.25, 0.5, 0.75])


def test_remote_buttons():
    raw = [0] * 40
    raw[2], raw[3] = 1 << 5, 1 << 1   # L2 (bit 5) and B (bit 9)
    b = g.buttons_from_remote(raw)
    assert b & g.BTN_L2 and b & g.BTN_B
