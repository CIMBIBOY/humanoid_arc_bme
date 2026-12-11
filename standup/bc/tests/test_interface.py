import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C
from player_core import load_traj

TRAJ = str(C.STANDUP / "scripted" / "traj" / "getup_v9.npz")


def test_gain_groups_reproduce_expert_schedule():
    tr = load_traj(TRAJ)
    m = tr["kp"] / C.KP0
    for g in range(C.NG):
        cols = m[:, C.GROUP_OF == g]
        assert np.abs(cols - cols[:, [0]]).max() < 1e-9
        assert cols.min() >= C.GAIN_LO[g] - 1e-9 and cols.max() <= C.GAIN_HI[g] + 1e-9
    assert np.allclose(tr["kd"] / C.KD0, np.sqrt(m))
    assert (C.GAIN_HI <= C.KP_MAX_MULT).all() and (np.sqrt(C.GAIN_HI) <= C.KD_MAX_MULT).all()


def test_postprocess_limits_and_gains():
    rng = np.random.default_rng(0)
    for _ in range(200):
        prev = rng.uniform(C.LO, C.HI)
        tgt, kp, kd, g = C.postprocess(rng.uniform(-10, 10, 29), rng.uniform(-5, 9, 5), prev)
        assert (tgt >= C.LO - 1e-12).all() and (tgt <= C.HI + 1e-12).all()
        assert (np.abs(tgt - prev) <= C.MAX_RATE + 1e-12).all()
        assert (kp <= 4 * C.KP0 + 1e-9).all() and (kd <= 2 * C.KD0 + 1e-9).all() and (kp >= 0).all()


def test_nonfinite_raises():
    prev = C.Q0.copy()
    for bad in (np.nan, np.inf):
        t = np.zeros(29); t[3] = bad
        with pytest.raises(FloatingPointError):
            C.postprocess(t, C.GAIN_INIT, prev)
        with pytest.raises(FloatingPointError):
            C.postprocess(prev, np.full(5, bad), prev)
        ob = C.ObsBuilder()
        q = C.Q0.copy(); q[0] = bad
        with pytest.raises(FloatingPointError):
            ob.update(q, np.zeros(29), [1, 0, 0, 0], np.zeros(3))


def test_obs_layout_and_determinism():
    def run():
        ob = C.ObsBuilder(H=3, use_phase=True)
        out = []
        for k in range(5):
            out.append(ob.update(C.Q0 + 0.01 * k, np.full(29, 0.1 * k), [1, 0, 0, 0], [0, 0, 0.1 * k], C.Q0, C.GAIN_INIT))
        return out
    a, b = run(), run()
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert a[0].shape == (C.obs_dim(3, True),) == (3 * 98 + 2,)
    o = a[4]
    fr = o[2 * 98:3 * 98]                                   # newest frame is last
    off = C.FRAME_OFF
    assert np.allclose(fr[off["q"][0]:off["q"][1]], C.Q0 + 0.04, atol=1e-6)
    assert np.allclose(fr[off["grav"][0]:off["grav"][1]], [0, 0, -1])
    assert np.allclose(fr[off["gyro"][0]:off["gyro"][1]][2], 0.4)
    assert np.allclose(o[-2:], [4 * 0.02, 0])
    # first tick: all history slots hold the first frame, prev target = measured q
    assert np.array_equal(a[0][:98], a[0][98:196])
    assert np.allclose(a[0][off["prev_tgt"][0]:off["prev_tgt"][1]], C.Q0)


def test_phase_clock_matches_player_retry():
    from player_core import Player
    tr = load_traj(TRAJ)
    assert (tr["retry_row"], tr["retry_max"], float(tr["retry_fwd_z"])) == (C.RETRY_ROW, C.RETRY_MAX, C.RETRY_FWD_Z)
    assert abs(tr["t_end"] - C.T_END) < 1e-9
    pl, clk = Player(tr), C.PhaseClock()
    pl.start(C.Q0, 0.0)
    q = C.Q0
    for i in range(1800):
        # lying on the back (pelvis x axis up): retry fires inside the window, as in the player
        quat = np.array([0.7071068, 0, -0.7071068, 0]) if i > 600 else np.array([1.0, 0, 0, 0])
        c = pl.step(i * 0.02, q, np.zeros(29), quat, np.zeros(3))
        clk.tick(C.quat_to_gravity(quat), i == 0)
        assert c["row"] == min(clk.k, tr["T"] - 1) and c["retries"] == clk.retries
    assert clk.retries == 2
