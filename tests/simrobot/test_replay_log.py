"""replay_log: the state log, its interpolation (linear / slerp), the video frame grid and the panel alignment. No Isaac."""

import math

import numpy as np
import pytest

from humanoid_arc_bme.isaac import replay_log as RL


def _q(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def test_slerp_is_uniform_in_angle_and_takes_the_shorter_arc():
    a, b = _q(0.0), _q(2.0)
    for f in (0.0, 0.25, 0.5, 1.0):
        q = RL.slerp(a, b, f)
        assert np.linalg.norm(q) == pytest.approx(1.0)
        assert 2 * math.atan2(q[3], q[0]) == pytest.approx(2.0 * f)       # nlerp would give 2 * atan(f * tan(1)) != 2 f at f = 0.25
    assert np.allclose(RL.slerp(a, -_q(0.4), 0.5), _q(0.2))                 # -q is the same rotation: the short way round


def test_interp_row_linear_slerp_hold_and_gap():
    t = np.array([0.0, 1.0, 2.0, 5.0])
    rows = np.array([[0.0, *_q(0.0), 10.0], [1.0, *_q(1.0), 20.0], [2.0, *_q(2.0), 30.0], [9.0, *_q(2.0), 40.0]])
    r = RL.interp_row(t, rows, 0.5, quat_cols=(1,), max_gap_s=2.0)
    assert r[0] == pytest.approx(0.5) and r[5] == pytest.approx(15.0)
    assert 2 * math.atan2(r[4], r[1]) == pytest.approx(0.5)
    assert np.allclose(RL.interp_row(t, rows, -3.0, (1,), 2.0), rows[0])                 # held before the first and after the last row
    assert np.allclose(RL.interp_row(t, rows, 99.0, (1,), 2.0), rows[-1])
    assert np.allclose(RL.interp_row(t, rows, 3.5, (1,), max_gap_s=2.0), rows[2])  # 2 -> 5 s is a gap: the earlier row is held, not a slide


def test_tracks_round_trip_in_blocks_and_survive_a_missing_tail(tmp_path):
    w = RL.TrackWriter(tmp_path, "robot", 9, {"quat": [3], "joints": list("abcd")}, block_rows=100)
    for k in range(250):                                                   # 2.5 full blocks
        w.append(k * 0.01, [k, 0, 0, *_q(k * 0.01), k * 2.0 * np.ones(1)[0]])
    assert w.close() == 250
    tr = RL.Track.load(tmp_path, "robot")
    assert len(tr) == 250 and tr.t[-1] == pytest.approx(2.49)
    r = tr.at(1.255)                                                        # between rows 125 and 126
    assert r[0] == pytest.approx(125.5) and r[7] == pytest.approx(251.0)
    assert 2 * math.atan2(r[6], r[3]) == pytest.approx(1.255)
    (tmp_path / "robot.000002.npy").unlink()                                 # the last block lost (a killed process): the rest is still read
    assert len(RL.Track.load(tmp_path, "robot")) == 200


def test_unsorted_chunks_are_ordered_by_time(tmp_path):
    w = RL.TrackWriter(tmp_path, "x", 2, block_rows=2)
    for t in (3.0, 4.0, 1.0, 2.0):
        w.append(t, [t * 10])
    w.close()
    assert list(RL.Track.load(tmp_path, "x").t) == [1.0, 2.0, 3.0, 4.0]


def test_frame_grid_is_exact_and_includes_the_end():
    g = RL.frame_times(2.0, 4.0, 30)
    assert len(g) == 61 and g[0] == 2.0 and g[-1] == pytest.approx(4.0)
    assert np.allclose(np.diff(g), 1 / 30)
    assert len(RL.frame_times(0.0, 0.05, 30)) == 2                          # 0 and 1/30
    assert len(RL.frame_times(0.0, 0.0, 30)) == 1


def test_panel_index_holds_the_last_frame_and_never_looks_ahead():
    idx = RL.PanelIndex([1.00, 1.10, 1.25, 1.30])
    assert idx.at(0.5) == 0                                                 # before the first stamp: the first frame
    assert idx.at(1.00) == 0 and idx.at(1.099) == 0
    assert idx.at(1.10) == 1 and idx.at(1.249) == 1                         # nearest in sim time, not after
    assert idx.at(1.25) == 2 and idx.at(9.0) == 3                           # the last one is held
    assert RL.PanelIndex([]).at(1.0) == -1
    # every video frame shows a panel stamped at or before it (except before the first stamp)
    for t in RL.frame_times(1.0, 1.4, 30):
        assert idx.t[idx.at(t)] <= t + 1e-9


def test_panel_stream_round_trip_with_stamps(tmp_path):
    pytest.importorskip("PIL")
    import shutil
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg / ffprobe not installed")
    w, h = 64, 48
    pw = RL.PanelWriter(tmp_path, w, h, fps=10)
    stamps = [0.5, 0.6, 0.8, 1.3]
    for k, s in enumerate(stamps):
        pw.put(s, np.full((h, w, 3), 40 * (k + 1), np.uint8))
    assert pw.close() == 4
    rd = RL.PanelReader(tmp_path, w, h)
    got = [int(round(rd.frame_at(t).mean() / 40)) for t in (0.4, 0.55, 0.7, 0.9, 1.0, 2.0)]   # compressed: allow rounding
    rd.close()
    assert got == [1, 1, 2, 3, 3, 4]
