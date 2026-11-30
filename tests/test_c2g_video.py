"""Pure-python tests of scripts/isaac/c2g_video.py (no Kit, no numpy)."""
import importlib.util
import math
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "scripts" / "isaac" / "c2g_video.py"
_s = importlib.util.spec_from_file_location("c2g_video", _p)
V = importlib.util.module_from_spec(_s)
_s.loader.exec_module(V)


def test_pacer_10fps():
    p = V.FramePacer(10.0)
    taken = [t for t in (i * 0.02 for i in range(251)) if p.due(t)]      # 5 s at 50 Hz
    assert 49 <= len(taken) <= 51
    assert all(b - a >= 0.099 for a, b in zip(taken, taken[1:]))


def test_pacer_gap_counts_skipped():
    p = V.FramePacer(10.0)
    assert p.due(0.0) and not p.due(0.05)
    assert p.due(1.0)                                                    # 1 s stall
    assert p.skipped >= 8
    assert not p.due(1.02)


def test_overlay_text():
    L = V.overlay_lines(12.345, (0.4, 0.0, -0.2), 0.3, 4.26, "C1_0", (5.0, 1.04))
    s = "\n".join(L)
    assert "C1_0" in s and "12.35" in s or "12.34" in s
    assert "vx=+0.40" in s and "wz=-0.20" in s and "cap=0.30" in s and "tilt=4.3" in s
    L2 = V.overlay_lines(1.0, None, None, None)
    assert "cap=none" in "\n".join(L2) and "tilt=--" in "\n".join(L2)


def _rot(q, v):
    w, x, y, z = q
    # v' = q v q^-1
    t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])]
    return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])]


def test_follow_pose_behind_and_above():
    eye, tgt = V.follow_cam_pose((5.0, 1.0, 0.8), math.pi / 2)          # facing +y
    assert abs(eye[0] - 5.0) < 1e-9 and eye[1] < 1.0 and eye[2] > 1.0
    q = V.lookat_quat_wxyz(eye, tgt)
    fwd = _rot(q, [0, 0, -1])                                            # camera looks down its -Z
    d = [tgt[i] - eye[i] for i in range(3)]
    n = math.sqrt(sum(c * c for c in d))
    assert all(abs(fwd[i] - d[i] / n) < 1e-6 for i in range(3))
    up = _rot(q, [0, 1, 0])
    assert up[2] > 0                                                      # image up is world up


def test_topdown_looks_down():
    eye, tgt = V.topdown_cam_pose((2.0, 3.0, 0.8), 0.3)
    q = V.lookat_quat_wxyz(eye, tgt)
    fwd = _rot(q, [0, 0, -1])
    assert abs(fwd[2] + 1.0) < 1e-6
    assert abs(math.sqrt(sum(c * c for c in q)) - 1.0) < 1e-9
