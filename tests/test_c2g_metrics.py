"""Pure-python tests of scripts/isaac/c2g_metrics.py (cross-track against the ACTIVE plan; no Kit, no numpy)."""
import importlib.util
import math
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "scripts" / "isaac" / "c2g_metrics.py"
_s = importlib.util.spec_from_file_location("c2g_metrics", _p)
M = importlib.util.module_from_spec(_s)
_s.loader.exec_module(M)


def _trace(points, t0=0.0, dt=0.5):
    return [[t0 + i * dt, x, y, 0.0] for i, (x, y) in enumerate(points)]


def test_seg_and_polyline_distance():
    assert M.seg_dist((1.0, 1.0), (0.0, 0.0), (2.0, 0.0)) == 1.0
    assert math.isclose(M.seg_dist((3.0, 0.0), (0.0, 0.0), (2.0, 0.0)), 1.0)           # beyond the end: distance to the end point
    assert M.path_dist((0.0, 1.0), [(0.0, 0.0)]) is None and M.path_dist((0.0, 1.0), []) is None


def test_single_plan_matches_the_old_number():
    plan = [{"sim_t": 0.0, "path": [[0.0, 0.0], [4.0, 0.0]]}]
    tr = _trace([(0.0, 0.0), (1.0, 0.2), (2.0, 0.5), (3.0, 0.1)])
    ct = M.cross_track(tr, plan)
    assert ct["max_active"] == ct["max_vs_plan0"] == ct["max_vs_last"] == 0.5 and ct["n_plans"] == 1


def test_n3_2_case_start_pose_is_not_measured_against_a_replan_that_did_not_exist_yet():
    # plan 0 along y = 0.79 from the start (4.99, 0.79); the robot drifts ~0.5 m off it, then a replan starts at (5.87, 2.11) and goes on
    plan0 = {"sim_t": 0.0, "path": [[4.99, 0.79], [7.0, 0.79], [7.0, 3.3]]}
    replan = {"sim_t": 10.0, "path": [[5.87, 2.11], [7.0, 3.3]]}
    pts = [(4.99, 0.79), (5.4, 0.9), (5.9, 1.3)]                      # t 0, 0.5, 1.0 ... all well before the replan; the last one 0.5 m off plan 0
    tr = _trace(pts) + [[10.5, 5.9, 2.15, 0.0], [11.0, 6.3, 2.5, 0.0]]
    ct = M.cross_track(tr, [plan0, replan])
    assert ct["max_vs_last"] > 1.0                                    # the old number: the start pose is > 1 m from the replan polyline
    assert ct["max_vs_plan0"] > 0.4                                   # ... but plan 0 is what the robot followed at the start
    assert ct["max_active"] < 0.55, ct                                # active plan: 0.5 m drift off plan 0, ~0 on the replan
    assert ct["per_plan"][1] < 0.2 and ct["per_plan"][0] > 0.4


def test_plan_switch_boundary_and_order():
    a = {"sim_t": 0.0, "path": [[0.0, 0.0], [10.0, 0.0]]}
    b = {"sim_t": 5.0, "path": [[0.0, 3.0], [10.0, 3.0]]}
    assert M.active_index([a, b], 4.9) == 0 and M.active_index([a, b], 5.0) == 1 and M.active_index([a, b], -1.0) == 0
    tr = [[1.0, 2.0, 0.0], [4.0, 5.0, 0.2], [6.0, 5.0, 3.1], [9.0, 8.0, 2.9]]
    ct = M.cross_track(tr, [a, b])
    assert ct["max_active"] == 0.2 and ct["per_plan"] == [0.2, 0.1]
    assert ct["max_vs_plan0"] == 3.1 and ct["max_vs_last"] == 3.0


def test_degenerate_inputs():
    assert M.cross_track([], [{"sim_t": 0.0, "path": [[0, 0], [1, 0]]}])["max_active"] is None
    assert M.cross_track(_trace([(0, 0)]), [])["max_active"] is None
    assert M.cross_track(_trace([(0, 0)]), [{"sim_t": 0.0, "path": [[0, 0]]}])["max_active"] is None     # one-point plan: nothing to measure
