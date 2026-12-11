"""The navigation log records plans and tracking, and the costmap reports never-seen floor."""
import json
import math
from types import SimpleNamespace

import numpy as np

from humanoid_arc_bme.onboard.runtime.costmap2d import costmap
from humanoid_arc_bme.onboard.runtime.nav_log import NavLog, cross_track


def rows(d):
    return [json.loads(line) for line in (d / "nav.jsonl").read_text().splitlines()]


def test_plan_track_and_map_are_written(tmp_path):
    mv = SimpleNamespace(voxel=0.1, arrays=lambda: (np.zeros((3, 3), int), np.zeros(3), None))
    log = NavLog(tmp_path, mv)
    log.plan("new goal", (0.0, 0.0, 0.0), [(3.0, 0.0)], [(0.0, 0.0), (1.0, 1.0)], None, 12.0, 0)
    log.plan("blocked", (0.0, 0.0, 0.0), [(3.0, 0.0)], None, "no route", 5.0, 1)
    nav = SimpleNamespace(goal_path=[[0, 0], [2, 0]], fix=(0.0, 1.0, 0.5, 0.0), s=SimpleNamespace(follower=SimpleNamespace(state="TRACK")), partial=False)
    state = SimpleNamespace(imu=SimpleNamespace(quat=(math.cos(0.2), 0.0, 0.0, math.sin(0.2))))
    ctl = SimpleNamespace(_yaw0=0.0, yaw=0.0)
    log.track(1.0, nav, state, ctl, (0.3, 0.0, 0.0))
    log.track(1.1, nav, state, ctl, (0.3, 0.0, 0.0))                      # too soon: not written
    a, b, c = rows(tmp_path)
    assert a["route_end_to_goal_m"] == round(math.hypot(2.0, 1.0), 3) and (tmp_path / a["map"]).exists()
    assert not b["ok"] and b["error"] == "no route"
    assert c["off_route_m"] == 0.5 and c["body_minus_commanded_deg"] == round(math.degrees(0.4), 1)


def test_cross_track_and_logging_failures_stay_inside(tmp_path):
    assert cross_track([[0, 0]], 1, 1) is None
    log = NavLog(tmp_path / "missing")
    log.event("stop", {"reason": "x"})
    assert log.failed == 1


def test_costmap_reports_unknown_floor():
    idx = np.array([[i, j, 0] for i in range(10) for j in range(10)])       # 1 x 1 m of seen floor
    out = costmap(idx, np.zeros(len(idx)), 0.1, (0.5, 0.5), 0.0, radius=2.0)
    cells = set(zip(out["unknown"][0::2], out["unknown"][1::2]))
    assert out["unknown_res"] == 0.2 and (2, 2) not in cells and (7, 7) in cells
