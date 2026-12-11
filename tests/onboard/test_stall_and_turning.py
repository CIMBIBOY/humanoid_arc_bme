"""The stall recorder names a stalled loop once; the map ignores scans taken while the robot turns."""
from types import SimpleNamespace

import numpy as np

from humanoid_arc_bme.onboard.pipeline.interfaces import Pose
from humanoid_arc_bme.onboard.runtime.mapview import MapService, MapView
from humanoid_arc_bme.onboard.runtime.stall_trace import StallTracer


def test_a_stall_is_logged_once_with_thread_stacks():
    t, n, events = [0.0], [0], []
    tr = StallTracer(lambda: n[0], lambda name, p: events.append((name, p)), clock=lambda: t[0])
    tr.sample()
    t[0] = 0.05
    assert not tr.sample()
    t[0] = 0.12
    assert tr.sample() and not tr.sample()
    assert events[0][0] == "loop_stall" and events[0][1]["stalled_ms"] >= 80 and "threads" in events[0][1]


def test_scans_taken_while_turning_are_not_mapped():
    now = [0.0]
    yaw = [0.0]

    def estimate(_):
        h = yaw[0] / 2
        return SimpleNamespace(pose=Pose((0, 0, 0), (float(np.cos(h)), 0.0, 0.0, float(np.sin(h)))), stamp=now[0], healthy=True, variance=(0.0,))

    lidar = SimpleNamespace(latest=lambda: SimpleNamespace(points=np.array([[2.0, 0.0, 0.5]]), stamp=now[0]))
    svc = MapService(MapView(), lidar, SimpleNamespace(estimate=estimate), clock=lambda: now[0])
    svc.tick()
    assert svc.view.scans == 1
    for _ in range(3):                                   # 0.5 rad/s
        now[0] += 0.2; yaw[0] += 0.1; svc.tick()
    assert svc.view.scans == 1
    for _ in range(4):                                   # standing again
        now[0] += 0.2; svc.tick()
    assert svc.view.scans >= 2
