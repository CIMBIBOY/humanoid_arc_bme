"""Heartbeat client tracking, the deploy-restart epoch and the thread-safe truth snapshot, all without Kit."""
import threading
from types import SimpleNamespace

import numpy as np

from humanoid_arc_bme.isaac import remote
from humanoid_arc_bme.isaac.robot import SimG1
from humanoid_arc_bme.isaac.ui.server import ClientTracker


def test_client_tracker_counts_distinct_recent_clients():
    t = [0.0]
    c = ClientTracker(window_s=3.0, clock=lambda: t[0])
    assert c.seen("a") == 1 and c.seen("a") == 1
    t[0] = 1.0
    assert c.seen("b") == 2
    t[0] = 3.5                       # a is older than 3 s
    assert c.seen("b") == 1


def test_remote_epoch_read_from_state_head():
    d = remote.RemoteDeploy.__new__(remote.RemoteDeploy)
    d.last = None
    assert d.epoch == 0
    a = np.zeros(remote.HEAD + 4)
    a[18] = 2
    d.last = (a, 0.0)
    assert d.epoch == 2


def test_live_notices_a_deploy_restart_and_resets_facing():
    from humanoid_arc_bme.isaac.ui.live import LiveSim
    calls = []
    ses = SimpleNamespace(stack=SimpleNamespace(stop=lambda r: calls.append(("stop", r)), runner=SimpleNamespace(reset=lambda: calls.append("runner"))),
                          rt=SimpleNamespace(sup=SimpleNamespace(armed=True), disarm=lambda r: calls.append(("disarm", r))),
                          ctrl=SimpleNamespace(confirm_deploy_restarted=lambda: calls.append("confirm")))
    live = LiveSim.__new__(LiveSim)
    live.ses, live.sim, live.b = ses, SimpleNamespace(t=5.0), SimpleNamespace(deploy=SimpleNamespace(epoch=0))
    live._deploy_epoch, live._goal, live._waypoints, live.notice = None, {"x": 1}, [[1, 1]], None
    live._check_deploy_restart()
    assert calls == [] and live._deploy_epoch == 0
    live.b.deploy.epoch = 1
    live._check_deploy_restart()
    assert ("disarm", "deploy restarted") in calls and "confirm" in calls and live._goal is None
    assert "re-arm" in live.notice["text"].lower()
    n = len(calls)
    live._check_deploy_restart()
    assert len(calls) == n


def test_truth_from_another_thread_is_the_main_thread_snapshot():
    reads = []

    class Art:
        def get_world_poses(self):
            reads.append(threading.current_thread().name)
            return np.array([[1.0, 2.0, 0.8]]), np.array([[1.0, 0.0, 0.0, 0.0]])

    g = SimG1.__new__(SimG1)
    g.art = Art()
    first = g.truth()                      # main thread: reads and keeps the copy
    out = {}
    th = threading.Thread(target=lambda: out.update(g.truth()))
    th.start(); th.join()
    assert out["pos"] == first["pos"] and len(reads) == 1
