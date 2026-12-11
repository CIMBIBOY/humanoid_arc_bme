"""ARM uses the deploy scan done before the lock, and scans again when there is none or it is old."""
from humanoid_arc_bme.onboard.runtime import groot_controller as G


def test_prescan_is_used_once_and_expires():
    t, calls = [0.0], []
    c = G.GrootPlannerController(G.FakeTransport(), enabled=True, threaded=False, clock=lambda: t[0],
                                 deploy_identity=lambda: calls.append(1) or (5, 100))
    c.prepare_arm()
    assert c._current_deploy() == (5, 100) and len(calls) == 1      # no second scan under the lock
    assert c._current_deploy() == (5, 100) and len(calls) == 2      # used once only
    c.prepare_arm()
    t[0] = 10.0
    assert c._current_deploy() == (5, 100) and len(calls) == 4      # too old: scanned again
