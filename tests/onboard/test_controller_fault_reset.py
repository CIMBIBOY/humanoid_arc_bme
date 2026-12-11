"""One late control tick latches the GR00T controller's fault; Reset STOP (disarmed) must clear it, or arming stays refused until a restart."""
from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController


class Tx:
    def __init__(self):
        self.sent = []

    def send(self, m):
        self.sent.append(m)


def test_stall_fault_latches_until_cleared_and_never_clears_while_streaming():
    c = GrootPlannerController(Tx(), enabled=True, select_planner=False, threaded=False, clock=lambda: 0.0)
    c._streaming, c._last_step = True, 0.0
    assert c.clear_fault() is None and c._streaming
    c.pump(1.0)                               # 1 s without a step
    assert not c.ready()[0] and "silent" in c.fault()
    assert "silent" in c.clear_fault()
    assert c.fault() is None and c.ready()[0] and not c._streaming
