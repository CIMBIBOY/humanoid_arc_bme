"""The runtime takes its heading reference from what the deploy prints (2026-12-16: 31 deg apart, no turn to the right, fault)."""
import math
import os

from humanoid_arc_bme.onboard.runtime.deploy_heading import ConsoleHeading
from humanoid_arc_bme.onboard.runtime.groot_controller import FakeTransport, GrootPlannerController

RESET = "Reset heading state to 0.717016, 0.0206825, 0.0315544, -0.696035\nReset delta heading to 0\n"


def test_reads_reset_and_delta_and_ignores_an_older_log(tmp_path):
    log = tmp_path / "sonic_console_20261216_200551.txt"
    log.write_text("Init Done\n" + RESET)
    os.utime(log, (1000.0, 1000.0))
    r = ConsoleHeading(tmp_path)
    assert r.poll(2000.0) is None and r.poll(None) is None          # written before this deploy started
    assert math.degrees(r.poll(500.0)) == -88.3 or abs(math.degrees(r.poll(500.0)) + 88.3) < 0.2
    with open(log, "a") as fh:
        fh.write("Delta heading left: 0.1 rad\nReset heading st")     # the half line waits
    assert abs(math.degrees(r.poll(500.0)) + 88.3 - math.degrees(0.1)) < 0.2
    with open(log, "a") as fh:
        fh.write("ate to 1, 0, 0, 0\n")
    assert r.poll(500.0) == 0.0


def test_a_different_reference_is_corrected_and_logged(tmp_path):
    g = GrootPlannerController(FakeTransport(), enabled=True, threaded=False, facing_state_path=str(tmp_path / "facing.json"))
    g._yaw0, g._deploy_id = math.radians(-119.4), (1, 2)
    assert g.set_deploy_heading(math.radians(-88.3), (9, 9)) is None            # another deploy's: not ours to change
    got = g.set_deploy_heading(math.radians(-88.3), (1, 2))
    assert got["state"] == "corrected" and abs(got["diff_deg"] - 31.1) < 0.2
    assert g.set_deploy_heading(math.radians(-88.3), (1, 2))["state"] == "match"
    assert g.set_deploy_heading(None, (1, 2))["state"] == "unavailable"
