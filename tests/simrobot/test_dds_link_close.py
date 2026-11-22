"""DdsLink after close(): Isaac 6 can still fire physics callbacks during app.close(), so writes and reads must not raise then.
Needs cyclonedds and unitree_sdk2py (skipped without them). Loopback only, on a domain picked by dds.pick_domain()."""

import pytest

pytest.importorskip("cyclonedds")
pytest.importorskip("unitree_sdk2py")

from humanoid_arc_bme.isaac import dds  # noqa: E402
from humanoid_arc_bme.isaac.lowlevel import LowCmd, LowState, SimState  # noqa: E402


def test_writes_and_reads_after_close_do_not_raise():
    sim, ctl = dds.DdsLink("sim"), dds.DdsLink("controller")
    try:
        sim.close()
        ctl.close()
        sim.write_state(LowState(), SimState())
        ctl.write_cmd(LowCmd())
        assert sim.read_cmd() is None
        assert ctl.read_state() == (None, None)
    finally:
        sim.close()
        ctl.close()


def test_an_open_link_still_refuses_the_other_sides_topics():
    sim = dds.DdsLink("sim")
    try:
        with pytest.raises(KeyError):
            sim.write_cmd(LowCmd())            # rt/lowcmd is written by the controller side only
    finally:
        sim.close()
