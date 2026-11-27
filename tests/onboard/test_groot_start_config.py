"""robot_runtime.yaml groot.start_control reaches the GR00T planner controller (on: with zmq_manager only the ARM command starts the policy)."""

from pathlib import Path

import yaml

from humanoid_arc_bme.onboard.runtime.cli import build_operator
from test_web import Args

ROOT = Path(__file__).resolve().parents[2]


def test_default_config_starts_the_control_loop_on_arm(tmp_path):
    cfg = yaml.safe_load((ROOT / "config" / "robot_runtime.yaml").read_text())
    assert cfg["groot"]["start_control"] is True and cfg["groot"]["endpoint"].startswith("tcp://127.0.0.1:")
    a = Args(tmp_path)
    a.groot = True
    rt, app, _ = build_operator(a)
    try:
        assert rt._factories["groot"]().start_control is True
    finally:
        rt.close()


def test_start_control_true_is_passed_through(tmp_path):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    for f in (ROOT / "config").glob("*.yaml"):
        (cfg_dir / f.name).write_text(f.read_text())
    rc = yaml.safe_load((cfg_dir / "robot_runtime.yaml").read_text())
    rc["groot"]["start_control"] = True
    (cfg_dir / "robot_runtime.yaml").write_text(yaml.safe_dump(rc))
    a = Args(tmp_path)
    a.groot, a.config_dir = True, str(cfg_dir)
    rt, app, _ = build_operator(a)
    try:
        assert rt._factories["groot"]().start_control is True
    finally:
        rt.close()


def test_groot_flag_makes_groot_the_default_controller_and_vendor_stays_the_default_otherwise(tmp_path):
    a = Args(tmp_path)
    a.groot = True
    rt, _, _ = build_operator(a)
    try:
        assert rt.controller_name == "groot"
    finally:
        rt.close()
    rt, _, _ = build_operator(Args(tmp_path))          # no --groot: unchanged behaviour
    try:
        assert rt.controller_name != "groot"
    finally:
        rt.close()


def test_below_min_walk_speed_is_idle_and_above_is_sent_as_is():
    import struct

    from humanoid_arc_bme.onboard.runtime.groot_controller import FakeTransport, GrootPlannerController

    def mode_and_speed(cmd):
        c = GrootPlannerController(FakeTransport(), enabled=True, walk_mode=1, min_walk_speed=0.3, threaded=False)
        c._cmd = cmd
        msg = c._planner_msg()
        return msg
    low, high = mode_and_speed((0.2, 0.0, 0.0)), mode_and_speed((0.5, 0.0, 0.0))
    assert low != high and len(low) == len(high)       # idle message vs a walking message
    assert (0.5).hex() != "" and struct.pack("<f", 0.5) in high and struct.pack("<f", 0.3) not in high
    assert struct.pack("<i", 0) in low and struct.pack("<i", 1) in high   # planner mode idle vs slow walk


def test_never_pure_sideways_and_at_most_diagonal():
    import struct

    from humanoid_arc_bme.onboard.runtime.groot_controller import FakeTransport, GrootPlannerController

    def msg(cmd):
        c = GrootPlannerController(FakeTransport(), enabled=True, walk_mode=1, min_walk_speed=0.3, threaded=False)
        c._cmd = cmd
        return c._planner_msg()
    idle = msg((0.0, 0.0, 0.0))
    assert msg((0.0, 0.6, 0.0)) == idle and msg((0.0, -0.6, 0.0)) == idle      # sideways alone: no motion
    assert msg((-0.1, 0.6, 0.0)) == idle                                       # not with reverse either
    assert msg((0.5, 0.0, 0.0)) != idle                                        # forward walks
    assert msg((0.5, 0.5, 0.0)) == msg((0.5, 5.0, 0.0))                       # sideways is capped at the diagonal
    assert msg((0.5, 0.5, 0.0)) != msg((0.5, -0.5, 0.0))                      # left and right diagonals differ


def test_step_info_reports_the_planner_message_and_the_start_command():
    from humanoid_arc_bme.onboard.runtime.groot_controller import FakeTransport, GrootPlannerController

    c = GrootPlannerController(FakeTransport(), enabled=True, walk_mode=1, min_walk_speed=0.3, start_control=True, threaded=False)
    c.on_arm(0.0, None)
    assert c.last_command == {"start": True, "stop": False, "planner": True}
    info = c.step(0.1, 0.02, None, (0.4, 0.0, 0.0))
    assert info["planner"]["mode"] == 1 and info["planner"]["speed"] == 0.4 and info["command_msg"]["start"] is True
