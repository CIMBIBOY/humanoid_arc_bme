"""deploy/robot_patches/robot_selftest.py against the real web server + supervisor (fake robot IO): the deadman phase must PASS."""
import importlib.util
import json
from pathlib import Path

from test_web import TOKEN, server, wait_green  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("robot_selftest", ROOT / "deploy" / "robot_patches" / "robot_selftest.py")
ST = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ST)


def test_phase_a_reads_and_phase_b_passes_the_deadman(server, tmp_path):
    rt, app, base = server
    wait_green(base)
    rt.sup.deadman_action = "inhibit"
    rt.sup.inhibit_max_s = 2.0
    R, rep = ST.Robot(base, TOKEN), ST.Report()
    assert ST.phase_a(R, rep, str(tmp_path), loop_s=1.5, n_guard=2)
    ST.phase_b(R, rep, gap_s=0.5, long_gap_s=6.0)
    text = "\n".join(rep.lines)
    assert "B3.gap_inhibits" in text and "B6.long_gap_disarms" in text
    bad = [line for line in rep.lines if line.startswith("FAIL") and line.split()[1].split(".")[0] not in ("A3", "A0")]   # the fake robot has no lidar guard
    assert not bad, "\n".join(rep.lines)
    assert rt.sup.state == "disarmed"
    assert TOKEN not in json.dumps(rep.lines)


def test_phase_c_refuses_big_numbers(server):
    rt, app, base = server
    rep = ST.Report()
    assert ST.phase_c(ST.Robot(base, TOKEN), rep, walk_s=30.0, speed=0.25) is False
    assert any("refusing" in line for line in rep.lines)
