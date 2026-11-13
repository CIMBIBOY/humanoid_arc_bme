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
