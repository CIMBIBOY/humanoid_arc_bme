"""Door preflight and the offline dry run (onboard/skills/door_dryrun.py): nothing is sent, every command is logged and checked."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
from humanoid_arc_bme.onboard.skills import door_dryrun as DR
from humanoid_arc_bme.onboard.skills.door import DoorSkillConfig, load_door_skill_config
from humanoid_arc_bme.onboard.skills.door_task import load_door_task

S1 = load_limits(DEFAULT_LIMITS)
FAST = dataclasses.replace(S1, base_vel_max=(0.5, 0.5, 0.5))
HANDLE = DR.handle_from_json({"center": [0.952, 2.39, 1.0], "axis": [0, 0, 1], "normal": [0, -1, 0], "standoff_m": 0.04, "length_m": 0.128})
POSE = (0.95, 1.55, math.pi / 2)
TASK = load_door_task(CONFIG_DIR / "door_task.yaml")            # the shipped example: a pull door matching HANDLE


def by_name(checks):
    return {c.name: c for c in checks}


def test_preflight_reports_the_real_blockers_with_the_shipped_files():
    cfg = load_door_skill_config(CONFIG_DIR / "door_skill.yaml")
    c = by_name(DR.door_preflight(TASK, cfg, S1, HANDLE, POSE))
    assert c["base_vs_min_walk"].status == "fail" and c["base_vs_min_walk"].required
    assert c["pull_reverse"].status == "fail"
    assert c["plan"].status == "fail"
    assert c["battery"].status == "unknown" and not c["battery"].required
    assert c["handle"].status == "ok" and c["hinge"].status == "ok"
    assert c["monotonic_clock"].status == "ok"


def test_preflight_handle_sanity():
    cfg = DoorSkillConfig(allow_reverse=True)
    bad = DR.handle_from_json({"center": [0.952, 2.39, 1.25], "normal": [0, -1, 0]})
    assert by_name(DR.door_preflight(TASK, cfg, FAST, bad, POSE, plan=False))["handle"].status == "fail"
    away = DR.handle_from_json({"center": [0.952, 2.39, 1.0], "normal": [0, 1, 0]})
    assert "normal points away" in by_name(DR.door_preflight(TASK, cfg, FAST, away, POSE, plan=False))["handle"].detail
    lever = DR.handle_from_json({"center": [0.952, 2.39, 1.0], "normal": [0, -1, 0], "orientation": "horizontal"})
    assert by_name(DR.door_preflight(TASK, cfg, FAST, lever, POSE, plan=False))["handle"].status == "fail"
    c = by_name(DR.door_preflight(TASK, cfg, FAST, None, POSE, plan=False))
    assert c["handle"].status == "fail"
    c = by_name(DR.door_preflight(TASK, cfg, FAST, HANDLE, POSE, joints={"waist_yaw_joint": 0.0}, plan=False))
    assert c["joint_feedback"].status == "fail"


def test_preflight_passes_with_a_door_profile():
    cfg = DoorSkillConfig(allow_reverse=True)
    checks = DR.door_preflight(TASK, cfg, FAST, HANDLE, POSE)
    failed = [c.name for c in checks if c.required and c.status != "ok"]
    assert failed == [], [c.to_dict() for c in checks]
    assert "stance" in by_name(checks)["plan"].detail


@pytest.mark.parametrize("stage", ["full", "touch", "reach_free_air"])
def test_dry_run_logs_every_command(tmp_path, stage):
    cfg = DoorSkillConfig(allow_reverse=True, stage=stage, plan_candidates_per_tick=200, plan_in_thread=False, plan_budget_s=10.0)
    out = tmp_path / "dry.jsonl"
    res = DR.dry_run(TASK, cfg, FAST, HANDLE, POSE, out_path=out)
    assert res["status"] == "succeeded", res["reason"]
    assert res["n_violations"] == 0, res["violations"]
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(lines) == res["commands"] > 100
    assert all(set(x) >= {"t", "phase", "base", "arm", "violations"} for x in lines)
    if stage == "reach_free_air":
        assert all(x["base"][:2] == [0.0, 0.0] for x in lines)
    if stage == "full":
        assert res["standin_door_deg"] >= TASK.open_target_deg - 1


def test_cli_preflight_only_exit_codes(tmp_path, capsys):
    h = tmp_path / "h.json"
    h.write_text(json.dumps({"center": [0.952, 2.39, 1.0], "normal": [0, -1, 0]}))
    rc = DR.main(["--handle", str(h), "--pose", "0.95,1.55,1.5708", "--preflight-only", "--out", str(tmp_path / "x.jsonl")])
    assert rc == 1                                                  # shipped S1 limits: below SONIC's min walk
    assert "base_vs_min_walk" in capsys.readouterr().out


def test_check_step_flags_violations():
    from humanoid_arc_bme.onboard.skills.door import DoorStep

    assert DR.check_step(DoorStep((0.1, 0.0, 0.0), None, "walk", "running"), FAST, 0.3)
    assert DR.check_step(DoorStep((0.6, 0.0, 0.0), None, "walk", "running"), FAST, 0.3)
    assert not DR.check_step(DoorStep((0.3, 0.0, 0.1), None, "walk", "running"), FAST, 0.3)
