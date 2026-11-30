"""scripts/isaac/pick_trial_metrics.py + pick_plan_summary.py (pure python) and a syntax / flag check of the scenario scripts (no Isaac)."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

SC = Path(__file__).resolve().parents[2] / "scripts" / "isaac"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SC / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M = _load("pick_trial_metrics")
S = _load("pick_plan_summary")
P0 = (1.0, 2.0, 0.80)


def _run(mode, lifted_for=8.0, end=(1.0, 2.0, 0.80), closure_drift=0.0, tilt=3.0, status="succeeded", reason="", target=(1.0, 2.1), fell=False, info_at=None):
    t = M.Trial(mode, P0, hold_s=5.0, place_target_xy=target)
    for k in range(int(lifted_for / 0.5)):
        t.update(k * 0.5, "carry", (1.0, 2.0, 0.90), tilt, 0.6 + closure_drift * k / max(1, int(lifted_for / 0.5)), fell, info_at if k == 3 else None)
    return t.finish(status, reason, end, "home")


def test_sweep_needs_the_lift_held():
    ok = _run("sweep", 8.0, end=(1.0, 2.0, 0.90))
    assert ok["success"] and ok["held_up_s"] >= 5
    short = _run("sweep", 3.0, end=(1.0, 2.0, 0.90))
    assert not short["success"] and "not held" in short["failure_reason"]
    dropped = _run("sweep", 8.0, end=(1.0, 2.0, 0.80))
    assert not dropped["success"]


def test_pickplace_strict():
    assert _run("pickplace", end=(1.0, 2.1, 0.80))["success"]
    r = _run("pickplace", end=(1.0, 2.4, 0.80))
    assert not r["success"] and "place tolerance" in r["failure_reason"] and r["place_error_m"] == 0.3
    assert not _run("pickplace", end=(1.0, 2.1, 0.80), fell=True)["success"]
    f = _run("pickplace", status="failed", reason="closed on nothing")
    assert not f["success"] and "closed on nothing" in f["failure_reason"] and f["object_displacement_m"] >= 0.0


def test_carry_needs_no_slip_and_low_tilt():
    assert _run("carry", end=(1.0, 2.1, 0.80))["success"]
    slip = _run("carry", end=(1.0, 2.1, 0.80), closure_drift=0.08)
    assert not slip["success"] and slip["failure_reason"] == "grip slipped during the carry" and slip["closure_drift_max"] >= 0.05
    tilt = _run("carry", end=(1.0, 2.1, 0.80), tilt=9.0)
    assert not tilt["success"] and "tilt" in tilt["failure_reason"]
    ev = _run("carry", end=(1.0, 2.1, 0.80), info_at={"request_walk_stop": True, "event": "slip_warn", "drift": 0.04})
    assert not ev["success"] and ev["slip_events"][0]["event"] == "slip_warn"


def test_result_is_json_with_the_required_fields():
    r = _run("pickplace", end=(1.0, 2.1, 0.80))
    json.dumps(r)
    for k in ("success", "failure_reason", "tilt_max_deg", "closure_baseline", "closure_final", "closure_drift_max", "object_displacement_m"):
        assert k in r
    with pytest.raises(ValueError):
        M.Trial("bogus", P0)
    empty = M.Trial("pickplace", P0).finish("failed", "no pose", P0)
    assert empty["closure_baseline"] is None and empty["lift_max_m"] is None and not empty["success"]


def test_summary_groups_by_name():
    rows = {"pp_s2_cup_0": _run("pickplace", end=(1.0, 2.1, 0.8)), "pp_s2_cup_1": _run("pickplace", end=(1.0, 2.9, 0.8)), "pp_s2_box_0": _run("pickplace", end=(1.0, 2.1, 0.8))}
    s = S.summarize(rows)
    assert s["pp_s2_cup"]["successes"] == 1 and s["pp_s2_cup"]["trials"] == 2 and s["pp_s2_box"]["successes"] == 1


@pytest.mark.parametrize("f", ["pick_plan_sim.py", "pick_trial_metrics.py", "pick_plan_summary.py"])
def test_scripts_parse(f):
    ast.parse((SC / f).read_text())


def test_sim_script_declares_the_documented_flags():
    txt = (SC / "pick_plan_sim.py").read_text()
    for flag in ("--mode", "--fixed-base", "--hold-s", "--carry-s", "--pocket-dx-add-m", "--pocket-ky", "--stop-at", "--carry-overdrive", "--no-place"):
        assert f'"{flag}"' in txt, flag
    assert "make_app" in txt and "PICK_DONE" in txt


@pytest.mark.parametrize("f", ["pick_plan_run.sh", "pick_plan_steps.sh"])
def test_shell_scripts_parse(f):
    assert subprocess.run(["bash", "-n", str(SC / f)]).returncode == 0
    assert "guarded_run.py" in (SC / "pick_plan_run.sh").read_text() and "--kit" in (SC / "pick_plan_run.sh").read_text()
