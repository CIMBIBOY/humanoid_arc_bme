"""2026-11-29 clean-up: swept_run reads the unfiltered cells, sim_only configs are refused on the robot, avoid_gap_ahead_m reaches AvoidConfig."""
import dataclasses

import numpy as np
import pytest

from humanoid_arc_bme.onboard.paths import CONFIG_DIR


def _runner_with_stale_cell(fresh_s):
    from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner
    from humanoid_arc_bme.onboard.pipeline.runner_config import RunnerConfig
    r = PipelineRunner(RunnerConfig(avoid_fresh_s=fresh_s))
    r._last_stamp = 1.0
    r.costmap.update(np.array([[0.8, 0.0, 0.5]] * 5), 1.0)           # a real obstacle seen once at t = 1.0
    r.costmap.update(np.array([[1.2, 0.8, 0.5]] * 5), 1.6)           # newer data elsewhere: the first cell is now 0.6 s old (decay 1 s keeps it)
    r._last_stamp = 1.6
    r._parts, r._clear_why = {"lidar": "inf", "lidar_hit": None}, None
    return r


def test_swept_run_counts_stale_but_real_cells_while_local_avoid_keeps_the_fresh_view():
    r = _runner_with_stale_cell(0.25)
    assert not any(abs(c[1]) < 0.05 and c[0] < 1.0 for c in r.local_cells())                 # LocalAvoid view: the stale cell is filtered out
    assert any(abs(c[1]) < 0.05 and c[0] < 1.0 for c in r.local_cells(fresh=False))          # unfiltered view has it
    assert r.swept_run(1.6, 0.0, 0.4, 1.5) == pytest.approx(0.775, abs=0.03)               # the stage path: the run is blocked by the stale cell
    r0 = _runner_with_stale_cell(0.0)                                                          # shipped default avoid_fresh_s 0: both views equal
    assert len(r0.local_cells()) == len(r0.local_cells(fresh=False))


def test_sim_only_autonomy_config_is_refused_by_serve():
    import yaml
    from humanoid_arc_bme.onboard.runtime.cli import refuse_sim_only
    refuse_sim_only(yaml.safe_load(open(CONFIG_DIR / "autonomy.yaml")), "autonomy.yaml")       # the shipped file is fine
    sim = yaml.safe_load(open(CONFIG_DIR / "autonomy_sim_avoid.yaml"))
    assert sim["sim_only"] is True                                                             # written by work/make_sim_yaml.py
    with pytest.raises(SystemExit, match="sim_only"):
        refuse_sim_only(sim, "autonomy_sim_avoid.yaml")
    assert "sim_only" not in yaml.safe_load(open(CONFIG_DIR / "autonomy.yaml"))


def test_sim_yaml_still_loads_for_the_simulator_session():
    from humanoid_arc_bme.onboard.runtime.autonomy_main import build_stack, load_config
    from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics
    build_stack(load_config(CONFIG_DIR / "autonomy_sim_avoid.yaml"), semantics=NullSemantics())


def test_avoid_gap_ahead_m_reaches_the_avoid_config():
    from humanoid_arc_bme.onboard.task.executor import ExecutorConfig
    assert ExecutorConfig().avoid_config().gap_ahead_m == 1.0                                  # shipped default = the old constant
    assert ExecutorConfig(avoid_gap_ahead_m=1.7).avoid_config().gap_ahead_m == 1.7
    with pytest.raises(ValueError):
        ExecutorConfig(avoid_gap_ahead_m=-1.0)
    from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics
    from humanoid_arc_bme.onboard.runtime.autonomy_main import build_stack, load_config
    cfg = load_config(CONFIG_DIR / "autonomy.yaml")
    cfg["executor"]["avoid_gap_ahead_m"] = 1.4
    assert build_stack(cfg, semantics=NullSemantics()).executor.cfg.avoid_gap_ahead_m == 1.4
