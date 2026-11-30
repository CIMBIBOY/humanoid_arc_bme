"""Every key of config/autonomy.yaml (runner / executor / nav sections) must reach the live config object. A key the loader does not pass on is
silently ignored (found 2026-11-29: lidar_self_bands, ground_fail_ticks, ground_recover_ticks were in the yaml and in RunnerConfig but never
passed by build_stack, in the sim and on the robot)."""
import dataclasses

from humanoid_arc_bme.navmap.service import GoalConfig
from humanoid_arc_bme.onboard.paths import CONFIG_DIR
from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics
from humanoid_arc_bme.onboard.runtime.autonomy_main import build_stack, load_config

EXEMPT = {"executor": {"walk_profile"}, "nav": set(), "runner": set()}     # walk_profile is read by the stack builder, not an ExecutorConfig field


def _n(x):
    if isinstance(x, (list, tuple)):
        return [_n(i) for i in x]
    if isinstance(x, (bool, str)) or x is None:
        return x
    return round(float(x), 6)


def _live():
    cfg = load_config(CONFIG_DIR / "autonomy.yaml")
    st = build_stack(cfg, semantics=NullSemantics())
    return cfg, {"runner": st.runner.cfg, "executor": st.executor.cfg}


def test_runner_and_executor_yaml_keys_reach_the_live_config():
    cfg, live = _live()
    bad = []
    for sec, obj in live.items():
        for k, v in (cfg.get(sec) or {}).items():
            if isinstance(v, dict) or k in EXEMPT[sec]:
                continue
            if not hasattr(obj, k):
                bad.append(f"{sec}.{k}: not a field of {type(obj).__name__}")
            elif _n(getattr(obj, k)) != _n(v):
                bad.append(f"{sec}.{k}: yaml {v!r} != live {getattr(obj, k)!r}")
    assert not bad, "yaml keys that do not reach the live config:\n" + "\n".join(bad)


def test_nav_yaml_keys_are_goalconfig_fields_and_reach_it():
    cfg = load_config(CONFIG_DIR / "autonomy.yaml")
    names = {f.name for f in dataclasses.fields(GoalConfig)}
    gc = GoalConfig.from_autonomy()
    bad = []
    for k, v in (cfg.get("nav") or {}).items():
        if isinstance(v, dict):
            continue
        if k not in names:
            bad.append(f"nav.{k}: not a GoalConfig field")
        elif _n(getattr(gc, k)) != _n(v):
            bad.append(f"nav.{k}: yaml {v!r} != live {getattr(gc, k)!r}")
    assert not bad, "\n".join(bad)
