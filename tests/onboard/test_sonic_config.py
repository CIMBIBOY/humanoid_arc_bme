"""config/sonic.yaml and its loader (deploy/sonic_tools/sonic_config.py): the shipped file is valid; unsafe combinations are refused."""
import copy
import importlib.util
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("sonic_config", REPO / "deploy" / "sonic_tools" / "sonic_config.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)


def shipped():
    return yaml.safe_load((REPO / "config" / "sonic.yaml").read_text())


def write(tmp_path, cfg):
    p = tmp_path / "sonic.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_shipped_config_is_valid_and_has_the_guard_on_and_the_map_on():
    cfg = sc.load(REPO / "config" / "sonic.yaml")
    out = sc.exports(cfg)
    assert "SONIC_GUARD=1" in out and "SONIC_SENSORS=config/autonomy_footprint.yaml" in out and "G1_NO_MAP=0" in out
    assert cfg["logging"] == "always"


def test_guard_off_uses_the_noguard_sensors_and_slam_off_uses_none(tmp_path):
    cfg = shipped(); cfg["ui"]["obstacle_guard"] = False
    assert "SONIC_SENSORS=config/autonomy_noguard.yaml" in sc.exports(sc.load(write(tmp_path, cfg)))
    cfg["ui"]["slam"] = False
    assert "SONIC_SENSORS=''" in sc.exports(sc.load(write(tmp_path, cfg)))


@pytest.mark.parametrize("mutate", [
    lambda c: c.update(logging="off"),                                   # logging can never be switched off
    lambda c: c["ui"].update(slam=False, obstacle_guard=True),           # a guard without a lidar
    lambda c: c["ui"].update(limits="does_not_exist.yaml"),
    lambda c: c["ui"].update(bind="0.0.0.0"),
    lambda c: c.update(surprise=1),
    lambda c: c["send"].update(target="nowhere"),
])
def test_bad_configs_are_refused(tmp_path, mutate):
    cfg = copy.deepcopy(shipped()); mutate(cfg)
    with pytest.raises(sc.ConfigError):
        sc.load(write(tmp_path, cfg))


def test_noguard_sensors_file_differs_from_the_guard_file_only_in_the_obstacle_source():
    a = yaml.safe_load((REPO / "config" / "autonomy_lidar.yaml").read_text())
    b = yaml.safe_load((REPO / "config" / "autonomy_noguard.yaml").read_text())
    assert a["obstacle"]["source"] == "lidar" and b["obstacle"]["source"] == "none"
    a["obstacle"]["source"] = b["obstacle"]["source"]
    assert a == b


def test_footprint_guard_choice_uses_its_sensors_file_and_needs_slam(tmp_path):
    cfg = shipped(); cfg["ui"]["obstacle_guard"] = "footprint"
    out = sc.exports(sc.load(write(tmp_path, cfg)))
    assert "SONIC_SENSORS=config/autonomy_footprint.yaml" in out and "SONIC_GUARD_KIND=footprint" in out
    cfg["ui"]["slam"] = False
    with pytest.raises(sc.ConfigError):
        sc.load(write(tmp_path, cfg))
    cfg["ui"]["obstacle_guard"] = "bogus"
    with pytest.raises(sc.ConfigError):
        sc.load(write(tmp_path, cfg))


def test_footprint_sensors_file_differs_from_the_lidar_file_only_in_the_obstacle_section():
    a = yaml.safe_load((REPO / "config" / "autonomy_lidar.yaml").read_text())
    b = yaml.safe_load((REPO / "config" / "autonomy_footprint.yaml").read_text())
    assert b["obstacle"]["source"] == "footprint" and "footprint" in b["obstacle"]
    a.pop("obstacle"); b.pop("obstacle")
    assert a == b


def test_deploy_variant_release_adds_no_flags(tmp_path):
    cfg = shipped(); cfg["deploy"]["variant"] = "release"            # the shipped value is the operator's choice (v1.1 since 2026-12-14)
    out = sc.exports(sc.load(write(tmp_path, cfg)))
    assert "SONIC_VARIANT=release" in out and "SONIC_DEPLOY_ARGS=''" in out


def test_deploy_variant_v1_1_adds_the_harness_flags_and_unknown_is_refused(tmp_path):
    cfg = shipped(); cfg["deploy"]["variant"] = "sonic_v1_1"
    out = sc.exports(sc.load(write(tmp_path, cfg)))
    assert "policy/sonic_v1_1/model" in out and "4,10=1.5" in out and "--motor-kp-scale" in out and "--motor-kd-scale" in out
    cfg["deploy"]["variant"] = "nonsense"
    with pytest.raises(sc.ConfigError):
        sc.load(write(tmp_path, cfg))
