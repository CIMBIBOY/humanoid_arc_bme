"""YoloSegConfig.from_section: the robot (autonomy_main) and the Isaac session build the detector from the same `detector:` section."""
from pathlib import Path

import yaml

from humanoid_arc_bme.onboard.perception.yolo_seg import YoloSegConfig

CONFIG = Path(__file__).resolve().parents[2] / "config"


def test_section_sets_conf_and_classes():
    c = YoloSegConfig.from_section({"conf": 0.4, "classes": ["cup", "bottle"]})
    assert c.conf == 0.4 and c.classes == frozenset({"cup", "bottle"})


def test_missing_section_keeps_the_defaults_and_all_classes():
    c = YoloSegConfig.from_section(None)
    assert c.conf == YoloSegConfig.conf and c.classes is None


def test_every_shipped_autonomy_config_limits_the_detector_to_the_dictionary_classes():
    for f in sorted(CONFIG.glob("autonomy*.yaml")):
        d = (yaml.safe_load(f.read_text()) or {}).get("detector") or {}
        if d.get("enabled", True) and "classes" in d:
            assert YoloSegConfig.from_section(d).classes <= frozenset({"cup", "bottle", "bowl"}), f.name
