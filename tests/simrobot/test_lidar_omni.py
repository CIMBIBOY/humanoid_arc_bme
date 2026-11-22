"""The Mid-360 JSON profile as Isaac 6 OmniLidar attributes (isaac/lidar_omni.py). Pure: no Kit."""

import pytest

from humanoid_arc_bme.isaac.lidar_omni import CORE, EMITTER_API, load_profile, omnilidar_attributes


def test_mid360_profile_maps_to_core_attributes_and_four_emitter_states():
    prof = load_profile("Livox_Mid360_approx")
    attrs, schemas = omnilidar_attributes(prof)
    p = prof["profile"]
    assert schemas == [f"{EMITTER_API}:s002", f"{EMITTER_API}:s003", f"{EMITTER_API}:s004"]     # s001 comes with the Core API
    assert attrs[CORE + "scanType"] == "ROTARY" and attrs[CORE + "rotationDirection"] == "CCW"
    assert attrs[CORE + "scanRateBaseHz"] == 10 and attrs[CORE + "patternFiringRateHz"] == p["reportRateBaseHz"]
    assert attrs[CORE + "nearRangeM"] == p["nearRangeM"] and attrs[CORE + "farRangeM"] == p["farRangeM"]
    assert attrs[CORE + "elementsCoordsType"] == "SPHERICAL" and attrs[CORE + "outputFrameOfReference"] == "SENSOR"
    for i in range(1, 5):
        el = attrs[f"{CORE}emitterState:s{i:03d}:elevationDeg"]
        assert len(el) == p["numberOfEmitters"] and el == [float(x) for x in p["emitterStates"][i - 1]["elevationDeg"]]


def test_fields_that_silence_the_isaac6_model_are_not_authored():
    attrs, _ = omnilidar_attributes(load_profile("Livox_Mid360_approx"))
    assert not [k for k in attrs if k.endswith(":bank") or k.endswith(":rangeId") or "rangesM" in k or k.endswith("rangeCount")]


def test_wrong_emitter_array_length_is_refused():
    prof = load_profile("Livox_Mid360_approx")
    prof["profile"]["emitterStates"][1]["elevationDeg"] = prof["profile"]["emitterStates"][1]["elevationDeg"][:-1]
    with pytest.raises(ValueError, match="s002"):
        omnilidar_attributes(prof)


def test_model_noise_is_off_unless_asked():
    prof = load_profile("Livox_Mid360_approx")
    quiet, _ = omnilidar_attributes(prof)
    noisy, _ = omnilidar_attributes(prof, model_noise=True)
    assert quiet[CORE + "rangeAccuracyM"] == 0.0 and quiet[CORE + "elevationErrorStd"] == 0.0
    assert noisy[CORE + "rangeAccuracyM"] == prof["profile"]["rangeAccuracyM"]
