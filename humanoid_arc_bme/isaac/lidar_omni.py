"""The lidar JSON profile (Isaac 5 format, `lidar_profiles/*.json`) as Isaac 6 OmniLidar prim attributes.

Isaac 6 dropped JSON lidar profiles: a lidar is an `OmniLidar` prim whose `omni:sensor:Core:*` attributes describe it, with one
multiple-apply `OmniSensorGenericLidarCoreEmitterStateAPI:s00N` per firing pattern (docs: extscache/omni.sensors.nv.lidar-3.0.0/docs/
lidar_extension.rst; names and types: omni.usd.schema.omni_sensors generatedSchema.usda). The JSON stays the one description of the
sensor; this module only translates it. Pure: no Kit import, so it is tested on the CPU.
"""

from __future__ import annotations

import json
from pathlib import Path

PROFILES = Path(__file__).resolve().parent / "lidar_profiles"
CORE = "omni:sensor:Core:"
EMITTER_API = "OmniSensorGenericLidarCoreEmitterStateAPI"

# JSON key -> (Core attribute, converter). Keys the JSON has and the Core schema names differently are spelled out.
_SCALAR = {
    "nearRangeM": ("nearRangeM", float), "farRangeM": ("farRangeM", float), "rangeResolutionM": ("rangeResolutionM", float),
    "rangeAccuracyM": ("rangeAccuracyM", float), "minDistBetweenEchos": ("minDistBetweenEchosM", float),
    "avgPowerW": ("peakPowerW", float), "minReflectance": ("minReflectance", float), "minReflectanceRange": ("minReflectionRangeM", float),
    "wavelengthNm": ("waveLengthNm", float), "pulseTimeNs": ("pulseTimeNs", int),
    "azimuthErrorMean": ("azimuthErrorMean", float), "azimuthErrorStd": ("azimuthErrorStd", float),
    "elevationErrorMean": ("elevationErrorMean", float), "elevationErrorStd": ("elevationErrorStd", float),
    "maxReturns": ("maxReturns", int), "scanRateBaseHz": ("scanRateBaseHz", int), "reportRateBaseHz": ("patternFiringRateHz", int),
    "numberOfEmitters": ("numberOfEmitters", int), "numberOfChannels": ("numberOfChannels", int), "rangeCount": ("rangeCount", int),
}
_TOKEN = {"scanType": "scanType", "intensityProcessing": "intensityProcessing", "rotationDirection": "rotationDirection",
          "rayType": "rayType", "intensityMappingType": "intensityMappingType"}
_EMITTER = {"azimuthDeg": float, "elevationDeg": float, "fireTimeNs": int, "channelId": int, "rangeId": int, "bank": int}


def load_profile(name: str) -> dict:
    return json.loads((PROFILES / f"{name}.json").read_text())


def omnilidar_attributes(profile: dict, model_noise: bool = False) -> tuple[dict, list[str]]:
    """(attributes for the OmniLidar prim, extra API schemas) of a JSON profile. Coordinates stay SPHERICAL (azimuth, elevation,
    range: what the scan reader expects) in the SENSOR frame, not motion compensated: the stack deskews itself, as on the robot.
    `model_noise=False` (the rig's choice): the Isaac 6 model's own range and angle noise is switched off, because the rig adds the
    range noise of config/sensor_mounts.yaml itself; both together doubled it (measured: 92 % of the sensor gate's points on a known
    surface instead of > 95 %)."""
    p = profile["profile"]
    attrs: dict = {}
    for k, (name, conv) in _SCALAR.items():
        if k in p:
            attrs[CORE + name] = conv(p[k])
    for k, name in _TOKEN.items():
        if k in p:
            attrs[CORE + name] = str(p[k]).upper()
    # Measured on Isaac 6.0.1 (house3-001208, 2026-11-22): with the per-emitter `bank` and `rangeId` arrays and the `ranges` table of
    # the JSON authored, the model returns no points at all; without them it returns the expected pattern. `bank` is a solid-state
    # field, and one range is already given by nearRangeM / farRangeM, so both are left out for a rotary single-range sensor.
    multi_range = int(p.get("rangeCount", 1)) > 1
    if multi_range:
        attrs[CORE + "rangesMinM"] = [float(r["min"]) for r in p["ranges"]]
        attrs[CORE + "rangesMaxM"] = [float(r["max"]) for r in p["ranges"]]
    else:
        attrs.pop(CORE + "rangeCount", None)
    rotary = str(p.get("scanType", "rotary")).upper() == "ROTARY"
    if not model_noise:
        for k in ("rangeAccuracyM", "azimuthErrorMean", "azimuthErrorStd", "elevationErrorMean", "elevationErrorStd"):
            attrs[CORE + k] = 0.0
    attrs[CORE + "elementsCoordsType"] = "SPHERICAL"
    attrs[CORE + "outputFrameOfReference"] = "SENSOR"
    attrs[CORE + "outputMotionCompensationState"] = "NONCOMPENSATED"
    states = p["emitterStates"]
    n = int(p["numberOfEmitters"])
    schemas = []
    for i, st in enumerate(states, start=1):
        inst = f"s{i:03d}"
        if i > 1:
            schemas.append(f"{EMITTER_API}:{inst}")                # s001 comes with the Core API
        for k, conv in _EMITTER.items():
            if (k == "bank" and rotary) or (k == "rangeId" and not multi_range):
                continue
            if k in st:
                v = [conv(x) for x in st[k]]
                if len(v) != n:
                    raise ValueError(f"emitter state {inst}: {k} has {len(v)} values, numberOfEmitters is {n}")
                attrs[f"{CORE}emitterState:{inst}:{k}"] = v
    if int(p.get("emitterStateCount", len(states))) != len(states):
        raise ValueError("emitterStateCount does not match the emitter states given")
    return attrs, schemas


def apply_to_prim(prim, attrs: dict, schemas: list[str]) -> None:
    """Author `attrs` on an existing OmniLidar prim, after applying `schemas`. Every attribute must be one the schemas define: a
    misspelt name fails here instead of being created untyped and ignored by the sensor (replicator's create cannot type the
    attributes of emitter states it has not applied yet)."""
    for s in schemas:
        if s not in prim.GetAppliedSchemas():
            prim.AddAppliedSchema(s)
    missing = [k for k in attrs if not prim.GetAttribute(k)]
    if missing:
        raise KeyError(f"OmniLidar {prim.GetPath()} has no attributes {missing[:5]} (schemas applied: {list(prim.GetAppliedSchemas())})")
    for k, v in attrs.items():
        prim.GetAttribute(k).Set(v)
