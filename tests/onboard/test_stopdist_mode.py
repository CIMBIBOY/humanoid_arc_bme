"""Obstacle guard mode 'stopdist' (user 2026-11-28): pass unchanged above d_stop(v), stop below; turning in place kept."""
from __future__ import annotations

import math

import pytest
import yaml

from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage, configure
from humanoid_arc_bme.onboard.paths import CONFIG_DIR


def _st(d, **kw):
    return ObstacleStage(lambda direction: d, mode="stopdist", memory_s=0.0, **kw)


def test_d_stop_from_the_seeded_table():
    st = _st(1.0)
    assert st.d_stop(0.3) == pytest.approx(0.084 + 0.12 + 0.15)
    assert st.d_stop(0.5) == pytest.approx(0.187 + 0.2 + 0.15)
    assert st.d_stop(0.45) == pytest.approx(0.159 + 0.18 + 0.15)
    # P6 LOW-1: EXTRAPOLATED above the table (not clamped): max(last slope 0.56 s, v^2 scaling)
    assert st.d_stop(0.8) == pytest.approx(max(0.187 + 0.56 * 0.3, 0.187 * (0.8 / 0.5) ** 2) + 0.32 + 0.15)
    assert st.d_stop(0.8) > st.d_stop(0.5) + 0.12 + 0.15


def test_pass_unchanged_above_and_stop_below_no_ramp():
    r = _st(0.40).apply((0.3, 0.0, 0.0))
    assert r.cmd == (0.3, 0.0, 0.0) and r.reason == "clear" and r.d_stop == pytest.approx(0.354)   # ramp mode would cap it to ~0
    r = _st(0.30).apply((0.3, 0.0, 0.0))
    assert r.cmd == (0.0, 0.0, 0.0) and r.reason == "stopdist"
    assert _st(0.53).apply((0.5, 0.0, 0.0)).reason == "stopdist" and _st(0.54).apply((0.5, 0.0, 0.0)).cmd == (0.5, 0.0, 0.0)
    assert ObstacleStage(lambda d: 0.40, memory_s=0.0).apply((0.3, 0.0, 0.0)).cmd[0] == pytest.approx(0.0)   # default ramp: unchanged


def test_turning_in_place_while_translation_is_blocked():
    r = _st(0.46).apply((0.6, 0.0, 0.3))                                     # blocked for 0.6 m/s, reading above the turn clearance
    assert r.reason == "turn_only" and r.cmd == (0.0, 0.0, 0.25)
    assert _st(0.40).apply((0.6, 0.0, 0.3)).cmd == (0.0, 0.0, 0.0)           # closer than 0.45: nothing
    assert _st(0.50).apply((0.0, 0.0, 0.3)).cmd == (0.0, 0.0, 0.3)           # a pure turn: unchanged rule


class Sectors:
    heading_aware = True

    def __init__(self, left, right, front):
        self.l, self.r, self.f = left, right, front

    def __call__(self, direction, heading=0.0):
        if direction < 0:
            return math.inf
        return self.l if heading > 0.3 else (self.r if heading < -0.3 else self.f)


def test_turn_away_uses_its_own_clearance():
    src = Sectors(left=0.35, right=math.inf, front=0.35)                      # obstacle front-left at 0.35 m
    st = ObstacleStage(src, mode="stopdist", memory_s=0.0, turn_clearance_away_m=0.30)
    assert st.apply((0.0, 0.0, -0.3)).cmd == (0.0, 0.0, -0.3)                # turning RIGHT = away: 0.35 >= 0.30
    assert st.apply((0.0, 0.0, 0.3)).cmd == (0.0, 0.0, 0.0)                  # turning LEFT = toward: 0.35 < 0.45
    plain = ObstacleStage(lambda d: 0.35, mode="stopdist", memory_s=0.0, turn_clearance_away_m=0.30)
    assert plain.apply((0.0, 0.0, -0.3)).cmd == (0.0, 0.0, 0.0)              # a source without sectors: the stricter clearance


def test_memory_still_protects_in_stopdist_mode():
    t = [0.0]
    x = {"d": 0.75}
    st = ObstacleStage(lambda d: x["d"] if d > 0 else math.inf, mode="stopdist", clock=lambda: t[0])
    st.apply((0.0, 0.0, 0.0))
    x["d"] = math.inf                                                        # the low box drops into the blind zone
    for _ in range(30):
        st.apply((0.3, 0.0, 0.0))
        t[0] += 0.1
    assert st.last.cmd == (0.0, 0.0, 0.0) and st.last.reason == "stopdist"    # memory reduced by the walked distance -> stop


def test_invalid_values_and_unknown_keys_are_rejected():
    for bad in (dict(mode="brake"), dict(stop_table=((0.5, 0.1), (0.3, 0.1))), dict(reaction_s=-1.0), dict(stop_margin_m=2.0),
                dict(turn_clearance_away_m=0.6)):
        with pytest.raises(ValueError):
            ObstacleStage(lambda d: 1.0, **bad)
    st = ObstacleStage(lambda d: 1.0)
    with pytest.raises(ValueError):
        configure(st, {"mod": "stopdist"})
    with pytest.raises(ValueError):
        configure(st, {"mode": "stopdist", "reaction_s": 5.0})
    assert st.mode == "ramp"                                                 # nothing changed on a refusal


def test_example_config_loads_and_the_shipped_default_is_ramp():
    ex = yaml.safe_load((CONFIG_DIR / "obstacle_stopdist_example.yaml").read_text())["obstacle_stage"]
    st = configure(ObstacleStage(lambda d: 1.0), ex)
    assert st.mode == "stopdist" and st.turn_clearance_away_m is None and st.turn_clearance_m == 0.50
    assert [round(st.d_stop(v), 3) for v in (0.3, 0.4, 0.5)] == [0.432, 0.506, 0.687]     # the numbers the file's comment states
    rc = yaml.safe_load((CONFIG_DIR / "robot_runtime.yaml").read_text())
    assert "mode" not in rc.get("obstacle_stage", {}) and ObstacleStage().mode == "ramp"       # (the shipped block holds the shaping keys only)
    d = st.apply((0.3, 0.0, 0.0)).to_dict()
    assert d["mode"] == "stopdist" and "d_stop" in d
    assert "mode" not in ObstacleStage(lambda dd: 1.0).apply((0.3, 0.0, 0.0)).to_dict()   # ramp status dict unchanged


def test_guard_scan_age_raises_the_reaction_time():
    class Src:
        def __call__(self, direction):
            return 1.0

        def scan_age(self):
            return 0.5
    st = ObstacleStage(Src(), mode="stopdist")
    assert st.d_stop(0.3) == pytest.approx(0.084 + 0.6 * 0.3 + 0.15)
