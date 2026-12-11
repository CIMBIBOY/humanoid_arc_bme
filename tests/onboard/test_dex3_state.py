"""Dex3StateFeed: both hands from HandState_, fail closed when a hand is silent or stale, wired by build_autonomy's hands.source."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from humanoid_arc_bme.onboard.sensors.dex3_state import Dex3StateFeed


class FakeSub:
    made: list = []

    def __init__(self, topic, typ):
        self.topic, self.handler = topic, None
        FakeSub.made.append(self)

    def Init(self, handler, depth):
        self.handler = handler


def msg(q0: float):
    return SimpleNamespace(motor_state=[SimpleNamespace(q=q0 + 0.1 * i, tau_est=0.01 * i) for i in range(7)])


def feed(clock):
    FakeSub.made = []
    f = Dex3StateFeed(clock=clock, sdk=SimpleNamespace(ChannelSubscriber=FakeSub, HandState_=object))
    return f, {s.topic: s for s in FakeSub.made}


def test_both_hands_in_layout_order_and_fail_closed_when_one_is_silent_or_stale():
    t = [0.0]
    f, subs = feed(lambda: t[0])
    assert set(subs) == {"rt/dex3/left/state", "rt/dex3/right/state"}
    assert f.latest() is None                                   # nothing yet
    subs["rt/dex3/right/state"].handler(msg(1.0))
    assert f.latest() is None                                   # the left hand is silent: no joints, not half a body
    subs["rt/dex3/left/state"].handler(msg(0.0))
    left, right = f.latest()
    assert left[0] == 0.0 and right[6] == pytest.approx(1.6) and len(left) == len(right) == 7
    assert f.latest_tau()[1][3] == pytest.approx(0.03)
    t[0] = 0.3                                                  # older than max_age_s 0.25
    assert f.latest() is None and f.latest_tau() is None
    assert f.status()["fresh"] is False


def test_a_short_message_is_ignored():
    f, subs = feed(lambda: 0.0)
    subs["rt/dex3/left/state"].handler(SimpleNamespace(motor_state=[SimpleNamespace(q=0.0, tau_est=0.0)] * 3))
    assert f.msg_count["left"] == 0


def test_build_autonomy_rejects_an_unknown_hands_source():
    from humanoid_arc_bme.onboard.runtime.autonomy_main import build_autonomy, load_config
    from humanoid_arc_bme.onboard.paths import CONFIG_DIR

    cfg = {**load_config(CONFIG_DIR / "autonomy.yaml"), "hands": {"source": "serial"}}
    with pytest.raises(ValueError, match="hands.source"):
        build_autonomy(None, cfg, camera=object(), lidar=object(), localizer=object())


def test_the_robot_configs_ask_for_the_dds_hand_feed():
    import yaml

    from humanoid_arc_bme.onboard.paths import CONFIG_DIR

    for name in ("autonomy.yaml", "autonomy_footprint.yaml", "autonomy_lidar.yaml", "autonomy_noguard.yaml"):
        assert yaml.safe_load((CONFIG_DIR / name).read_text())["hands"]["source"] == "dds", name
