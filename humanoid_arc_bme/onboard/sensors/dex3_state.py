"""The real Dex3 hand feed (sensors/hub.HandFeed): joint positions and estimated joint torque of both hands from rt/dex3/{side}/state.

Without it the robot runtime had no hand feed (build_autonomy(hands=None)): SensorHub then gives no joints at all, so the own-body
mask, the waist correction and every arm skill refused on the robot while the simulator (which has a hand feed) worked.

Fail closed: a side whose newest message is older than `max_age_s` (or never came) makes `latest()` None, i.e. no joints; the skills
then refuse with "no pose or incomplete joint feedback" instead of planning from stale finger angles.

Motor order: HandState_.motor_state[0..6] is taken in g1_layout.{LEFT,RIGHT}_HAND_JOINTS order (thumb_0..2, middle_0..1, index_0..1),
the order the command path (groot_controller.set_upper_body -> the deploy's Dex3 command) already uses. Robot gate: open / close one
finger at a time and compare the reported q with the commanded one before trusting a grasp.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS

N = len(RIGHT_HAND_JOINTS)
assert N == len(LEFT_HAND_JOINTS) == 7


def load_sdk() -> SimpleNamespace:
    """The unitree_sdk2py names this feed uses (lazy import: robot only). ChannelFactoryInitialize must already have run (UnitreeG1IO)."""
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandState_

    return SimpleNamespace(ChannelSubscriber=ChannelSubscriber, HandState_=HandState_)


class Dex3StateFeed:
    def __init__(self, topic: str = "rt/dex3/{side}/state", max_age_s: float = 0.25, clock=time.monotonic, sdk: SimpleNamespace | None = None):
        if not 0.0 < max_age_s <= 1.0:
            raise ValueError("max_age_s: in (0, 1] s")
        self.sdk = sdk if sdk is not None else load_sdk()
        self.max_age_s, self.clock = float(max_age_s), clock
        self._lock = threading.Lock()
        self._last: dict = {}                      # side -> (t, q tuple, tau tuple)
        self.msg_count = {"left": 0, "right": 0}
        self._subs = []
        for side in ("left", "right"):
            sub = self.sdk.ChannelSubscriber(topic.format(side=side), self.sdk.HandState_)
            sub.Init(lambda msg, s=side: self._on_state(s, msg), 10)
            self._subs.append(sub)

    def _on_state(self, side: str, msg) -> None:
        ms = msg.motor_state
        if len(ms) < N:                            # malformed: never half a hand
            return
        q = tuple(float(ms[i].q) for i in range(N))
        tau = tuple(float(ms[i].tau_est) for i in range(N))
        with self._lock:
            self._last[side] = (self.clock(), q, tau)
            self.msg_count[side] += 1

    def _fresh(self, k: int):
        now = self.clock()
        with self._lock:
            got = [self._last.get(s) for s in ("left", "right")]
        if any(g is None or now - g[0] > self.max_age_s for g in got):
            return None
        return got[0][k], got[1][k]

    def latest(self):
        """((7 left q), (7 right q)) in rad, or None if either hand is silent / stale."""
        return self._fresh(1)

    def latest_tau(self):
        """((7 left tau_est), (7 right tau_est)) in Nm, or None if either hand is silent / stale."""
        return self._fresh(2)

    def status(self) -> dict:
        now = self.clock()
        with self._lock:
            age = {s: None if s not in self._last else round(now - self._last[s][0], 3) for s in ("left", "right")}
        return {"messages": dict(self.msg_count), "age_s": age, "fresh": self.latest() is not None}
