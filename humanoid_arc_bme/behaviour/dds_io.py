"""The supervisor's DDS link: getup_runner.DdsLink (rt/lowstate in, rt/lowcmd out with CRC, every other rt/lowcmd writer counted as
foreign) plus what the supervisor needs on top of it:
  * SONIC's last command: the q of the newest FOREIGN rt/lowcmd and its arrival time (monotonic). While SONIC writes, that is the
    standing controller's command, the fall guard's q_cmd (its reflex starts from it without a jump) and the writer-alive check.
  * an operator key queue: the supervisor's stop / damp reach a running get-up runner as its own keys ('x' = stop, 'd' = damping), so
    the runner's e-stop table (decide_estop) decides, unchanged.
`sim_loopback=True` (Isaac only): the participant uses the simulator's CycloneDDS configuration (loopback only, no multicast, the
simulator's discovery tag; humanoid_arc_bme/isaac/dds.py) instead of unitree_sdk2py's interface-only one; the domain comes from
$HUMANOID_ARC_DDS_DOMAIN. Needs unitree_sdk2py and cyclonedds 0.10.x like the runner.
"""
from __future__ import annotations

import os
import queue
import time

import numpy as np

from .standup_core import G


def use_sim_loopback_config() -> int:
    """Swap unitree_sdk2py's interface config for the simulator's tagged loopback one; returns the simulator's domain."""
    from humanoid_arc_bme.isaac import dds as D             # also preloads $HUMANOID_ARC_DDS_LIB (the 0.10.x libddsc)
    import unitree_sdk2py.core.channel as ch
    ch.ChannelConfigHasInterface = D._CONFIG.format(iface="$__IF_NAME__$", trace="", tag=D.TAG)
    dom = os.environ.get("HUMANOID_ARC_DDS_DOMAIN", "")
    if not dom.isdigit() or int(dom) in (0, 1):
        raise ValueError("sim_loopback needs HUMANOID_ARC_DDS_DOMAIN = the simulator's private domain (not 0 / 1)")
    return int(dom)


class KeysMixin:
    """Operator keys for the runner: push_key() from the supervisor, poll_keys() by the runner (getup_runner's link API)."""

    def _init_keys(self):
        self._keys: queue.SimpleQueue = queue.SimpleQueue()

    def push_key(self, k: str) -> None:
        self._keys.put(k)

    def poll_keys(self) -> list[str]:
        out = []
        while True:
            try:
                out.append(self._keys.get_nowait())
            except queue.Empty:
                return out

    def clear_keys(self) -> None:
        self.poll_keys()


class SupervisorLink(KeysMixin, G.DdsLink):
    def __init__(self, iface: str, domain: int = 0, sim_loopback: bool = False):
        if sim_loopback:
            domain = use_sim_loopback_config()
        self._init_keys()
        self._sonic_q: np.ndarray | None = None
        self._sonic_t: float | None = None
        super().__init__(iface, allow_lowcmd=True, domain=domain)

    def _on_cmd(self, msg):
        n0 = self._foreign
        super()._on_cmd(msg)
        if self._foreign != n0:                              # not one of ours (CRC): SONIC's command
            q = np.array([msg.motor_cmd[i].q for i in range(G.N)], float)
            with self._lock:
                self._sonic_q, self._sonic_t = q, time.monotonic()

    def sonic_cmd(self) -> tuple[np.ndarray | None, float | None]:
        """(q of the newest foreign rt/lowcmd, its arrival time) or (None, None)."""
        with self._lock:
            return self._sonic_q, self._sonic_t
