"""Round 3 harness glue: apply the guard's 'hand_q' (14 Dex3 finger targets) in the MuJoCo sim. gsim.Sim holds the finger joints at 0 with a weak
spring (qfrc_applied, clip 1 Nm); here, while HAND[0] is not None, the same spring pulls to the commanded targets. Class-level patch of gsim.Sim._pd
(nothing in gsim.py is edited; no effect unless install() was called and a guard has set HAND[0]).
HAND[0] is a per-process global: one episode at a time per process (true for mix_h / loop.py pools)."""
import numpy as np
import gsim

HAND = [None]
_installed = [False]


def install():
    if _installed[0]:
        return
    orig = gsim.Sim._pd

    def _pd(self, tgt, ff=None):
        orig(self, tgt, ff)
        h = HAND[0]
        if h is not None:
            d = self.d
            d.qfrc_applied[self.hand_d] = np.clip(2.0 * (h - d.qpos[self.hand_q]) - 0.1 * d.qvel[self.hand_d], -1, 1)
    gsim.Sim._pd = _pd
    _installed[0] = True


class HandGuard:
    """FallGuard wrapper for loop.py: forwards everything, publishes out['hand_q'] to HAND."""
    def __init__(self, g):
        self._g = g
        install()

    def __getattr__(self, k):
        return getattr(self._g, k)

    def step(self, *a, **k):
        out = self._g.step(*a, **k)
        HAND[0] = None if out is None else out.get("hand_q")
        return out

    def reset(self):
        HAND[0] = None
        return self._g.reset()

    def disarm(self):
        HAND[0] = None
        return self._g.disarm()

    def arm(self):
        HAND[0] = None
        return self._g.arm()
