"""UNTESTED (written 2026-12-11 on a machine without Isaac; see CAMPAIGN.md): get-up stand-in for handover_sim.py / handover_rand.py
that teleports the robot to a RANDOM standing pose inside the hand-over gate region, root pinned until the deploy's first command,
joint PD hold at that pose with SONIC's gains (as getup_teleport.py, which always uses the exact default stance).

Per trial k the pose is SONIC's default plus, drawn from env SWITCH_SEED + k:
  * knees +U(0, 0.12) rad with hip pitch and ankle pitch -half of it (feet stay flat; gate: leg error <= 0.15 rad),
  * forward lean U(0, 2.8) deg of the root with the ankle pitch compensating (gate: tilt <= 3 deg),
  * arms +-0.10 rad and waist yaw +-0.05 rad (the gate does not check these, see SWITCH_REVIEW S1).
Joint velocities are zero (the harness API cannot set them); the deploy sees the pose through the real rt/lowstate."""
import math
import os

import numpy as np

import handover_common as HC

_n = [0]


class TeleportRand:
    def __init__(self, api):
        self.api, self.done = api, False
        k = _n[0]
        _n[0] += 1
        rng = np.random.default_rng(int(os.environ.get("SWITCH_SEED", "1")) + k)
        q = HC.SONIC_DEFAULT.copy()
        kn = rng.uniform(0.0, 0.12)
        for kk, h, a in ((3, 0, 4), (9, 6, 10)):
            q[kk] += kn
            q[h] -= kn / 2
            q[a] -= kn / 2
        self.pitch = math.radians(rng.uniform(0.0, 2.8))
        q[4] -= self.pitch
        q[10] -= self.pitch
        q[15:29] += rng.uniform(-0.10, 0.10, 14)
        q[12] += rng.uniform(-0.05, 0.05)
        self.q = q
        print(f"[teleport_rand] trial {k}: knee +{kn:.3f} rad, lean {math.degrees(self.pitch):.2f} deg", flush=True)

    def step(self, obs):
        if not self.done:
            self.api.teleport_standing(self.q, self.pitch)
            self.api.pin(True)
            self.done = True
        return {"q": self.q, "kp": HC.SONIC_KP, "kd": HC.SONIC_KD}

    def handover(self):
        self.api.pin(False)


def make(api):
    return TeleportRand(api)
