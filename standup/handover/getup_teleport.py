"""Trivial get-up stand-in for handover_sim.py: on its first step it teleports the robot to SONIC's default stance and pins the root
(an ideal get-up controller that balances perfectly), commanding a joint PD hold at the default angles with SONIC's gains. The pin ends
at handover() (the harness calls it at the deploy's first rt/lowcmd). A real get-up policy replaces this with commands only."""

import handover_common as HC


class TeleportGetUp:
    def __init__(self, api):
        self.api, self.done = api, False

    def step(self, obs):
        if not self.done:
            self.api.teleport_standing(HC.SONIC_DEFAULT)
            self.api.pin(True)
            self.done = True
        return {"q": HC.SONIC_DEFAULT, "kp": HC.SONIC_KP, "kd": HC.SONIC_KD}

    def handover(self):
        self.api.pin(False)


def make(api):
    return TeleportGetUp(api)
