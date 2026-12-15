"""Stand-in for the v3 deploy test in handover_sim.py: trials 0-4 = teleport to SONIC's default stance (getup_teleport.py);
trial 5 onward = r7's twisted final stance (getup_r7stance.py, right hip yaw -2.4 rad > 1 rad), which the v3 deploy must
REFUSE at the gate (exit 3, no command sent; the harness keeps holding the robot)."""
import getup_r7stance
import getup_teleport

_n = [0]


def make(api):
    k = _n[0]
    _n[0] += 1
    return getup_teleport.make(api) if k < 5 else getup_r7stance.make(api)
