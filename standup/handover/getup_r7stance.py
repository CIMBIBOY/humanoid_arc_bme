"""Stand-in for handover_sim.py: put the robot directly into the FINAL stance r7 reaches in its own Isaac Lab eval
(policy/logs/eval_r7_traj.npy, last step, env k % 6: pelvis tilt 21-25 deg, right hip yaw -2.4..-2.6 rad, wrists twisted),
root pinned, joint PD hold at that stance with SONIC gains. The pin ends at handover() (the deploy's first command).
Purpose: can SONIC take over a robot standing the way r7 ends up?"""
import numpy as np

import handover_common as HC

TRAJ = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "standup/policy/logs/eval_r7_traj.npy")


class R7Stance:
    n_made = 0

    def __init__(self, api):
        a = np.load(TRAJ)
        e = R7Stance.n_made % a.shape[1]
        R7Stance.n_made += 1
        last = a[-1, e]
        self.z = float(last[2])
        x, y, z, w = (float(v) for v in last[3:7])          # Isaac Lab 3 root_quat_w is x, y, z, w (checked: tilt 21-25 deg)
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        cy, sy = np.cos(-yaw / 2), np.sin(-yaw / 2)           # remove the heading, keep the tilt
        self.quat = np.array([cy * w - sy * z, cy * x - sy * y, cy * y + sy * x, cy * z + sy * w])
        self.q = np.asarray(last[7:36], float)
        self.api, self.done, self.env = api, False, e
        print(f"[r7stance] env {e}: z {self.z:.3f}, right hip yaw {self.q[8]:.2f}", flush=True)

    def step(self, obs):
        if not self.done:
            self.api.teleport_pose(self.q, self.quat, self.z + 0.003)
            self.api.pin(True)
            self.done = True
        return {"q": self.q, "kp": HC.SONIC_KP, "kd": HC.SONIC_KD}

    def handover(self):
        self.api.pin(False)


def make(api):
    return R7Stance(api)
