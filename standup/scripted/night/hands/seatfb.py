"""experiment: seated-phase pelvis-pitch feedback on waist pitch (Player subclass for the harness). Reference = pelvis pitch table from nominal rollouts of the unedited plan."""
import sys; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[4] / 'standup/scripted/night/hands'))
import numpy as np, math
import player_core as PC
from player_core import Player
def make_cls(pitch_ref, t0=2.6, t1=9.0, k=0.01, cap=0.3, ramp=0.3):
    class SeatPlayer(Player):
        def step(self, t, q, dq, quat, gyro):
            cmd = super().step(t, q, dq, quat, gyro)
            if cmd['abort'] or not (t0 <= t <= t1): return cmd
            R = PC.quat_to_rot(quat)
            pitch = math.degrees(math.asin(-np.clip(R[2, 0], -1, 1)))
            i = min(int(round(t / 0.02)), len(pitch_ref) - 1)
            w = min(1.0, (t - t0) / ramp, (t1 - t) / ramp)
            corr = float(np.clip(k * (pitch_ref[i] - pitch), -cap, cap)) * w
            tgt = cmd['q'].copy(); tgt[14] += corr; cmd = dict(cmd); cmd['q'] = tgt
            return cmd
    return SeatPlayer
