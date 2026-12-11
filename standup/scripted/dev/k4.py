import numpy as np
from explore import pose
from k3 import G, L, A, B, C, D
S1 = pose(np.zeros(29), both_knee=2.8, both_ankle_pitch=-0.7, both_hip_pitch=-2.3, waist_pitch=0.24, both_shoulder_pitch=-1.5, both_elbow=1.0, both_shoulder_roll=0.25)
S2 = pose(S1, both_knee=2.3, both_hip_pitch=-2.0)
S3 = pose(S1, both_knee=1.6, both_ankle_pitch=-0.6, both_hip_pitch=-1.3, waist_pitch=0.1, both_shoulder_pitch=-1.0)
from gsim import DEFAULT
GL = G.copy(); GL[:12] = 2.0
KEYS = [(1.5, A, G), (3.0, B, G), (5.0, C, G), (7.0, D, G), (9.5, S1, GL), (10.5, S1, GL), (12.5, S2, GL), (14.5, S3, GL), (16.5, DEFAULT, GL), (18.0, DEFAULT, GL)]
