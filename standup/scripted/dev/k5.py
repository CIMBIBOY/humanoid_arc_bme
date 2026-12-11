import numpy as np
from explore import pose
from k3 import G, L, A, B, C, D
from k4 import S1, S2, S3
from gsim import DEFAULT
GL = G.copy(); GL[:12] = 2.0
E = pose(D, both_knee=2.6, both_hip_pitch=-2.2, both_ankle_pitch=-0.6)
F = pose(E, both_hip_pitch=-2.5, waist_pitch=0.24, both_shoulder_pitch=1.8, both_elbow=1.5, both_knee=2.8, both_ankle_pitch=-0.75)
KEYS = [(1.5, A, G), (3.0, B, G), (5.0, C, G), (7.0, D, G), (9.0, E, GL), (11.0, F, GL), (12.0, F, GL), (14.0, S1, GL), (15.0, S1, GL), (17.0, S2, GL), (19.0, S3, GL), (21, DEFAULT, GL), (22.0, DEFAULT, GL)]
