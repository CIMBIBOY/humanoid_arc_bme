import numpy as np
from explore import pose
from k3 import G, L, A, B, C, D
from k4 import S1, S2, S3
from gsim import DEFAULT
GL = G.copy(); GL[:12] = 2.0
D2 = pose(D, both_hip_pitch=-2.0, both_knee=0.6, waist_pitch=0.24, both_shoulder_pitch=1.4, both_elbow=1.4)
D3 = pose(D2, both_hip_pitch=-2.2, both_shoulder_pitch=-0.8, both_elbow=1.2, both_wrist_pitch=0.0)
E = pose(D3, both_knee=2.8, both_hip_pitch=-2.5, both_ankle_pitch=-0.8, both_shoulder_pitch=-1.5)
KEYS = [(1.5, A, G), (3.0, B, G), (5.0, C, G), (7.0, D, G), (9.0, D2, GL), (10.5, D3, GL), (13.0, E, GL), (14.0, E, GL), (16.0, S1, GL), (18.0, S2, GL), (20.0, S3, GL), (22, DEFAULT, GL), (23.0, DEFAULT, GL)]
