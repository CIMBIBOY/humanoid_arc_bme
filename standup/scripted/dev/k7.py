import numpy as np
from explore import pose
from k3 import G, L, A, B, C, D
from k6 import D2, D3
from gsim import DEFAULT
GL = G.copy(); GL[:12] = 2.0
E = pose(D3, both_knee=2.8, both_hip_pitch=-2.3, both_ankle_pitch=-0.8, both_hip_roll=0.4, both_shoulder_pitch=-0.6)
E2 = pose(E, both_hip_pitch=-2.5, both_shoulder_pitch=-1.6, both_shoulder_roll=0.0, both_elbow=1.4)
F = pose(E2, both_knee=2.5, both_ankle_pitch=-0.85)
S2 = pose(F, both_knee=2.0, both_hip_pitch=-2.0, both_ankle_pitch=-0.75, both_hip_roll=0.25)
S3 = pose(F, both_knee=1.4, both_hip_pitch=-1.2, both_ankle_pitch=-0.55, both_hip_roll=0.1, waist_pitch=0.15, both_shoulder_pitch=-1.0)
KEYS = [(1.5, A, G), (3.0, B, G), (5.0, C, G), (7.0, D, G), (9.0, D2, GL), (10.5, D3, GL), (13.0, E, GL), (14.0, E2, GL), (16.0, F, GL), (18.0, S2, GL), (20.0, S3, GL), (22, DEFAULT, GL), (23.0, DEFAULT, GL)]
