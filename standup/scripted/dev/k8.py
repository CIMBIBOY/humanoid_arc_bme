import numpy as np
from explore import pose
from k3 import G, L, A, B, C, D
from k6 import D2, D3
from gsim import DEFAULT
GL = G.copy(); GL[:12] = 2.0
H = pose(D3, both_knee=2.6, both_hip_pitch=-2.3, both_ankle_pitch=-0.7, both_hip_roll=0.35, both_shoulder_pitch=-0.7, both_elbow=1.5, both_shoulder_roll=0.1)
I = pose(H, both_knee=2.2, both_ankle_pitch=-0.85, both_hip_pitch=-2.45, both_shoulder_pitch=-1.0)
J1 = pose(I, both_knee=2.0, both_hip_pitch=-2.1, both_ankle_pitch=-0.8, both_hip_roll=0.25, both_shoulder_pitch=-1.4, both_elbow=1.2)
S3 = pose(J1, both_knee=1.4, both_hip_pitch=-1.2, both_ankle_pitch=-0.55, both_hip_roll=0.1, waist_pitch=0.15, both_shoulder_pitch=-1.0)
KEYS = [(1.5, A, G), (3.0, B, G), (5.0, C, G), (7.0, D, G), (9.0, D2, GL), (10.5, D3, GL), (12.5, H, GL), (13.5, H, GL), (15.5, I, GL), (16.5, I, GL), (18.5, J1, GL), (20.5, S3, GL), (22.5, DEFAULT, GL), (24.0, DEFAULT, GL)]
