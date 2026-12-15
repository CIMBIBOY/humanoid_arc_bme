import numpy as np
from explore import pose
G = np.ones(29); G[15:29] = 3.0; G[[20,21,27,28]] = 1.0
L = pose(np.zeros(29), both_shoulder_roll=0.15, both_elbow=0.2)
A = pose(L, both_hip_pitch=-0.5, both_knee=0.8, both_ankle_pitch=-0.3, both_elbow=0.0, both_shoulder_roll=0.25)
B = pose(A, both_shoulder_pitch=1.4, both_elbow=-0.2)          # prop on elbows
C = pose(B, both_hip_pitch=-1.2, waist_pitch=0.24, both_elbow=0.6, both_shoulder_pitch=1.6)
D = pose(C, both_hip_pitch=-1.6, both_elbow=1.3, both_shoulder_pitch=1.2)
KEYS = [(1.5, A, G), (3.0, B, G), (5.0, C, G), (7.0, D, G), (8.0, D, G)]
