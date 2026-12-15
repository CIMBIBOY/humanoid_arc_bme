import numpy as np
from explore import pose
L = pose(np.zeros(29), both_shoulder_roll=0.15, both_elbow=0.2)
A = pose(L, both_hip_pitch=-0.9, both_knee=1.8, both_ankle_pitch=-0.3, both_elbow=1.5)
B = pose(A, both_shoulder_pitch=0.9, both_hip_pitch=-1.4, waist_pitch=0.24)
KEYS = [(1.5, A), (2.0, A), (4.0, B)]
