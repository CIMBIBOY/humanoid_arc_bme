import numpy as np
from explore import pose
from gsim import DEFAULT
L = np.zeros(29)
L = pose(L, both_shoulder_roll=0.15, both_elbow=0.2)
KEYS = [
 (1.0, pose(L, both_shoulder_pitch=0.0, both_elbow=0.0)),
 (3.0, pose(L, both_hip_pitch=-1.5, waist_pitch=0.24, both_shoulder_pitch=-0.5)),
]
GAIN = np.ones(29)*1.0
