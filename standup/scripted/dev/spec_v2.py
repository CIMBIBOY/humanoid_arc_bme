from spec_v1 import *
W = float(os.environ.get("W", 0.45))
PATH = json.load(open(os.path.join(HERE, "dev/path_w45.json")))
D2 = list(S.D2); D2[4] = W
D3 = list(S.D3); D3[4] = W
SQ = [-2.5, 0.0, 2.8, -0.7, W, -1.5, 0.25, 1.4, 0.0]
KEYS = [(t, q, g, "situp", False) for (t, q, g) in S.stage1_keys()] + [
    (9.0, sym_pose(D2), GL, "lean", False), (10.5, sym_pose(D3), GL, "lean", False),
    (10.5 + T_TUCK, sym_pose(SQ), GL, "tuck", False), (11.5 + T_TUCK, sym_pose(SQ), GL, "tuck", False),
    (12.5 + T_TUCK, sym_pose(PATH[0]), GL, "lift", True)]
t = 12.5 + T_TUCK
for k in (2, 4, 6):
    t += T_RISE
    KEYS.append((t, sym_pose(PATH[k]), GL, "rise", True))
KEYS.append((t + T_RISE, DEFAULT.copy(), GL, "rise", True))
KEYS.append((t + T_RISE + 1.0, DEFAULT.copy(), GL, "stand", True))
