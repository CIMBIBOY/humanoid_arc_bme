import sys, json, uuid
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / "standup/scripted/night/isaac_getup"))
from pathlib import Path
from ig_client import Pool
cases = {
 "hands_meet_1": {15: -1.57, 22: -1.57, 16: -0.5, 23: 0.5},
 "hands_meet_2": {15: -1.57, 22: -1.57, 16: -0.8, 23: 0.8},
 "hands_meet_3": {15: -1.57, 22: -1.57, 16: -1.2, 23: 1.2},
 "thigh_vs_thigh": {1: 0.0, 7: 0.0, 0: -0.2, 6: -1.0, 8: 0.0, 2: 1.2, 3: 0.3},
 "floor_check_standing": {},
 "free_zero_pose": {},
 "L_arm_into_torso": {16: -1.4},
 "R_arm_into_torso": {23: 1.4},
 "hands_cross_forward": {15: -1.4, 22: -1.4, 18: 1.4, 25: 1.4, 16: -0.9, 23: 0.9},
 "forearms_through_each_other": {15: -1.0, 22: -1.0, 16: -0.5, 23: 0.5, 18: 1.5, 25: 1.5},
 "arm_forward_vs_raised_thigh": {0: -1.5, 3: 1.5, 15: -1.2, 18: 0.2},
 "knees_to_chest_vs_arms": {0: -2.0, 6: -2.0, 3: 2.0, 9: 2.0, 15: -0.6, 22: -0.6, 18: 1.0, 25: 1.0},
 "L_hand_to_R_shoulder": {15: -1.2, 16: -1.5, 18: 1.2},
}
p = Pool([])
r = p._one(Path(sys.argv[1]), {"id": uuid.uuid4().hex[:10], "selftest": cases})
print(json.dumps(r, indent=1))
