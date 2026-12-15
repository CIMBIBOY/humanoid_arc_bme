"""Hand-over harness adapter for policies trained with robot_params.TARGET_LIMITS (r9 on): the hand-over agent's
getup_onnx.OnnxGetUp (unchanged) plus the narrowed joint-target ranges (hip yaw +-0.6, waist yaw +-0.5, waist
roll/pitch +-0.25).   handover_sim.py ... --getup standup/policy/getup_onnx_tl.py:make
"""
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "standup/handover"))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "standup/policy"))
import getup_onnx  # noqa: E402
from standup import robot_params as P  # noqa: E402


class OnnxGetUpTL(getup_onnx.OnnxGetUp):
    def __init__(self, api, path=None):
        super().__init__(api, path)
        for n, (lo, hi) in P.TARGET_LIMITS.items():
            k = P.JOINTS.index(n)
            self.lo[k], self.hi[k] = max(self.lo[k], lo), min(self.hi[k], hi)


def make(api):
    return OnnxGetUpTL(api)
