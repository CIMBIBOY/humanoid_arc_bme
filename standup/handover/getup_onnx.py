"""The get-up policy (standup_overnight/policy, README 'Policy interface') as a handover_sim.py plug-in. Uses only what rt/lowstate
carries (IMU quaternion + gyro, joint q/dq); returns PD commands with SONIC's gains. Policy file: env GETUP_POLICY (default
policy/onnx/standup.onnx; a TorchScript .pt also works). Factory: getup_onnx.py:make"""

from __future__ import annotations

import os
import sys

import numpy as np

POL = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "standup/policy")
sys.path.insert(0, POL)
from standup import robot_params as P  # noqa: E402

LYING_Q = np.array(P.LYING_ANGLES, float)


def _load(path: str):
    if path.endswith(".onnx"):
        try:
            if os.environ.get("ARC_ORT_PYDEPS"):
                sys.path.insert(0, os.environ["ARC_ORT_PYDEPS"])      # optional: a directory with onnxruntime for this python
            import onnxruntime as ort
            s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            name = s.get_inputs()[0].name
            return lambda o: s.run(None, {name: o[None]})[0][0]
        except Exception as e:  # noqa: BLE001
            print("GETUP_ONNX onnxruntime unavailable, using onnx.reference:", repr(e), flush=True)
            import onnx
            from onnx.reference import ReferenceEvaluator
            ev = ReferenceEvaluator(onnx.load(path))
            name = ev.input_names[0]
            return lambda o: ev.run(None, {name: o[None]})[0][0]
    import torch
    pol = torch.jit.load(path)
    return lambda o: pol(torch.from_numpy(o)[None]).detach().numpy()[0]


def _rot(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class OnnxGetUp:
    lying_q = LYING_Q

    def __init__(self, api, path: str | None = None):
        self.api = api
        self.pol = _load(path or os.environ.get("GETUP_POLICY", POL + "/onnx/standup.onnx"))
        self.default = np.array(P.DEFAULT_ANGLES, float)
        self.kp, self.kd = np.array(P.KP, float), np.array(P.KD, float)
        lim = api.joint_limits()                       # (29, 2) motor order, from the simulated robot (URDF limits)
        self.lo, self.hi = lim[:, 0] + 0.02, lim[:, 1] - 0.02
        self.prev, self.last_a, self.hist = None, np.zeros(29), None

    def step(self, obs):
        q, dq = np.asarray(obs["q"], float), np.asarray(obs["dq"], float)
        if self.prev is None:
            self.prev = q.copy()                       # target_prev = measured q at start
        g = _rot(obs["quat"]).T @ np.array([0.0, 0.0, -1.0])
        f = [np.asarray(obs["gyro"], float) * 0.25, g, q - self.default, dq * 0.05, self.last_a.copy()]
        if self.hist is None:
            self.hist = [[x.copy() for _ in range(P.HISTORY)] for x in f]
        else:
            self.hist = [h[1:] + [x] for h, x in zip(self.hist, f)]
        o = np.concatenate([np.concatenate(h) for h in self.hist]).astype(np.float32)
        a = np.clip(np.asarray(self.pol(o), float), -P.ACTION_CLIP, P.ACTION_CLIP)
        tgt = self.prev + P.ACTION_EMA * (self.default + P.ACTION_SCALE * a - self.prev)
        tgt = np.clip(tgt, self.lo, self.hi)
        self.prev, self.last_a = tgt, a
        return {"q": tgt, "kp": self.kp, "kd": self.kd}


def make(api):
    return OnnxGetUp(api)
