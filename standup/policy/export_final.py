"""Copy a trained run's policy to onnx/standup.onnx (single file, normaliser inside) + standup.pt + standup_meta.json,
and check ONNX == TorchScript.

    python.sh export_final.py logs/rsl_rl/RUN [--tag NOTE]
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from standup import robot_params as P  # noqa: E402

run = Path(sys.argv[1])
tag = sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--tag" else ""
out = HERE / "onnx"
out.mkdir(exist_ok=True)
m = onnx.load(str(run / "policy.onnx"))  # pulls in policy.onnx.data
onnx.save(m, str(out / "standup.onnx"), save_as_external_data=False)
shutil.copy(run / "policy.pt", out / "standup.pt")
jit = torch.jit.load(str(out / "standup.pt")).eval()
sess = ReferenceEvaluator(onnx.load(str(out / "standup.onnx")))
rng = np.random.default_rng(0)
err = 0.0
for _ in range(20):
    o = rng.normal(0, 1, (1, 465)).astype(np.float32)
    err = max(err, float(np.abs(jit(torch.from_numpy(o)).detach().numpy() - sess.run(None, {"obs": o})[0]).max()))
assert err < 1e-4, err
meta = {
    "source_run": str(run), "checkpoint_note": tag, "onnx_vs_torch_max_err": err,
    "input": "obs [1,465] float32, term-major history (5 frames oldest->newest) of: ang_vel_body*0.25 (3), "
             "gravity_body (3), q-q0 (29), dq*0.05 (29), last clipped action (29)",
    "output": "actions [1,29], hardware joint order",
    "joint_order": P.JOINTS, "q0_default_angles": P.DEFAULT_ANGLES, "kp": P.KP, "kd": P.KD,
    "effort_limit_Nm": P.EFFORT, "velocity_limit_rad_s": P.VELOCITY,
    "control_dt_s": P.CONTROL_DT, "action_scale": P.ACTION_SCALE, "action_clip": P.ACTION_CLIP,
    "action_ema": P.ACTION_EMA,
    "target_rule": "a=clip(out,-5,5); tgt = tgt_prev + EMA*(q0 + 0.5*a - tgt_prev); tgt=clip(tgt, lower+0.02, upper-0.02); "
                   "tgt_prev at start = measured q; then clip to TARGET_LIMITS (if present)",
    "target_limits_extra": getattr(P, "TARGET_LIMITS", {}),
}
json.dump(meta, open(out / "standup_meta.json", "w"), indent=1)
print("exported", out / "standup.onnx", "max err", err)
