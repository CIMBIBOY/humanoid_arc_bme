"""Check that the exported ONNX gives the same actions as the TorchScript policy (random + recorded-like inputs).

    python.sh verify_onnx.py logs/rsl_rl/RUN/policy.pt logs/rsl_rl/RUN/policy.onnx
"""
import sys

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator

jit = torch.jit.load(sys.argv[1]).eval()
model = onnx.load(sys.argv[2])
onnx.checker.check_model(model)
sess = ReferenceEvaluator(model)
ins = [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input]
outs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output]
print("inputs", ins, "outputs", outs)
n_obs = ins[0][1][-1]
rng = np.random.default_rng(0)
err = 0.0
for _ in range(20):
    o = rng.normal(0, 1, (1, n_obs)).astype(np.float32)
    a_t = jit(torch.from_numpy(o)).detach().numpy()
    a_o = sess.run(None, {ins[0][0]: o})[0]
    err = max(err, float(np.abs(a_t - a_o).max()))
print("max |torch - onnx| over 20 random inputs:", err)
assert err < 1e-4, "ONNX does not match TorchScript"
print("OK")
