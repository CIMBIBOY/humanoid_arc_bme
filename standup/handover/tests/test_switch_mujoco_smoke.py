"""Smoke test of switch_mujoco.py (the MuJoCo model of the switch): 2 trials of each mode run, the gate opens through the real
runner (mode A) / the runner's FinishedCheck (mode B), the deploy model starts, and the model reproduces the known facts:
the pure PD hold topples a free G1 in about 1 s (PROTOCOL section 0) and the state at CONTROL is inside the Isaac go limits."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

H = Path(__file__).resolve().parents[1]
WBC = Path(os.environ.get("GR00T_WBC_DIR", "/var/lib/sim-cache/work/GR00T-WholeBodyControl"))
pytestmark = pytest.mark.skipif(not (WBC / "motionbricks/assets/skeletons/g1/g1_29dof_with_hand.xml").exists(), reason="G1 model not present")
pytest.importorskip("mujoco")


@pytest.mark.parametrize("mode", ["A", "B"])
def test_switch_model_runs(tmp_path, mode):
    out = tmp_path / "o.json"
    env = {**os.environ, "GSIM_SELFCOL": "1", "OMP_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, str(H / "switch_mujoco.py"), "--mode", mode, "--n", "2", "--seed", "1000", "--out", str(out)],
                       capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    sw = [t for t in json.load(open(out))["trials"] if t.get("outcome") == "switched"]
    assert sw, "no trial reached the gate"
    for t in sw:
        assert t["tilt_at_control"] < 10.0 and t["z_drop_at_control_cm"] < 5.0
        assert t["fell"] and 0.5 < t["t_fall_s"] < 1.6          # a PD hold alone cannot keep a free G1 up (the policy is not modelled)
