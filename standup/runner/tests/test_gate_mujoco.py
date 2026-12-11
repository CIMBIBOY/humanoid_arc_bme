"""MuJoCo evidence for the gate (needs mujoco and the SONIC model: GR00T_WBC_DIR; skipped otherwise).
  * the runner's FK against the collision geometry's true pelvis height (b4: which FK is right),
  * the scripted get-up v9's end state against the gate tolerances (S1: the new arm/waist limits must not refuse a good get-up)."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import getup_runner as g
from conftest import RUNNER_DIR

STANDUP = RUNNER_DIR.parent
mujoco = pytest.importorskip("mujoco")
WBC = Path(os.environ.get("GR00T_WBC_DIR", "/var/lib/sim-cache/work/GR00T-WholeBodyControl"))
if not (WBC / "motionbricks/assets/skeletons/g1/g1_29dof_with_hand.xml").exists():
    pytest.skip("SONIC g1 model not present (GR00T_WBC_DIR)", allow_module_level=True)
sys.path.insert(0, str(STANDUP / "scripted"))
sys.path.insert(0, str(STANDUP / "policy"))
sys.path.insert(0, str(STANDUP / "handover"))
os.environ.setdefault("GR00T_WBC_DIR", str(WBC))
from gsim import Sim  # noqa: E402


def test_runner_fk_height_is_within_7mm_below_the_collision_geometry():
    sim = Sim({})
    m, d = sim.m, mujoco.MjData(sim.m)
    geoms = [i for i in range(m.ngeom) if m.geom_contype[i] in (2, 3) and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH]

    def truth(q, quat):
        d.qpos[:] = 0
        d.qpos[3:7] = quat
        d.qpos[sim.qadr] = q
        mujoco.mj_kinematics(m, d)
        zmin = min((m.mesh_vert[m.mesh_vertadr[m.geom_dataid[i]]:m.mesh_vertadr[m.geom_dataid[i]] + m.mesh_vertnum[m.geom_dataid[i]]]
                    @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i])[:, 2].min() for i in geoms)
        return d.xpos[sim.pelvis][2] - zmin

    rng = np.random.default_rng(0)
    for a in (0.05, 0.15):
        err = []
        for _ in range(120):
            q = g.SONIC_DEFAULT.copy()
            q[:12] += rng.uniform(-a, a, 12)
            p, r = (math.radians(rng.uniform(-3, 3)) for _ in range(2))
            quat = np.array([math.cos(p / 2) * math.cos(r / 2), math.cos(p / 2) * math.sin(r / 2),
                             math.sin(p / 2) * math.cos(r / 2), -math.sin(p / 2) * math.sin(r / 2)])
            err.append(g.estimate_height(q, quat)[0] - truth(q, quat))
        err = np.array(err) * 1e3
        assert -7.5 < err.min() and err.max() < 0.5, (a, err.min(), err.max())      # measured -6.5 .. -0.1 mm at +-0.15 rad


def test_scripted_end_state_is_far_inside_the_gate_tolerances():
    """N = 12 (the full N = 200 run is handover/gate_stats.py + gate_analyse.py: 184 reached the gate, legs <= 0.052, waist <= 0.018,
    arms <= 0.058 rad at the gate, every one of them accepted)."""
    import gate_stats
    import gate_analyse
    import tempfile
    rows = [gate_stats.episode((7, k, c, y)) for k, (c, y) in enumerate(gate_stats.conditions(7, 12))]
    flat = {"n": len(rows)}
    for i, r in enumerate(rows):
        for k, v in r.items():
            flat[f"e{i:04d}_{k}"] = v
    with tempfile.TemporaryDirectory() as td:
        np.savez(Path(td) / "s.npz", **flat)
        o = gate_analyse.analyse(Path(td) / "s.npz")
    assert o["no_gate"] == 0 and len(o["gate"]) >= 9
    for x in o["gate"]:
        assert x["leg"] < 0.1 and x["waist"] < 0.05 and x["arm"] < 0.1, x
