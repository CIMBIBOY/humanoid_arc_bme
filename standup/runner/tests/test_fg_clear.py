"""night/fall/fg_clear.py: signed-distance clearance monitor of the Dex3 hand geoms (round 3 of the fall guard). Needs MuJoCo + the G1 model (GR00T_WBC_DIR)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTED = Path(__file__).resolve().parents[2] / "scripted"
FALL = SCRIPTED / "night" / "fall"
if not (FALL / "fg_clear.py").exists():
    pytest.skip("night/fall/fg_clear.py not present", allow_module_level=True)
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
mujoco = pytest.importorskip("mujoco")
sys.path.insert(0, str(SCRIPTED))
sys.path.insert(0, str(FALL))
try:
    import gsim
    import fg_clear
    SIM = gsim.Sim({"self_collision": True})
except Exception as e:      # model not available on this machine
    pytest.skip("G1 model not available: %r" % (e,), allow_module_level=True)


class Shim:
    """what ClearMon needs from a sim: m, d, is_world."""
    def __init__(self, sim):
        self.m, self.d = sim.m, sim.d
        self.is_world = sim.m.geom_bodyid == 0


def _pose(z):
    m, d = SIM.m, SIM.d
    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = [0, 0, z]
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[SIM.qadr] = gsim.DEFAULT
    mujoco.mj_forward(m, d)


def _lowest_hand_vertex_z():
    cm = fg_clear.ClearMon(Shim(SIM))
    m, d = SIM.m, SIM.d
    z = 9.9
    for g in cm.gh:
        me = m.geom_dataid[g]
        a, n = m.mesh_vertadr[me], m.mesh_vertnum[me]
        v = d.geom_xpos[g] + m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T
        z = min(z, float(v[:, 2].min()))
    return z


def test_floor_distance_matches_the_lowest_hand_vertex():
    cm = fg_clear.ClearMon(Shim(SIM))
    for z in (1.0, 0.6, 0.35):
        _pose(z)
        zmin = _lowest_hand_vertex_z()
        df, ds = cm.measure()
        assert abs(df - min(zmin, cm.cull)) < 2e-3, (z, df, zmin)       # beyond the cull distance the value is capped


def test_hinge_zero_when_clear_and_positive_when_close():
    cm = fg_clear.ClearMon(Shim(SIM), margin=0.03, dt=0.02)
    _pose(1.0)
    for _ in range(10):
        cm.tick(False)
    assert cm.h_floor == 0.0 and cm.h_self == 0.0
    # lower the robot until the lowest hand vertex is 1 cm above the floor: hinge per tick = (0.03 - 0.01) x 0.02
    _pose(1.0)
    z0 = _lowest_hand_vertex_z()
    _pose(1.0 - z0 + 0.01)
    cm.reset()
    cm.tick(False); cm.tick(True)
    assert cm.h_floor == pytest.approx(2 * 0.02 * 0.02, rel=0.1)
    assert cm.h_floor_pre == pytest.approx(0.02 * 0.02, rel=0.1)           # only the tick before the fire counts as pre-fire
    s = cm.summary()
    assert s["h_post"] == pytest.approx(0.02 * 0.02, rel=0.1)
    assert 0.0 < s["dmin"] < 0.02


def test_self_pairs_exclude_hand_hand_same_body_and_world():
    cm = fg_clear.ClearMon(Shim(SIM))
    m = SIM.m
    assert len(cm.pairs_self) > 500
    for h, g in cm.pairs_self[::97]:
        assert m.geom_bodyid[h] != m.geom_bodyid[g]
        assert not cm.hb[m.geom_bodyid[g]] and m.geom_bodyid[g] != 0
