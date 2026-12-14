"""night/fall_obj: held object (0.3 kg box welded to the right hand) + the object-aware fall-guard spec. Needs MuJoCo + the G1 model (GR00T_WBC_DIR); CPU only."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTED = Path(__file__).resolve().parents[2] / "scripted"
OBJD = SCRIPTED / "night" / "fall_obj"
if not (OBJD / "objlib.py").exists():
    pytest.skip("night/fall_obj/objlib.py not present", allow_module_level=True)
os.environ.setdefault("GR00T_WBC_DIR", "/home/satiadmin/isaacsim/GR00T-WholeBodyControl")
os.environ.setdefault("GSIM_SELFCOL", "1")
mujoco = pytest.importorskip("mujoco")
sys.path.insert(0, str(SCRIPTED))
sys.path.insert(0, str(OBJD))
try:
    import objlib as O
    import fall_guard as FG
    ITEM = O.build_item_obj(501, 0, 250)
except Exception as e:      # model / plans not available on this machine
    pytest.skip("G1 model or plans not available: %r" % (e,), allow_module_level=True)

SPEC = OBJD / "final_spec_obj.json"


def test_spec_loads():
    spec = json.loads(SPEC.read_text())
    g = FG.FallGuard(cfg=spec.get("cfg"), poses=spec.get("poses"))
    assert len(g.poses) == 8 and all(p.shape == (29,) and np.isfinite(p).all() for p in g.poses)
    for p in g.poses:
        assert np.abs(p).max() < 4.0         # radians (the guard clips to the joint range at run time)
    assert np.isfinite(np.asarray(g.cfg["class_gains"], float)).all()


def test_object_is_welded_and_stable():
    assert ITEM is not None
    ep = ITEM[0]
    sim = ep.sim
    err, z = O.obj_state(sim)
    assert err < 0.01 and np.isfinite(z)          # the box sits in the hand (weld error < 1 cm), at the carry height
    assert 0.5 < z < 0.95
    m = sim.m
    assert abs(m.body(O.OBJ_BODY).mass[0] - O.OBJ_MASS) < 1e-6
    assert np.isfinite(sim.d.qpos).all() and np.isfinite(sim.d.qvel).all()


def test_guard_step_and_no_nan():
    ep, kind, snap, plan = ITEM
    spec = json.loads(SPEC.read_text())
    g = FG.FallGuard(cfg=spec["cfg"], poses=spec["poses"], com_b=np.asarray(plan["com_b"][-1]), e_nom=np.asarray(plan["e_ref"][-1]))
    sim = ep.sim
    mujoco.mj_copyData(sim.d, sim.m, snap["d0"])
    g.reset()
    outs = 0
    for _ in range(60):                           # standing: the guard stays armed and silent
        q, dq, quat, gyro = ep.meas()
        out = g.step(float(sim.d.time), q, dq, quat, gyro)
        assert out is None
        cmd = ep.stand.step_cmd(float(sim.d.time), q, dq, quat, gyro)
        ep.world.tick(cmd["q"], cmd["kp"], cmd["kd"])
    assert np.isfinite(sim.d.qpos).all()
    # a forced fire (backward tilt): the reflex output is finite and the sim keeps running
    t = float(sim.d.time)
    quat = np.array([np.cos(0.2), 0.0, -np.sin(0.2), 0.0])
    q, dq, _, gyro = ep.meas()
    out = g._fire(t, q, quat, np.array([0.0, -1.0, 0.0]), None if False else __import__("balance").quat_to_rot(quat), np.zeros(2), np.array([-0.3, 0.0]), q, "test")
    assert out is not None and np.isfinite(out["q"]).all() and np.isfinite(out["kp"]).all() and np.isfinite(out["kd"]).all()
    for _ in range(30):
        ep.world.tick(out["q"], out["kp"], out["kd"])
    assert np.isfinite(sim.d.qpos).all() and np.isfinite(sim.d.qvel).all()


def test_walk_event_and_monitor():
    ep, kind, snap, plan = ITEM
    O.WALK[0] = 1
    try:
        ev, prog = O.make_walk_event(ep, "walk_push")
    finally:
        O.WALK[0] = 0
    assert prog is not None and prog.T_total > 1.0 and np.isfinite(ev["t_end"]) and ev["t_dist"] > 0
    mon = ep.mon_new()
    assert mon.t_obj == 0.0 and hasattr(mon, "t_tilt15")
    ep.stand.stop_step(); ep.sim.effects = []
