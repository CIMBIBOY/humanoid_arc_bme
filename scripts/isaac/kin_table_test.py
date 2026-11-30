"""Which way moves a kinematic table in the physics view? (set_world_poses vs set_kinematic_targets, before/after a step)"""
import sys, os, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from humanoid_arc_bme.isaac.app import make_app
app = make_app("kin_table_test")
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.core.prims import RigidPrim
from pxr import UsdPhysics
w = World(physics_dt=1/200, rendering_dt=1/200, stage_units_in_meters=1.0)
t = DynamicCuboid("/World/T", position=np.array([0., 0., 1.]), scale=np.array([.6, .6, .1]), mass=100.0)
UsdPhysics.RigidBodyAPI(t.prim).GetKinematicEnabledAttr().Set(True)
t2 = DynamicCuboid("/World/T2", position=np.array([3., 0., 1.]), scale=np.array([.6, .6, .1]), mass=100.0)
UsdPhysics.RigidBodyAPI(t2.prim).GetKinematicEnabledAttr().Set(True)
w.reset()
rp, rp2 = RigidPrim("/World/T"), RigidPrim("/World/T2"); rp.initialize(); rp2.initialize()
out = {}
def rd(r): return np.asarray(r.get_world_poses()[0][0]).round(3).tolist()
rp.set_world_poses(np.array([[0.5, 0.2, 1.0]]), np.array([[1., 0, 0, 0]]))
out["A_set_world_poses_immediate"] = rd(rp)
for _ in range(5): w.step(render=False)
out["A_after_5_steps"] = rd(rp)
for _ in range(100): w.step(render=False)
out["A_after_105_steps"] = rd(rp)
rp2.set_world_poses(np.array([[3.5, 0.2, 1.0]]), np.array([[1., 0, 0, 0]]))
tg = np.array([[3.5, 0.2, 1.0, 0, 0, 0, 1.0]])
try:
    rp2._physics_view.set_kinematic_targets(tg.astype(np.float32), np.array([0], dtype=np.int32))
    out["B_kin_targets_ok"] = True
except Exception as e:
    out["B_kin_targets_ok"] = repr(e)
for _ in range(5): w.step(render=False)
out["B_after_5_steps"] = rd(rp2)
for _ in range(100): w.step(render=False)
out["B_after_105_steps"] = rd(rp2)
print("KIN", json.dumps(out), flush=True)
app.close()
