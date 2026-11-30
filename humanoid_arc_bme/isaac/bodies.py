"""Scene bodies read and moved through the PhysX tensor view.

`make_app` switches PhysX write-back to USD off (isaac/app.py fast_physics_io), so `DynamicCuboid.get_world_pose()` (an Isaac-API read of USD/Fabric)
returns the pose the object was last SET to, however far it has moved or fallen since (measured 2026-11-26: free fall of 0.8 m read as 0.000 m).
Every `object_moved_m`, lift and place score taken from it before that date is therefore void. TensorBody keeps the same method names but reads and
writes the physics view (`isaacsim.core.prims.RigidPrim`), created on first use, so it must first be used after `world.reset()`.
"""

from __future__ import annotations

import numpy as np


class TensorBody:
    def __init__(self, obj, kinematic: bool = False):
        self._obj = obj
        self._kin = kinematic
        self._rp = None

    @property
    def rp(self):
        if self._rp is None:
            from isaacsim.core.prims import RigidPrim
            self._rp = RigidPrim(self._obj.prim_path)
            self._rp.initialize()
        return self._rp

    def get_world_pose(self):
        p, q = self.rp.get_world_poses()
        return np.asarray(p[0], float), np.asarray(q[0], float)

    def set_world_pose(self, position, orientation=None):
        if orientation is None:
            orientation = self.get_world_pose()[1]
        pos, quat = np.asarray(position, float)[None], np.asarray(orientation, float)[None]
        self.rp.set_world_poses(pos, quat)
        if self._kin:      # a kinematic body's set_world_poses is undone at the next step (measured, scripts/isaac/kin_table_test.py): it follows kinematic targets
            tg = np.concatenate([pos, quat[:, 1:], quat[:, :1]], axis=1).astype(np.float32)        # (x y z, qx qy qz qw)
            self.rp._physics_view.set_kinematic_targets(tg, np.array([0], dtype=np.int32))

    def set_linear_velocity(self, v):
        self.rp.set_velocities(np.concatenate([np.asarray(v, float), np.zeros(3)])[None])

    def get_linear_velocity(self):
        return np.asarray(self.rp.get_velocities()[0][:3], float)

    def __getattr__(self, name):                       # prim_path, prim, ... of the wrapped Isaac object
        return getattr(self._obj, name)


def kinematic_table(path, position, scale, color):
    """A table that never moves under load but can be re-placed through the tensor view (a FixedCuboid's pose can only be set through USD,
    which the physics view may not see with write-back off). Moves only through set_world_pose of the returned TensorBody (kinematic targets)."""
    from isaacsim.core.api.objects import DynamicCuboid
    from pxr import UsdPhysics

    t = DynamicCuboid(path, position=np.asarray(position, float), scale=np.asarray(scale, float), mass=100.0, color=np.asarray(color, float))
    UsdPhysics.RigidBodyAPI(t.prim).GetKinematicEnabledAttr().Set(True)
    return TensorBody(t, kinematic=True)
