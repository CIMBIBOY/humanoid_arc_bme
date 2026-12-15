"""Probe: robot bodies, link-velocity API, scene desk support surfaces (dev tool)."""
import sys, os, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4]))
from humanoid_arc_bme.isaac.app import make_app
app = make_app("probe", lidar=False)
import numpy as np
from humanoid_arc_bme.isaac.scenarios import Bench
scene = sys.argv[1]
b = Bench(scene, "/tmp/probe_run", realtime=False, controller="standin", role="physics")
art = b.robot.art
print("BODIES", list(art.body_names))
print("DOFS", len(b.robot.dof_names))
for n in ("get_link_velocities", "get_body_velocities", "get_world_poses", "get_link_poses", "get_body_poses", "get_enabled_self_collisions", "set_enabled_self_collisions"):
    print("API", n, hasattr(art, n))
print("PV", [m for m in dir(art._physics_view) if "link" in m or "force" in m.lower()][:40])
b.sim.advance(0.5)
print("truth", b.truth())
app.close()
