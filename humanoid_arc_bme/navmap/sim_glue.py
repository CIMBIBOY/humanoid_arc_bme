"""Glue between the goal service and the Isaac LiveSim (implementer B). The sim engineer's edit (request S-1) is two lines:

    from humanoid_arc_bme.navmap.sim_glue import attach_nav
    attach_nav(app, live, token, planner)          # next to the /gw mount in isaac/ui/server.py create_ui_app

`planner` is implementer A's planner/map object (see service.py docstring for the assumed methods). The T_gmap_odom is identity in the sim
(TruthLocalizer: odom == world), until S-2 adds an odom offset and the relocaliser provides T.
"""

from __future__ import annotations

import math
import os
import numpy as np

from humanoid_arc_bme.navmap.nav_api import create_nav_app
from humanoid_arc_bme.navmap.service import GoalConfig, GoalService
from humanoid_arc_bme.onboard.runtime.command_gateway import StackCommandService


def sim_env(live):
    ses = live.ses

    def env() -> dict:
        rt, sup = ses.rt, ses.rt.sup
        e = ses.localizer.estimate(live.sim.t)
        pose = None if e is None else (float(e.pose.position[0]), float(e.pose.position[1]), float(e.pose.yaw()))
        ex = ses.stack.executor
        return {"pose": pose, "pose_healthy": bool(e is not None and e.healthy), "held": bool(sup.held), "mode": rt.mode, "armed": bool(sup.armed),
                "fault": rt.fault or "", "min_walk_mps": float(getattr(getattr(ex, "cfg", None), "min_walk_mps", 0.0))}

    return env


def sim_dynamic_cells(live, t_gmap_odom=lambda: (0.0, 0.0, 0.0)):
    """Occupied cells of the runner's body-frame costmap -> gmap cells. Copied under the loop lock together with the pose of the same tick."""
    ses = live.ses

    def cells() -> list:
        cm = ses.stack.runner.costmap
        with ses.loop.lock:
            occ = cm.occupied().copy()
            fr = float(getattr(ses.stack.runner.cfg, "avoid_fresh_s", 0.0))
            if fr > 0.0 and cm._latest is not None:
                occ = occ & ((cm._latest - cm._last_seen) <= fr)       # replan painting: only recently seen cells (the memory smears)
            e = ses.localizer.estimate(live.sim.t)
            xs, ys, res = cm._cx.copy(), cm._cy.copy(), cm.cfg.resolution
        if e is None:
            return []
        t = t_gmap_odom()
        px, py, yaw = float(e.pose.position[0]), float(e.pose.position[1]), float(e.pose.yaw())
        ii, jj = occ.nonzero()
        out = []
        for i, j in zip(ii.tolist(), jj.tolist()):
            bx, by = float(xs[i]), float(ys[j])
            ox, oy = px + math.cos(yaw) * bx - math.sin(yaw) * by, py + math.sin(yaw) * bx + math.cos(yaw) * by
            out.append((t[0] + math.cos(t[2]) * ox - math.sin(t[2]) * oy, t[1] + math.sin(t[2]) * ox + math.cos(t[2]) * oy))
        return out

    return cells


def attach_nav(app, live, token: str, planner, t_gmap_odom=lambda: (0.0, 0.0, 0.0), reloc=None, load_map=None) -> GoalService:
    ses = live.ses
    gw = StackCommandService(ses.stack, lambda: ses.loop.latest, ses.loop.lock)
    import os
    gcfg = GoalConfig.from_autonomy(os.environ.get("HAB_SIM_AUTONOMY_YAML") or None)       # sim: the same config copy as the session (its nav: keys)
    svc = GoalService(gw, planner, sim_env(live), t_gmap_odom, gcfg, clock=lambda: live.sim.t, dynamic_cells=sim_dynamic_cells(live, t_gmap_odom))
    svc.start()
    app.mount("/nav", create_nav_app(svc, token, planner=planner, reloc=reloc, load_map=load_map))
    return svc
