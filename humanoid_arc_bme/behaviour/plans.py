"""Pose classifier and plan registry of the behaviour chain (docs/behaviour_chain.md section 1).

Pose (from the pelvis IMU quaternion only, fall_guard.classify_pose on the pelvis axes): upright | supine | prone | side_L | side_R |
unknown (fall_guard's 'other': propped, kneeling, sitting). Plan choice: supine -> getup_back_i2w, prone -> getup_front_f3w; any other
pose has no plan (SETTLE: the operator rolls the robot). Only the robot-proven plans are registered.

A plan is loaded exactly as `getup_scripted.py run` loads it (same refusals): player_core.validate with a real envelope, the runner's
joint table, and the layout's scripted.traj_sha256 must equal the sha256 of the bytes that are played. A plan that fails is refused
by name with the reason; nothing falls back to another plan.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .standup_core import FG, GS, G, RUNNER_DIR, SCRIPTED_DIR

POSES = ("upright", "supine", "prone", "side_L", "side_R", "unknown")
PLANS = {   # name -> (trajectory, layout); both robot-proven (standup/robot_logs/2026-12-15/README.md)
    "getup_back_i2w": (SCRIPTED_DIR / "traj" / "getup_back_i2w.npz", RUNNER_DIR / "layout_scripted_g1_back_i2w.yaml"),
    "getup_front_f3w": (SCRIPTED_DIR / "traj" / "getup_front_f3w.npz", RUNNER_DIR / "layout_scripted_g1_front_f3w.yaml"),
}
POSE_PLAN = {"supine": "getup_back_i2w", "prone": "getup_front_f3w"}
BACK_PLAN = "getup_back_i2w"      # its last row (the standing pose) gives the fall guard's COM model (com_b, e_nom), as in the Isaac pipeline


def classify_pose(quat) -> str:
    """Pose word from the pelvis quaternion (w, x, y, z). A non-finite or zero quaternion is 'unknown'."""
    q = np.asarray(quat, float)
    if q.shape != (4,) or not G.imu_valid(q):
        return "unknown"
    p = FG.classify_pose(G.quat_to_rot(q))
    return "unknown" if p == "other" else p


def plan_for(pose: str) -> str | None:
    return POSE_PLAN.get(pose)


@dataclasses.dataclass
class Plan:
    name: str
    traj: dict
    layout_path: str
    sha256: str

    def layout(self):
        """A FRESH layout per get-up: ScriptedRunner overwrites lay.kp / lay.kd with the plan's first-row gains."""
        return G.load_layout(self.layout_path)

    def runner_class(self):
        """ScriptedRunner with this plan's trajectory (a subclass per plan; the base's class attribute stays untouched)."""
        return type(f"ScriptedRunner_{self.name}", (GS.ScriptedRunner,), {"traj": self.traj})


class PlanError(ValueError):
    pass


def load_plan(name: str, registry: dict | None = None) -> Plan:
    reg = PLANS if registry is None else registry
    if name not in reg:
        raise PlanError(f"unknown plan {name!r} (registered: {sorted(reg)})")
    tp, lp = reg[name]
    tr, probs, sha = GS.load_checked(str(tp))
    if probs:
        raise PlanError(f"plan {name}: " + "; ".join(probs))
    pin = (G.load_layout(str(lp)).scripted or {}).get("traj_sha256")
    if not pin or str(pin).lower() != sha:
        raise PlanError(f"plan {name}: the trajectory's sha256 {sha[:16]}.. is not the layout's scripted.traj_sha256 ({pin})")
    return Plan(name, tr, str(lp), sha)


def load_all(registry: dict | None = None) -> dict[str, Plan]:
    reg = PLANS if registry is None else registry
    return {n: load_plan(n, reg) for n in reg}
