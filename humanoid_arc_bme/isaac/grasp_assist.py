"""SIM-ONLY grasp assist: the object the pick skill closes its hand on is glued to the hand for as long as the skill holds it.

Finger grasping of a lifted object is not reliable in Isaac (see grasp_physics.py: the old demo's contact settings did not restore a lift). So,
for the live simulation only, the object follows the hand's tool point from the moment the pick skill CLOSES its hand on it (executor status
phase "grasp:close") until the executor no longer holds anything: after a place's release, a failed grasp, a STOP that drops the carry.
Nothing else is faked: the hand must have reached the object by itself (it is glued only if its tool point is within CAPTURE_M of the object
centre when the close starts, else the pick ends "closed on nothing" as without the assist), the object keeps the offset and the turn it had
relative to the hand at that moment (no snap), the walking, the arm and the grasp planning are the robot's own code, and the executor's own
checks (closure, slip, hold) still run on the measured fingers. The glue is a pose written every physics step with zero velocity.

`PalmGlue` is the pure logic (testable without Isaac); `GraspAssist.for_bench` builds it on the simulator's bodies. It reads only the
executor's public surface (`status.phase`, `held_object()`), so it works unchanged under any walking controller.
"""

from __future__ import annotations

import os

import numpy as np

from humanoid_arc_bme.onboard.geometry import quat_to_matrix
from humanoid_arc_bme.onboard.manipulation.kinematics import DEFAULT_TOOL_OFFSET
from humanoid_arc_bme.onboard.pipeline.perception.sensing import matrix_to_quat

NOTE = "SIM-ONLY: the picked object is glued to the hand while it is held (finger grasping is not used)"
CAPTURE_PHASE = "grasp:close"        # the executor's status phase while the pick skill closes the fingers
CAPTURE_M = 0.10                     # tool point to object centre when the close starts: farther = the hand missed, nothing is glued
PERIOD_S = 0.005                     # one physics step at 200 Hz
HAND_LINK = "right_wrist_yaw_link"   # the executor picks with the right hand (pick_skill pick_object)


class PalmGlue:
    """`hand()` -> (R, p): rotation (3x3) and tool-point position of the picking hand in the world. `bodies`: id -> object with get_world_pose()
    (position, quaternion w x y z), set_world_pose(position, quaternion) and set_linear_velocity(v). `executor`: status.phase, held_object()."""

    def __init__(self, executor, hand, bodies: dict, capture_m: float = CAPTURE_M, log=print, context=dict):
        """`context()` -> extra fields for every logged event (the simulator's pelvis height next to the one the pick plans with)."""
        self.ex, self._hand, self.bodies, self.capture_m, self._log, self._context = executor, hand, bodies, float(capture_m), log, context
        self.glued: str | None = None
        self._rel: tuple | None = None            # (R, p) of the object in the hand's frame, taken at the capture
        self._declined = False                    # this close was judged (the hand missed): not judged again until the phase ends
        self.events: list = []
        self._z0 = self._zmax = 0.0               # the glued object's height at the capture and its highest since (the lift, for the take's verification)

    def step(self) -> None:
        phase = self.ex.status.phase
        if self.glued is None:
            if phase != CAPTURE_PHASE:
                self._declined = False
            elif not self._declined:
                self._capture()
        elif self.ex.held_object() is None and not phase.startswith("grasp:"):
            self._release()
        else:
            self._follow()

    def _capture(self) -> None:
        R, p = self._hand()
        near = {k: float(np.linalg.norm(np.asarray(b.get_world_pose()[0], float) - p)) for k, b in self.bodies.items()}
        key = min(near, key=near.get) if near else None
        if key is None or near[key] > self.capture_m:
            self._declined = True
            self._note({"event": "no_capture", "nearest_m": None if key is None else round(near[key], 3), **self._rel_info(key, R, p)})
            return
        pos, quat = self.bodies[key].get_world_pose()
        Ro = quat_to_matrix(quat)
        self.glued, self._rel = key, (R.T @ Ro, R.T @ (np.asarray(pos, float) - p))
        self._z0 = self._zmax = float(pos[2])
        self._note({"event": "glued", "object": key, "distance_m": round(near[key], 3), **self._rel_info(key, R, p), "note": NOTE})

    def _rel_info(self, key, R, p) -> dict:
        """The object centre in the hand's frame (m, hand x = along the wrist link's x), for the log: where the hand is relative to the object."""
        if key is None:
            return {}
        return {"in_hand_frame_m": [round(float(v), 3) for v in R.T @ (np.asarray(self.bodies[key].get_world_pose()[0], float) - p)]}

    def _follow(self) -> None:
        R, p = self._hand()
        rel_R, rel_p = self._rel
        body = self.bodies[self.glued]
        body.set_world_pose(p + R @ rel_p, np.asarray(matrix_to_quat(R @ rel_R)))
        self._zmax = max(self._zmax, float((p + R @ rel_p)[2]))
        body.set_linear_velocity(np.zeros(3))

    def _release(self) -> None:
        self.bodies[self.glued].set_linear_velocity(np.zeros(3))
        self._note({"event": "released", "object": self.glued, "lift_m": self.lift_m()})
        self.glued, self._rel = None, None

    def _note(self, ev: dict) -> None:
        ev = {**ev, **self._context()}
        self.events.append(ev)
        self._log("SIM_ONLY_GRASP_ASSIST", ev, flush=True)

    def lift_m(self) -> float:
        """How far the glued object rose above its place at the capture (m, the highest point so far)."""
        return round(self._zmax - self._z0, 3)

    def status(self) -> dict:
        """What the page shows: the assist is on, which object is glued, how far it was lifted, the last event."""
        return {"note": NOTE, "glued": self.glued, "lift_m": self.lift_m() if self.glued else None, "last": self.events[-1] if self.events else None}


class GraspAssist(PalmGlue):
    """PalmGlue on the simulator's bodies: the hand is the robot's right wrist link plus the skill's tool offset, the objects are the scene's
    movable clutter. Registers itself as a physics callback (every step, so the glue never lags a frame)."""

    @classmethod
    def for_bench(cls, bench) -> "GraspAssist":
        from types import SimpleNamespace

        from humanoid_arc_bme.isaac.bodies import TensorBody

        art = bench.robot.art
        i_link = list(art.body_names).index(HAND_LINK)
        tool = np.asarray(DEFAULT_TOOL_OFFSET, float)

        def hand():
            t = np.asarray(art._physics_view.get_link_transforms())[0][i_link]       # x y z qx qy qz qw
            R = quat_to_matrix((float(t[6]), float(t[3]), float(t[4]), float(t[5])))
            return R, np.asarray(t[:3], float) + R @ tool

        bodies = {o["id"]: TensorBody(SimpleNamespace(prim_path="/World/Scene" + o["prim_path"][len("/World"):]))
                  for o in bench.man["objects"] if o.get("mobility") == "movable" and o["class"] == "clutter"}
        ex = bench.ses.stack.executor
        capture_m = float(os.environ.get("ARC_GRASP_ASSIST_CAPTURE_M", CAPTURE_M))      # SIM ONLY: e.g. 0.20 for the demo take (the hand closes 14-18 cm short)
        assist = cls(ex, hand, bodies, capture_m=capture_m, context=lambda: {"pelvis_z_truth_m": round(float(bench.truth()["pos"][2]), 3), "pelvis_z_planned_m": ex.cfg.pelvis_height_m})
        bench.sim.every(PERIOD_S, lambda _sim: assist.step())
        return assist
