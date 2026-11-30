"""A kinematic stand-in for "robot + door" to exercise the door skill's logic without a simulator (unit tests, the dry run).

It is NOT a physics model and proves nothing about forces, balance, slip or SONIC's tracking. What it models:
* the base: a body-frame velocity command moves the robot only when it is at least `min_walk_mps` (SONIC steps in place below it);
  turning always works;
* the arm and hand joints follow their targets with a first-order lag (`tau_s`) and a rate limit;
* the fingers: a closing hand whose pocket is on the bar stalls at `blocked_closure` (the bar blocks it); otherwise it closes fully;
* the door: while the hand holds the bar, the bar (hence the door) goes where the hand pulls it ALONG the bar's circle about the hinge,
  and the arm joints are corrected by IK so the hand stays on that circle (the door constrains the hand). The hand slips off when it is
  pulled more than `slip_m` off the circle, or when the door is `stuck` and the hand is pulled away from the bar.
The true FK bias and the true door geometry may differ from what the skill was told (tests of the calibration and of perception error).

numpy only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from ..g1_layout import LEFT_ARM_JOINTS, LEFT_HAND_JOINTS, LEFT_LEG_JOINTS, RIGHT_HAND_JOINTS, RIGHT_LEG_JOINTS, WAIST_JOINTS
from ..geometry import quat_to_matrix
from ..manipulation import grasp_search as GS
from ..manipulation.dex3 import Dex3Hand
from ..manipulation.kinematics import G1ArmKinematics
from ..pipeline.interfaces import Pose
from .door import CHAIN, SONIC_DEFAULT_CHAIN, DoorObservation, pelvis_transform
from .door_task import DoorGeometry


@dataclass
class StandInParams:
    min_walk_mps: float = 0.30
    tau_s: float = 0.12
    joint_rate: float = 2.0
    blocked_closure: float = 0.88
    slip_m: float = 0.04
    capture_across_m: float = 0.02
    capture_along_m: float = 0.045
    fk_bias_true: tuple = (0.004, 0.0, -0.044)
    pelvis_z: float = 0.788
    stuck: bool = False
    tilt_deg: float = 0.0
    max_door_deg: float = 100.0
    arm_offset_m: tuple = (0.0, 0.0, 0.0)   # SONIC-like steady arm tracking offset (pelvis frame, Isaac: 5-15 cm)
    kin_margin_rad: float = 0.11          # the door-constraint IK keeps the joints this far inside the URDF range (as the skill's solver)
    pose_noise_m: float = 0.0             # white noise (std, per axis) on the reported pelvis x, y (X1: ~5 mm in Isaac)
    pose_noise_rad: float = 0.0           # ... and yaw
    noise_seed: int = 0
    extra: dict = field(default_factory=dict)


class KinematicDoorWorld:
    def __init__(self, true_geo: DoorGeometry, pose, params: StandInParams | None = None):
        self.geo, self.p = true_geo, params or StandInParams()
        self.pose = [float(v) for v in pose]
        self.kin = G1ArmKinematics("right", use_waist=True, margin_rad=self.p.kin_margin_rad)
        self.hand = Dex3Hand("right")
        self.bias = np.array(self.p.fk_bias_true, float)
        self.joints = {n: 0.0 for n in LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS + WAIST_JOINTS + LEFT_ARM_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS}
        for n, v in zip(CHAIN, SONIC_DEFAULT_CHAIN):
            self.joints[n] = v
        for n, v in zip(LEFT_ARM_JOINTS, (0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0)):
            self.joints[n] = v
        self.door = 0.0
        self.speed = 0.0
        self.engaged = False
        self.t = 0.0
        self.history = []

    # --- measurements
    def observe(self, stop: bool = False, pose_ok: bool = True) -> DoorObservation:
        roll = math.radians(self.p.tilt_deg)
        pose = tuple(self.pose)
        if self.p.pose_noise_m > 0 or self.p.pose_noise_rad > 0:
            if not hasattr(self, "_rng"):
                self._rng = np.random.default_rng(self.p.noise_seed)
            n = self._rng.normal(size=3) * np.array([self.p.pose_noise_m, self.p.pose_noise_m, self.p.pose_noise_rad])
            pose = (pose[0] + float(n[0]), pose[1] + float(n[1]), pose[2] + float(n[2]))
        return DoorObservation(self.t, pose if pose_ok else None, dict(self.joints), roll, 0.0, stop, self.speed)

    def handle_estimate(self, offset=(0.0, 0.0, 0.0)):
        """A HandleEstimate-like object from the true geometry (map frame), shifted by `offset` (perception error)."""
        c = self.geo.bar_at(self.door) + np.asarray(offset, float)
        return SimpleNamespace(center=c, axis=self.geo.bar_axis.copy(), plane_normal=np.array([self.geo.n[0], self.geo.n[1], 0.0]),
                               standoff_m=0.04, kind="bar", orientation="vertical", length_m=0.12)

    def _q10(self):
        return np.array([self.joints[n] for n in CHAIN])

    def pocket_world(self):
        R, t = pelvis_transform(self.pose, math.radians(self.p.tilt_deg), 0.0, self.p.pelvis_z)
        fk = self.kin.fk(self._q10())
        Rw = quat_to_matrix(fk.quat)
        tool = np.array(fk.position) + self.bias
        return R @ (tool + Rw @ (GS.POCKET_IN_WRIST - GS.TOOL_IN_WRIST)) + t, R @ Rw, R, t

    # --- dynamics
    def step(self, dt: float, base, arm) -> None:
        p = self.p
        vx, vy, wz = (float(v) for v in base)
        yaw = self.pose[2]
        self.speed = 0.0
        if math.hypot(vx, vy) >= p.min_walk_mps - 1e-9:
            self.speed = math.hypot(vx, vy)
            c, s = math.cos(yaw), math.sin(yaw)
            self.pose[0] += (c * vx - s * vy) * dt
            self.pose[1] += (s * vx + c * vy) * dt
        self.pose[2] = math.remainder(yaw + wz * dt, 2 * math.pi)
        if arm is not None:
            from ..g1_layout import UPPER_BODY_JOINTS
            tgt = dict(zip(UPPER_BODY_JOINTS, arm.body))
            tgt.update(zip(LEFT_HAND_JOINTS, arm.left))
            tgt.update(zip(RIGHT_HAND_JOINTS, arm.right))
        else:                                               # SONIC's own upper body: the default pose, hands open
            tgt = dict(zip(CHAIN, SONIC_DEFAULT_CHAIN))
            tgt.update({n: 0.0 for n in RIGHT_HAND_JOINTS})
        if arm is not None and any(p.arm_offset_m):    # SONIC holds the commanded arm pose with a steady offset
            qc = np.array([tgt[n] for n in CHAIN])
            fk = self.kin.fk(qc)
            r = self.kin.ik(Pose(tuple(np.array(fk.position) + np.asarray(p.arm_offset_m)), fk.quat), qc, ori_weight=0.3, max_iters=40)
            tgt.update(zip(CHAIN, (float(v) for v in r.q)))
        a = min(1.0, dt / p.tau_s)
        for n, v in tgt.items():
            d = a * (v - self.joints[n])
            self.joints[n] += max(-p.joint_rate * dt, min(p.joint_rate * dt, d))
        cmd_closure = self.hand.joints_to_closure([tgt.get(n, self.joints[n]) for n in RIGHT_HAND_JOINTS])
        pocket, Rw, R, t = self.pocket_world()
        bar = self.geo.bar_at(self.door)
        if not self.engaged and cmd_closure >= 0.9:
            off = bar - pocket
            along = float(off @ self.geo.bar_axis)
            across = float(np.linalg.norm(off - along * self.geo.bar_axis))
            if across < p.capture_across_m and abs(along) < p.capture_along_m:
                self.engaged = True
                self._grip = off
        if self.engaged and cmd_closure < 0.5:
            self.engaged = False
        if self.engaged:
            th = self.door if p.stuck else min(math.radians(p.max_door_deg), max(0.0, self.geo.angle_of((pocket + self._grip)[:2])))
            bar = self.geo.bar_at(th)
            new_grip = self.geo.rot3(th - self.door) @ self._grip
            want_pocket = bar - new_grip
            if float(np.linalg.norm((want_pocket - pocket)[:2])) > p.slip_m:
                self.engaged = False                        # pulled off the bar
            else:
                self.door = th
                self._grip = new_grip
                tool_w = want_pocket - Rw @ (GS.POCKET_IN_WRIST - GS.TOOL_IN_WRIST)
                tool_p = R.T @ (tool_w - t) - self.bias
                r = self.kin.ik(Pose(tuple(tool_p)), self._q10(), ori_weight=0.0, max_iters=40)
                for n, v in zip(CHAIN, r.q):
                    self.joints[n] = float(v)
        # fingers: blocked by the bar while engaged
        target_closure = cmd_closure
        meas = self.hand.joints_to_closure([self.joints[n] for n in RIGHT_HAND_JOINTS])
        if self.engaged and meas > p.blocked_closure:
            for n, v in zip(RIGHT_HAND_JOINTS, self.hand.closure_to_joints(min(target_closure, p.blocked_closure))):
                self.joints[n] = float(v)
        self.t += dt
        self.history.append((self.t, tuple(self.pose), self.door, self.engaged))


def run(skill, world: KinematicDoorWorld, handle, dt: float = 0.05, t_max: float = 200.0, hooks=None, sink=None):
    """Drive `skill` against `world` until it ends or `t_max`. `hooks(world, skill)` runs before every tick (fault injection).
    `sink(step)` sees every DoorStep (the dry run logs them). Returns the last step."""
    step = skill.start(world.t, world.observe(), handle)
    if sink:
        sink(step)
    while step.status == "running" and world.t < t_max:
        stop = False
        if hooks:
            stop = bool(hooks(world, skill))
        step = skill.step(world.t, world.observe(stop=stop))
        if sink:
            sink(step)
        world.step(dt, step.base, step.arm)
    return step
