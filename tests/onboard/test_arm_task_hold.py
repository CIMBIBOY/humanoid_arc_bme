"""ArmPickPlace holds the joints it is not moving at their values from the start of the motion, not at the newest measurement.

Re-commanding the measured value lets a joint that sags under load keep sagging (simulation: the waist pitched 12 degrees during
one reach while the arm task re-sent the measured waist every tick)."""

from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS, WAIST_JOINTS
from humanoid_arc_bme.onboard.manipulation.dex3 import Dex3Hand
from humanoid_arc_bme.onboard.manipulation.kinematics import G1ArmKinematics
from humanoid_arc_bme.onboard.pipeline.interfaces import Pose
from humanoid_arc_bme.onboard.task.arm_task import ArmPickPlace

FLAGS = {"estop_clear": True, "safety_ok": True, "pose_ok": True, "base_stopped": True, "object_visible": True}


def _q(**over):
    q = {n: 0.0 for n in UPPER_BODY_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS}
    q.update({"left_elbow_joint": 0.8, "right_elbow_joint": 0.8})
    q.update(over)
    return q


def _task():
    return ArmPickPlace({s: G1ArmKinematics(s) for s in ("left", "right")}, {s: Dex3Hand(s) for s in ("left", "right")})


def test_waist_and_other_arm_are_held_at_their_start_values_while_the_measurement_drifts():
    arm = _task()
    q0 = _q(left_shoulder_pitch_joint=0.2)
    arm.start_pick(0.0, q0, Pose((0.35, -0.2, 0.15), (1.0, 0.0, 0.0, 0.0)), side="right")
    arm.step(0.05, q0, FLAGS)
    sagged = _q(left_shoulder_pitch_joint=0.35, waist_pitch_joint=0.12)    # the waist and the idle arm sag under the moving arm
    out = arm.step(0.10, sagged, FLAGS)
    body = dict(zip(UPPER_BODY_JOINTS, out.targets.body))
    assert body["waist_pitch_joint"] == 0.0 and body["left_shoulder_pitch_joint"] == 0.2
    assert all(body[n] == q0[n] for n in WAIST_JOINTS)
    assert list(out.targets.left) == [q0[n] for n in LEFT_HAND_JOINTS]      # the other hand too


def test_a_new_motion_takes_the_values_measured_when_it_begins():
    arm = _task()
    arm.start_pick(0.0, _q(), Pose((0.35, -0.2, 0.15), (1.0, 0.0, 0.0, 0.0)), side="right")
    arm.step(0.05, _q(), FLAGS)
    later = _q(waist_yaw_joint=0.05)
    arm.start_pick(1.0, later, Pose((0.35, -0.2, 0.15), (1.0, 0.0, 0.0, 0.0)), side="right")
    out = arm.step(1.05, _q(waist_yaw_joint=0.3), FLAGS)
    assert dict(zip(UPPER_BODY_JOINTS, out.targets.body))["waist_yaw_joint"] == 0.05
