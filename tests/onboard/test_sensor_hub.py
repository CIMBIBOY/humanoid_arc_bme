import math
from types import SimpleNamespace

import numpy as np

from humanoid_arc_bme.onboard.api.contract import Imu, RobotState
from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame, Intrinsics, LocalizerEstimate, Pose, yaw_pose
from humanoid_arc_bme.onboard.sensors.hub import SensorHub, roll_pitch

K = Intrinsics(100.0, 100.0, 9.5, 7.5, 20, 16)
DEPTH = DepthFrame(1.0, np.ones((16, 20), np.float32), K, Pose((0, 0, 1.0)))


def state(quat=(1.0, 0.0, 0.0, 0.0)):
    names = ("waist_yaw_joint", "left_elbow_joint")
    return RobotState(1.0, names, (0.1, 0.2), (0.0, 0.0), (0, 0, 0), Imu(quat, (0, 0, 0), (0, 0, 9.8)), {})


class Cam:
    def __init__(self, depth=DEPTH):
        self.d = depth

    def latest(self):
        return (np.zeros((16, 20, 3), np.uint8), self.d)


class Loc:
    def __init__(self):
        self.x = 0.0

    def estimate(self, stamp):
        return LocalizerEstimate(stamp, yaw_pose(self.x, 0.0, 0.0, 0.0), (1e-4,) * 6)


class Hands:
    def latest(self):
        return ((0.0,) * 7, (0.0,) * 7)


def test_roll_pitch_of_known_attitudes():
    assert roll_pitch((1, 0, 0, 0)) == (0.0, 0.0)
    s = math.sin(math.radians(10) / 2)
    r, p = roll_pitch((math.cos(math.radians(10) / 2), s, 0, 0))
    assert abs(r - math.radians(10)) < 1e-9 and abs(p) < 1e-9


def test_frame_needs_camera_and_state():
    hub = SensorHub(Cam(depth=None))
    assert hub.frame(1.0, state()) is None
    assert SensorHub(Cam()).frame(1.0, None) is None


def test_joints_merge_body_and_hands_or_are_none_without_a_hand_feed():
    f = SensorHub(Cam(), localizer=Loc(), hands=Hands()).frame(1.0, state())
    assert f.joints["left_elbow_joint"] == 0.2 and all(n in f.joints for n in LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS)
    assert SensorHub(Cam(), localizer=Loc()).frame(1.0, state()).joints is None


def test_hand_torque_reaches_the_frame_only_from_a_feed_that_reports_it():
    class TauHands(Hands):
        def latest_tau(self):
            return ((0.1,) * 7, (-0.2,) * 7)

    assert SensorHub(Cam(), localizer=Loc(), hands=TauHands()).frame(1.0, state()).hand_tau == ((0.1,) * 7, (-0.2,) * 7)
    assert SensorHub(Cam(), localizer=Loc(), hands=Hands()).frame(1.0, state()).hand_tau is None
    assert SensorHub(Cam(), localizer=Loc()).frame(1.0, state()).hand_tau is None


def test_speed_is_measured_from_successive_poses():
    loc = Loc()
    hub = SensorHub(Cam(), localizer=loc)
    hub.frame(1.0, state())
    for t in (1.1, 1.2, 1.3, 1.4, 1.5, 1.6):
        loc.x = (t - 1.0) * 0.2
        f = hub.frame(t, state())
    assert abs(f.base_speed - 0.2) < 0.03


def test_base_speed_reads_a_standing_robot_with_pose_noise_as_still_and_a_walk_at_its_speed():
    """s8_a2 (Isaac, SONIC standing): pose noise differenced over 0.05 s read 0.04-0.30 m/s and the Fetch search never saw the base still."""
    import collections
    import random
    from types import SimpleNamespace as NS

    from humanoid_arc_bme.onboard.sensors.hub import SensorHub

    def run(vx, n=150, noise=0.005):
        hub = object.__new__(SensorHub)
        hub._poses, hub._speed = collections.deque(), 0.0
        rnd, out = random.Random(1), []
        for k in range(n):                                    # 50 Hz localizer
            t = 0.02 * k
            pose = NS(position=(vx * t + rnd.uniform(-noise, noise), rnd.uniform(-noise, noise), 0.0))
            out.append(hub._measure_speed(NS(healthy=True, stamp=t, pose=pose)))
        return out

    assert max(run(0.0)[60:]) < 0.015                          # still: below the 0.03 m/s thresholds with margin
    assert all(abs(v - 0.3) < 0.02 for v in run(0.3)[60:])    # the minimum walking speed reads as itself
