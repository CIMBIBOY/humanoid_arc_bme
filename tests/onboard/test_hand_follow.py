from humanoid_arc_bme.onboard.nav.hand_follow import JOINTS, OFFERED, HandFollow

P, R, E = (JOINTS.index(f"left_{n}_joint") for n in ("shoulder_pitch", "shoulder_roll", "elbow"))


class Arm:
    """The arm sits on its reference unless a hand holds some joints elsewhere."""

    def __init__(self):
        self.f, self.t, self.q, self.hand, self.tau = HandFollow(), 0.0, [0.0] * 14, {}, [0.0] * 14
        self.out = (0.0, 0.0)

    def run(self, seconds, standing=True):
        for _ in range(int(seconds / 0.02)):
            self.t += 0.02
            self.out = self.f.update(self.t, dict(zip(JOINTS, self.q)), standing, dict(zip(JOINTS, self.tau)))
            target = [self.hand.get(i, self.f.ref[3 + i]) for i in range(14)]
            self.q = [q + max(-0.02, min(0.02, x - q)) for q, x in zip(self.q, target)]
        return self.out


def offered():
    a = Arm()
    a.run(12.0)
    assert a.f.state == "ready" and abs(a.q[P] - OFFERED["left"][0]) < 0.02
    return a


def test_grab_tare_pull_and_let_go():
    a = offered()
    a.hand = {P: -0.45, R: 0.55, E: 0.7}              # taken: the grip pulls it outward
    a.run(2.0)
    assert a.f.state == "lead" and a.out == (0.0, 0.0)    # the grip itself is no command
    a.hand = {P: -0.75, R: 0.55, E: 0.7}
    assert a.run(1.0) == (0.3, 0.0)
    assert a.run(3.0)[0] == 0.3                        # still held: still walking
    a.hand = {P: -0.45, R: 0.85, E: 0.7}
    assert a.run(1.0) == (0.0, 0.3)
    a.hand = {}
    assert a.run(0.3) == (0.0, 0.0)                    # let go: stands at once
    a.run(12.0)
    assert a.f.state == "ready" and abs(a.q[R] - OFFERED["left"][1]) < 0.02


def test_the_pull_meets_bounded_force_and_the_return_is_slow():
    a = offered()
    a.hand = {P: -1.2}
    a.run(1.0)
    assert abs(a.f.ref[3 + P] - (-1.2 + 0.15)) < 0.02      # the reference follows the hand, hold_rad behind
    a.hand = {}
    a.run(1.0)
    assert -1.05 < a.q[P] < -0.8                        # not snapped back
    a.run(10.0)
    assert abs(a.q[P] - OFFERED["left"][0]) < 0.02


def test_never_backwards_and_a_high_torque_trips():
    a = offered()
    a.hand = {P: -0.45, R: 0.3, E: 0.7}
    a.run(0.5)
    a.hand = {P: -0.51, R: 0.3, E: 0.7}
    a.run(2.0)
    a.hand = {P: 0.0, R: 0.3, E: 0.7}
    assert a.run(1.5) == (0.0, 0.0)
    a.tau[P] = 9.0
    a.run(2.0)
    assert a.f.trip and "left_shoulder_pitch" in a.f.trip


def test_a_missing_joint_stands():
    a = offered()
    assert a.f.update(a.t, {}, True) == (0.0, 0.0) and not a.f.info["ready"]


def test_a_hand_carrying_the_arms_weight_does_not_trip_the_torque_limit():
    a = offered()
    a.tau[P] = -6.1
    a.f.reset()
    a.run(12.0)
    a.tau[P] = 1.0                                    # the person holds the arm up: the motor does less, not more
    a.run(3.0)
    assert a.f.trip is None
    a.tau[P] = -13.0
    a.run(2.0)
    assert a.f.trip


def test_a_zero_does_not_survive_an_arm_that_rests_a_little_off():
    a = offered()
    a.hand = {P: -0.55, R: 0.5, E: 0.7}
    a.run(2.5)
    assert a.f.state == "lead"
    a.hand = {P: OFFERED["left"][0] + 0.05, R: OFFERED["left"][1], E: 0.7}     # let go: rests 0.05 off and stays there
    a.run(12.0)
    assert a.f.state == "ready" and a.f.zero is None


def test_the_recording_walks_through_its_steps():
    a = offered()
    a.run(1.0)
    assert a.f.prompt.startswith("1/10")
    a.run(60.0)
    assert a.f.prompt == "recording done"
