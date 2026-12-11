"""Fetch search logic on its own: headings, closed-loop turning on the MEASURED yaw with a plant that delivers only 40% of the command,
the dwell, k-of-n acceptance and the failure after the full turn. No simulator: a fake plant turns the pose and renders the scene."""

import math

from humanoid_arc_bme.onboard.command.types import Fetch
from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS
from humanoid_arc_bme.onboard.perception.scene import SceneObject
from humanoid_arc_bme.onboard.task.executor import ExecutorConfig, TaskExecutor, TaskObservation

DT = 0.05
PERCEPTION_S = 0.2
JOINTS = {n: 0.0 for n in UPPER_BODY_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS}


class StubArm:
    holding = False
    side = None


class Plant:
    """Yaw plant: delivers `gain` of the commanded yaw rate (the real G1 delivered 25-70%), with the camera looking along the yaw.
    `mugs`: [(x, y, colour)] in the map frame; the camera sees +-0.5 rad within 0.5-2 m."""

    def __init__(self, ex, gain, mugs=()):
        self.ex, self.gain, self.mugs = ex, gain, mugs
        self.t, self.yaw, self.cmd = 0.0, 0.3, (0.0, 0.0, 0.0)
        self.scene, self.scene_t, self.dwells, self.travelled = (), None, [], 0.0

    def scene_now(self):
        out = []
        for x, y, col in self.mugs:
            bx, by = math.cos(self.yaw) * x + math.sin(self.yaw) * y, -math.sin(self.yaw) * x + math.cos(self.yaw) * y
            if 0.5 <= math.hypot(bx, by) <= 2.0 and abs(math.atan2(by, bx)) <= 0.5:
                out.append(SceneObject("mug", col, 0.9, (bx, by, 0.80), 100, None, math.hypot(bx, by)))
        return tuple(out)

    def tick(self):
        self.t += DT
        if self.scene_t is None or self.t - self.scene_t >= PERCEPTION_S - 1e-9:
            self.scene, self.scene_t = self.scene_now(), self.t
        obs = TaskObservation(self.t, (0.0, 0.0, self.yaw), self.scene, JOINTS, abs(self.cmd[2]) * self.gain, scene_stamp=self.scene_t)
        was = self.ex._fx.heading if self.ex._fx is not None else None
        out = self.ex.tick(obs, DT)
        if self.ex._fx is not None and self.ex._fx.heading != was and was is not None:
            self.dwells.append((was, self.yaw))                       # the heading just finished and where the robot really was
        self.cmd = out.base
        self.yaw = math.remainder(self.yaw + self.gain * self.cmd[2] * DT, 2 * math.pi)
        self.travelled += math.hypot(self.cmd[0], self.cmd[1]) * DT
        return out

    def run(self, seconds, until=lambda: False):
        for _ in range(int(seconds / DT)):
            self.tick()
            if until() or not self.ex.busy():
                break


def make(gain, mugs=(), **cfg):
    ex = TaskExecutor(StubArm(), ExecutorConfig(**cfg))
    plant = Plant(ex, gain, mugs)
    for _ in range(60):
        plant.tick()
    return ex, plant


def start(ex, plant, color="red"):
    obs = TaskObservation(plant.t, (0.0, 0.0, plant.yaw), plant.scene, JOINTS, 0.0, scene_stamp=plant.scene_t)
    st = ex.submit(Fetch("mug", color), obs)
    assert st.state == "running", st
    return st


def test_headings_follow_the_measured_yaw_on_a_slow_plant_and_cover_360_degrees():
    ex, plant = make(gain=0.4)
    yaw0 = plant.yaw
    start(ex, plant)
    plant.run(600)
    assert ex.status.state == "failed" and ex.fail_code == "not_found", ex.status
    done = {h: yaw for h, yaw in plant.dwells}
    assert sorted(done) == list(range(9))                                       # 9 headings: 0, 40, ... 320 deg, then the turn back to 360
    for h in range(8):                                                         # the MEASURED yaw at the end of heading h is the start of heading h+1
        goal = yaw0 + math.radians(40.0 * (h + 1))
        assert abs(math.remainder(done[h] - (goal - math.radians(40.0)), 2 * math.pi)) < 0.1, (h, done[h], goal)
    assert abs(math.remainder(plant.yaw - yaw0, 2 * math.pi)) < ex.cfg.turn_tol_rad + 0.02       # a full circle: back where it began
    assert plant.travelled == 0.0                                              # only turning, never translating


def test_the_dwell_is_still_and_lasts_search_dwell_s():
    ex, plant = make(gain=0.4, search_dwell_s=1.0)
    start(ex, plant)
    longest = 0.0
    for _ in range(int(120 / DT)):
        plant.tick()
        if abs(plant.cmd[2]) < 1e-9 and ex._phase == "search" and ex._fx.dwell_t0 is not None:
            longest = max(longest, plant.t - ex._fx.dwell_t0)
        if ex._fx is not None and ex._fx.heading >= 2:
            break
    assert 1.0 - 1e-6 <= longest <= 1.0 + 2 * DT


def test_a_mug_two_headings_away_is_accepted_only_after_k_of_n_frames_and_the_right_colour():
    mugs = [(1.0 * math.cos(0.3 + math.radians(80)), 1.0 * math.sin(0.3 + math.radians(80)), "blue"),
            (1.2 * math.cos(0.3 + math.radians(80)), 1.2 * math.sin(0.3 + math.radians(80)) + 0.15, "red")]
    ex, plant = make(gain=0.4, mugs=mugs)
    start(ex, plant)
    plant.run(300, until=lambda: ex._phase == "approach")
    assert ex._phase == "approach" and ex._fx.heading == 2                      # found at the third heading (80 deg), not before
    label, color, pos = ex._target
    assert (label, color) == ("mug", "red") and abs(pos[1] - (1.2 * math.sin(0.3 + math.radians(80)) + 0.15)) < 0.12
    assert ex.memory.entries and all(e.misses >= 0 for e in ex.memory.entries)
