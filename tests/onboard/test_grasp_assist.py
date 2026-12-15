"""PalmGlue (isaac/grasp_assist.py): capture only when the hand reached the object, follow with the captured offset, release when nothing is held."""
from types import SimpleNamespace

import numpy as np

from humanoid_arc_bme.isaac.grasp_assist import CAPTURE_PHASE, PalmGlue


class Body:
    def __init__(self, pos, quat=(1.0, 0.0, 0.0, 0.0)):
        self.pos, self.quat, self.vel = np.asarray(pos, float), np.asarray(quat, float), None

    def get_world_pose(self):
        return self.pos, self.quat

    def set_world_pose(self, pos, quat):
        self.pos, self.quat = np.asarray(pos, float), np.asarray(quat, float)

    def set_linear_velocity(self, v):
        self.vel = np.asarray(v, float)


def rig(obj_pos):
    ex = SimpleNamespace(status=SimpleNamespace(phase=""), held=None, held_object=lambda: ex.held)
    hand = {"R": np.eye(3), "p": np.zeros(3)}
    glue = PalmGlue(ex, lambda: (hand["R"], hand["p"]), {"cup": Body(obj_pos)}, capture_m=0.10, log=lambda *a, **k: None)
    return ex, hand, glue


def test_idle_until_the_close_phase():
    ex, hand, glue = rig((0.05, 0.0, 0.0))
    ex.status.phase = "grasp:approach"
    glue.step()
    assert glue.glued is None


def test_glued_when_the_hand_is_there_and_it_follows_with_the_offset_and_the_turn():
    ex, hand, glue = rig((0.05, 0.02, 0.0))
    ex.status.phase = CAPTURE_PHASE
    glue.step()
    assert glue.glued == "cup"
    ex.status.phase, ex.held = "grasp:lift", ("cylinder", (0.04, 0.1), "right", (0, 0, 0))
    th = np.pi / 2                                                         # the hand turns 90 deg about z and moves up
    hand["R"], hand["p"] = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]), np.array([1.0, 0.0, 0.3])
    glue.step()
    body = glue.bodies["cup"]
    assert np.allclose(body.pos, [1.0 - 0.02, 0.05, 0.3], atol=1e-9)        # (0.05, 0.02) turned by 90 deg = (-0.02, 0.05)
    assert np.allclose(body.quat, [np.cos(th / 2), 0, 0, np.sin(th / 2)], atol=1e-9)
    assert np.allclose(body.vel, 0.0)


def test_not_glued_when_the_hand_missed():
    ex, hand, glue = rig((0.30, 0.0, 0.0))
    ex.status.phase = CAPTURE_PHASE
    glue.step()
    glue.step()
    assert glue.glued is None and [e["event"] for e in glue.events] == ["no_capture"]    # judged once per close, not every step
    ex.status.phase = "grasp:home"
    glue.step()
    ex.status.phase = CAPTURE_PHASE
    glue.step()
    assert [e["event"] for e in glue.events] == ["no_capture", "no_capture"]             # a later close is judged again


def test_released_once_nothing_is_held_and_the_grasp_is_over():
    ex, hand, glue = rig((0.0, 0.0, 0.0))
    ex.status.phase = CAPTURE_PHASE
    glue.step()
    ex.status.phase = "grasp:lift"
    glue.step()
    assert glue.glued == "cup"                                            # still in the grasp phases: kept even before the executor says held
    ex.status.phase = "place:release"
    glue.step()
    assert glue.glued is None and glue.events[-1]["event"] == "released"


def test_lift_is_the_highest_rise_of_the_glued_object_and_is_logged_at_the_release():
    ex, hand, glue = rig((0.05, 0.0, 0.75))
    hand["p"] = np.array([0.0, 0.0, 0.75])
    ex.status.phase = CAPTURE_PHASE
    glue.step()
    assert glue.status()["lift_m"] == 0.0
    ex.status.phase, ex.held = "grasp:lift", ("cylinder", (0.04, 0.1), "right", (0, 0, 0))
    for dz in (0.05, 0.12, 0.08):                                          # up, higher, a little down again
        hand["p"] = np.array([0.0, 0.0, 0.75 + dz])
        glue.step()
    assert glue.status()["lift_m"] == 0.12
    ex.held = None
    ex.status.phase = "done"
    glue.step()                                                            # released
    assert glue.events[-1]["event"] == "released" and glue.events[-1]["lift_m"] == 0.12
    assert glue.status()["lift_m"] is None
