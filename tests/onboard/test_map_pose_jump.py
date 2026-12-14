"""A localiser jump empties the map (its cells would be ghosts); ordinary walking does not."""
from types import SimpleNamespace

from humanoid_arc_bme.onboard.pipeline.interfaces import Pose
from humanoid_arc_bme.onboard.runtime.mapview import MapService


def test_a_jump_clears_the_map_and_a_step_does_not():
    cleared, now, pose = [], [1.0], [Pose((0.0, 0.0, 0.0))]
    view = SimpleNamespace(update_pose=lambda *a: None, add_scan=lambda *a: None, clear=lambda: cleared.append(1))
    loc = SimpleNamespace(estimate=lambda t: SimpleNamespace(pose=pose[0], stamp=t, healthy=True, variance=()))
    s = MapService(view, localizer=loc, clock=lambda: now[0])
    for x, t in ((0.0, 1.0), (0.06, 1.2), (0.12, 1.4)):                 # walking 0.3 m/s
        pose[0], now[0] = Pose((x, 0.0, 0.0)), t
        s.tick()
    assert not cleared and s.last_error == ""
    pose[0], now[0] = Pose((0.42, 0.0, 0.0)), 1.6
    s.tick()
    assert cleared == [1] and s.jumps == 1
