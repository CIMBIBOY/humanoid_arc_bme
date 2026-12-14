"""A depth camera that stops delivering is opened again."""
from humanoid_arc_bme.onboard.nav.footprint_guard import DepthPoints


class Camera:
    def __init__(self):
        self.closed = False

    def latest(self):
        return None                                        # silent

    def close(self):
        self.closed = True


def test_a_silent_camera_is_closed_and_opened_again_not_too_often():
    now, opened, first = [0.0], [], Camera()
    d = DepthPoints(first, start=False, reopen=lambda: opened.append(1) or Camera(), clock=lambda: now[0])
    for t, n in ((2.0, 0), (5.0, 1), (10.0, 1), (21.0, 2)):
        now[0] = t
        d.revive()
        assert len(opened) == n
    assert first.closed
