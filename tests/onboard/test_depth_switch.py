"""The depth camera can be handed to other programs and taken back while the guard keeps running."""
from types import SimpleNamespace

from humanoid_arc_bme.onboard.nav import footprint_process as fp
from humanoid_arc_bme.onboard.nav.footprint_guard import FootprintConfig


class Depth:
    def __init__(self, source=None, **kw):
        self.source, self.closed = source or SimpleNamespace(close=lambda: None), False

    def close(self):
        self.closed = True


def test_release_then_take_back(monkeypatch):
    monkeypatch.setattr(fp, "DepthPoints", Depth)
    cfg, guard = FootprintConfig(), SimpleNamespace(depth=Depth(), cfg=None)
    old = guard.depth
    depth, state = fp._switch_depth(False, guard, old, cfg, 4, {}, lambda c: None)
    assert depth is None and state == "released" and old.closed and guard.depth is None and not guard.cfg.require_depth
    depth, state = fp._switch_depth(True, guard, None, cfg, 4, {}, lambda c: SimpleNamespace(close=lambda: None))
    assert state == "on" and guard.depth is depth and guard.cfg.require_depth


def test_a_busy_camera_is_reported_and_left_alone(monkeypatch):
    def busy(c):
        raise RuntimeError("Device or resource busy")

    guard = SimpleNamespace(depth=None, cfg=None)
    depth, state = fp._switch_depth(True, guard, None, FootprintConfig(), 4, {}, busy)
    assert depth is None and state.startswith("not taken back") and guard.depth is None
