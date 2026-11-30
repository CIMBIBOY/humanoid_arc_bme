import numpy as np
from types import SimpleNamespace as NS

from humanoid_arc_bme.navmap.adapter import MapPlanner


class P:
    def __init__(self, trav, cfg=None): self.trav = trav
    def plan(self, s, g, dyn=None):
        self.dyn = dyn
        if g[0] > 10: return NS(ok=False, reason="goal on a wall", code="goal_wall")
        return NS(ok=True, reason="", code="ok", waypoints=[(1.0, 0.0), (g[0], g[1])], length_m=g[0], carved_fraction=0.25, narrow=[])
    def turn_ok(self, x, y, r): return (x < 5, 0.1)


def trav():
    return NS(cls=np.ones((4, 5), np.uint8), floor_z=np.zeros((4, 5)), res=0.05, origin_x=0.0, origin_y=0.0, meta={"map_id": "abc", "mount": "inverted"})


def test_adapter_shapes():
    m = MapPlanner(P)
    assert m.map_status() == {"loaded": False}
    m.set_trav(trav(), "house")
    assert m.map_status()["map_id"] == "abc"
    r = m.plan((0, 0), (3.0, 0.0, 0.0), [(1, 1, "blocked")])
    assert r.ok and r.path[0] == (0, 0) and r.path[-1] == (3.0, 0.0) and r.unseen_frac == 0.25 and m.planner.dyn == [(1.0, 1.0)]
    assert not m.plan((0, 0), (11.0, 0, 0)).ok
    assert m.turn_clear(1, 0, 0.3) == (True, "")
    ok, why = m.turn_clear(6, 0, 0.3)
    assert not ok and "0.10 m" in why
