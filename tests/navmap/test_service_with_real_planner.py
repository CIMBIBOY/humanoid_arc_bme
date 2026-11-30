"""GoalService + adapter + implementer A's Planner on a rasterised room with a door (fake gateway)."""
from humanoid_arc_bme.navmap.adapter import MapPlanner
from humanoid_arc_bme.navmap.nav_api import layers_payload
from humanoid_arc_bme.navmap.planner import Planner
from humanoid_arc_bme.navmap.service import GoalConfig, GoalService
from humanoid_arc_bme.navmap.truth_raster import Scene
from tests.navmap.test_goal_service import FakeGateway


def mk():
    sc = Scene(bounds=(-1.0, -3.0, 9.0, 3.0))
    sc.floor_patch((-0.5, -2.5, 8.5, 2.5), 0.0)
    for w in ((-0.5, -2.5, 8.5, -2.5), (-0.5, 2.5, 8.5, 2.5), (-0.5, -2.5, -0.5, 2.5), (8.5, -2.5, 8.5, 2.5)):
        sc.wall(*w)
    sc.wall_with_door(4.0, -2.5, 2.5, -0.43, 0.43)
    mp = MapPlanner(Planner)
    mp.set_trav(sc.rasterise(), "test")
    return mp


def test_click_through_door_and_refusals_and_layers():
    mp = mk()
    gw = FakeGateway()
    env = {"pose": (1.0, 0.0, 0.0), "pose_healthy": True, "held": True, "mode": "ros", "armed": True, "fault": "", "min_walk_mps": 0.3}
    svc = GoalService(gw, mp, lambda: dict(env), lambda: (0.0, 0.0, 0.0), GoalConfig(smooth_path=False), lambda: 0.0)
    r = svc.set_goal(7.0, 0.0, 0.0)
    assert r["accepted"], r
    assert r["length_m"] >= 6.0 and r["unseen_frac"] == 0.0
    assert svc.confirm(r["id"], True)["started"]
    assert len(gw.routes[0].waypoints) == 1
    bad = svc.set_goal(4.0, 1.5, 0.0)                      # on the wall segment beside the door
    assert not bad["accepted"] and bad["reason"]
    st = mp.map_status()
    assert st["loaded"] and st["size"][0] > 100
    lay = layers_payload(mp.layers())
    assert lay["w"] == st["size"][0] and lay["cls_rle"] and lay["legend"]["3"]
