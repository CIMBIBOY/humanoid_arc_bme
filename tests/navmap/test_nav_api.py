import numpy as np
from fastapi.testclient import TestClient

from humanoid_arc_bme.navmap.nav_api import create_nav_app, layers_payload, rle
from humanoid_arc_bme.navmap.service import GoalService
from tests.navmap.test_goal_service import FakeGateway, FakePlanner, make

H = {"Authorization": "Bearer tok"}


def client():
    svc, gw, pl, env, clock, _ = make()
    pl.layers = lambda: {"origin": (-1.0, -2.0), "res": 0.1, "cls": np.array([[1, 1, 3], [0, 2, 2]], dtype=np.uint8), "floor_z": np.array([[0, 0, np.nan], [0, 0, 0.5]]),
                         "legend": {0: "unknown", 1: "floor", 2: "obstacle", 3: "carved"}}
    return TestClient(create_nav_app(svc, "tok")), svc, gw


def test_rle_roundtrip():
    a = np.array([[1, 1, 3], [3, 2, 2]])
    r = rle(a)
    assert r == [1, 2, 3, 2, 2, 2]
    assert np.repeat(r[0::2], r[1::2]).tolist() == a.ravel().tolist()


def test_auth_required_everywhere():
    c, *_ = client()
    for m, p in (("get", "/status"), ("get", "/layers"), ("post", "/goal"), ("post", "/confirm"), ("post", "/cancel")):
        assert getattr(c, m)(p).status_code == 401
    assert c.get("/status", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_goal_confirm_cancel_flow_and_layers():
    c, svc, gw = client()
    r = c.post("/goal", json={"x": 3, "y": 0, "z": 0}, headers=H).json()
    assert r["accepted"] and r["confirm_with"]["id"] == r["id"]
    assert c.post("/confirm", json={"id": r["id"], "accept_relaxations": True}, headers=H).json()["started"]
    assert c.get("/state", headers=H).json()["state"] == "RUNNING"
    assert c.post("/cancel", headers=H).json()["state"] == "STOPPED"
    assert gw.stops
    lay = c.get("/layers", headers=H).json()
    assert lay["w"] == 3 and lay["h"] == 2 and lay["legend"]["3"] == "carved" and lay["floor_z_mm_rle"][0] == 0


def test_refusal_and_bad_body():
    c, svc, gw = client()
    svc.planner.fail = "wall / furniture"
    assert c.post("/goal", json={"x": 1, "y": 0}, headers=H).json() == {"accepted": False, "reason": "wall / furniture"}
    assert c.post("/goal", json={"x": "a"}, headers=H).status_code == 422
    assert c.post("/goal", json={"x": 1, "y": 0, "extra": 1}, headers=H).status_code == 422
