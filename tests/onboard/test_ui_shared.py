"""The shared operator page (humanoid_arc_bme/ui): GET /api/capabilities on both servers, the /api/behaviour/* proxy to a fake supervisor
(a ZMQ REP socket on a free loopback port), STOP without the token reaching the supervisor, the token still required for getup / damp /
auto_getup / status, and a missing supervisor breaking nothing. Robot server over real HTTP (fake io); Isaac server with FastAPI's TestClient."""

import json
import re
import threading
import time
from unittest.mock import MagicMock

import pytest

zmq = pytest.importorskip("zmq")

from humanoid_arc_bme.onboard.runtime.cli import build_operator  # noqa: E402
from humanoid_arc_bme.ui import backend  # noqa: E402
from humanoid_arc_bme.ui.backend import BehaviourProxy, check_local_endpoint  # noqa: E402

from test_web import TOKEN, Args, req  # noqa: E402

STATUS = {"state": "LYING", "sub_mode": None, "pose": "supine", "plan": None, "plan_progress": None, "fall_guard": "armed",
          "sonic": {"running": False, "pid": None, "gate": None}, "auto_getup": False, "last_event": "landed supine",
          "events": [[1.0, "landed supine"]], "faults": [], "t": 1.0}


class FakeSupervisor:
    """A REP socket answering the section-4 protocol; records every request."""

    def __init__(self):
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.REP)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.bind("tcp://127.0.0.1:*")
        self.endpoint = self.sock.getsockopt(zmq.LAST_ENDPOINT).decode()
        self.got: list[dict] = []
        self._run = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        poller = zmq.Poller()
        poller.register(self.sock, zmq.POLLIN)
        while self._run:
            if not poller.poll(50):
                continue
            msg = json.loads(self.sock.recv())
            self.got.append(msg)
            op = msg["op"]
            if op == "status":
                rep = dict(STATUS)
            elif op == "getup":
                rep = {"ok": True, "state": "GETUP", "plan": "getup_back_i2w"}
            elif op == "damp" and STATUS.get("refuse_damp"):
                rep = {"ok": False, "error": "refused: upright"}
            else:
                rep = {"ok": True, "state": "STOPPED" if op == "stop" else STATUS["state"]}
            self.sock.send(json.dumps(rep).encode())

    def ops(self, op):
        return [m for m in self.got if m["op"] == op]

    def wait_for(self, op, seconds=2.0):
        t0 = time.time()
        while time.time() - t0 < seconds:
            if self.ops(op):
                return self.ops(op)
            time.sleep(0.02)
        return []

    def close(self):
        self._run = False
        self.th.join(1.0)
        self.sock.close(0)


def free_endpoint():
    """A loopback endpoint nobody listens on."""
    s = zmq.Context.instance().socket(zmq.REP)
    s.bind("tcp://127.0.0.1:*")
    ep = s.getsockopt(zmq.LAST_ENDPOINT).decode()
    s.close(0)
    return ep


@pytest.fixture()
def sup():
    s = FakeSupervisor()
    yield s
    s.close()


def robot_server(tmp_path, endpoint):
    rt, app, _ = build_operator(Args(tmp_path))
    app.behaviour = BehaviourProxy(endpoint, timeout_s=0.3)
    app.make_server()
    rt.start()
    app.start()
    return rt, app, f"http://127.0.0.1:{app.port}"


@pytest.fixture()
def robot(tmp_path, sup):
    rt, app, base = robot_server(tmp_path, sup.endpoint)
    yield rt, app, base, sup
    rt.close()
    app.close()


# ------------------------------------------------------------------------------------------------------------------ robot server
def test_robot_capabilities_need_the_token_and_list_robot_panels(robot):
    _rt, _app, base, _ = robot
    assert req(base + "/api/capabilities", token=None)[0] == 401
    code, body, _ = req(base + "/api/capabilities")
    caps = json.loads(body)
    assert code == 200 and caps["backend"] == "robot" and caps["behaviour_endpoint"].startswith("tcp://127.0.0.1:")
    p = set(caps["panels"])
    assert {"drive", "behaviour", "status", "damp", "release_vendor", "map2d", "preflight", "plots", "events", "logs", "say"} <= p
    assert not p & {"view3d", "faults", "doors", "scenario_reset", "sim_state"}       # sim-only panels never on the robot
    assert "lidar3d" not in p and "costmap" not in p                                  # this fake run has no lidar guard and no map


def test_robot_behaviour_proxy_and_token_rules(robot):
    _rt, app, base, sup = robot
    t = [0.0]

    def slow_clock():  # every request 1 s after the last: this test is about the token, not the rate limits
        t[0] += 1.0
        return t[0]
    app.clock = slow_clock
    assert req(base + "/api/behaviour/status", token=None)[0] == 401
    code, body, _ = req(base + "/api/behaviour/status")
    st = json.loads(body)
    assert code == 200 and st["available"] and st["state"] == "LYING" and st["pose"] == "supine"
    for path, body_ in (("getup", {"confirm_clear": True}), ("damp", {}), ("auto_getup", {"value": True}), ("resume", {}),
                        ("release", {"confirm_unsupervised": True})):
        assert req(base + "/api/behaviour/" + path, body_, token=None)[0] == 401, path
        assert req(base + "/api/behaviour/" + path, body_, token="wrong" * 5)[0] == 401, path
    assert not sup.ops("getup") and not sup.ops("damp") and not sup.ops("auto_getup") and not sup.ops("resume") and not sup.ops("release")
    assert req(base + "/api/behaviour/resume", {})[0] == 200 and sup.ops("resume") == [{"op": "resume"}]
    assert req(base + "/api/behaviour/release", {})[0] == 400 and not sup.ops("release")   # explicit confirmation required
    assert req(base + "/api/behaviour/release", {"confirm_unsupervised": True})[0] == 200
    assert sup.ops("release") == [{"op": "release", "confirm_unsupervised": True}]
    assert req(base + "/api/behaviour/getup", {})[0] == 400                          # the area-clear confirmation is required
    assert req(base + "/api/behaviour/getup", {"confirm_clear": "true"})[0] == 400   # literally true, not a string
    assert not sup.ops("getup")
    code, body, _ = req(base + "/api/behaviour/getup", {"confirm_clear": True})
    assert code == 200 and json.loads(body)["state"] == "GETUP"
    assert sup.ops("getup") == [{"op": "getup", "confirm_clear": True}]
    assert req(base + "/api/behaviour/auto_getup", {"value": 1})[0] == 400
    assert req(base + "/api/behaviour/auto_getup", {"value": True})[0] == 200 and sup.ops("auto_getup") == [{"op": "auto_getup", "value": True}]
    assert req(base + "/api/behaviour/damp", {})[0] == 200 and sup.ops("damp") == [{"op": "damp"}]
    STATUS["refuse_damp"] = True
    try:
        code, body, _ = req(base + "/api/behaviour/damp", {})
        assert code == 409 and "refused" in json.loads(body)["error"]
    finally:
        STATUS.pop("refuse_damp")


def test_robot_stop_without_token_reaches_the_supervisor(robot):
    rt, _app, base, sup = robot
    code, body, _ = req(base + "/api/behaviour/stop", {}, token=None)               # the supervisor's own STOP: no token
    assert code == 200 and json.loads(body)["state"] == "STOPPED" and len(sup.ops("stop")) == 1
    code, body, _ = req(base + "/api/stop", {}, token=None)                          # the page's STOP: runtime + supervisor
    j = json.loads(body)
    assert code == 200 and rt.sup.stop_latched and j["behaviour"] == "forwarded"
    assert len(sup.wait_for("stop") or []) >= 1 and _wait(lambda: len(sup.ops("stop")) == 2)


def _wait(cond, seconds=2.0):
    t0 = time.time()
    while time.time() - t0 < seconds:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_robot_without_supervisor_nothing_breaks(tmp_path):
    rt, app, base = robot_server(tmp_path, free_endpoint())
    try:
        code, body, _ = req(base + "/api/behaviour/status")
        st = json.loads(body)
        assert code == 200 and st["available"] is False and "not answering" in st["error"]
        t0 = time.time()
        code, body, _ = req(base + "/api/behaviour/status")                         # backed off: answered from the cache, no new timeout
        assert time.time() - t0 < 0.2 and json.loads(body)["available"] is False
        assert req(base + "/api/behaviour/getup", {"confirm_clear": True})[0] == 503
        t0 = time.time()
        code, body, _ = req(base + "/api/stop", {}, token=None)                     # the robot STOP does not wait for the missing supervisor
        assert code == 200 and json.loads(body)["confirmed"] and time.time() - t0 < 0.25 and rt.sup.stop_latched
        assert req(base + "/api/status")[0] == 200 and req(base + "/api/capabilities")[0] == 200
    finally:
        rt.close()
        app.close()


def test_robot_serves_every_page_file_without_token(robot):
    _rt, _app, base, _ = robot
    for name, ctype in backend.PAGE_FILES.items():
        code, body, h = req(base + "/" + name, token=None)
        assert code == 200 and h["Content-Type"] == ctype and body, name
    assert req(base + "/vendor/three/build/three.module.js", token=None)[0] == 404    # the robot page has no 3D view


# ------------------------------------------------------------------------------------------------------------------ Isaac UI server
@pytest.fixture()
def sim(sup):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from humanoid_arc_bme.isaac.ui.server import create_ui_app

    live = MagicMock()
    calls = []
    live.call = lambda request, **kw: calls.append(request) or {"ok": True, "confirmed": True}
    proxy = BehaviourProxy(sup.endpoint, timeout_s=0.3)
    yield TestClient(create_ui_app(live, "tok", behaviour=proxy)), sup, calls
    proxy.close()


def test_sim_capabilities(sim):
    c, _, _ = sim
    assert c.get("/api/capabilities").status_code == 401
    caps = c.get("/api/capabilities", headers={"Authorization": "Bearer tok"}).json()
    p = set(caps["panels"])
    assert caps["backend"] == "sim" and {"drive", "behaviour", "view3d", "faults", "doors", "scenario_reset", "gateway"} <= p
    assert not p & {"status", "release_vendor", "map2d", "plots", "logs", "damp"} and "navmap" not in p


def test_sim_behaviour_proxy_stop_and_token(sim):
    c, sup, calls = sim
    h = {"Authorization": "Bearer tok"}
    assert c.get("/api/behaviour/status").status_code == 401
    assert c.get("/api/behaviour/status", headers=h).json()["state"] == "LYING"
    for path, body in (("getup", {"confirm_clear": True}), ("damp", {}), ("auto_getup", {"value": False}), ("resume", {}),
                       ("release", {"confirm_unsupervised": True})):
        assert c.post("/api/behaviour/" + path, json=body).status_code == 401, path
    assert c.post("/api/behaviour/resume", headers=h).status_code == 200 and sup.ops("resume") == [{"op": "resume"}]
    assert c.post("/api/behaviour/release", json={}, headers=h).status_code == 400 and not sup.ops("release")
    assert c.post("/api/behaviour/release", json={"confirm_unsupervised": "true"}, headers=h).status_code == 422   # strict bool
    assert c.post("/api/behaviour/release", json={"confirm_unsupervised": True}, headers=h).status_code == 200 and sup.ops("release")
    assert c.post("/api/behaviour/getup", json={}, headers=h).status_code == 400
    assert c.post("/api/behaviour/getup", json={"confirm_clear": "true"}, headers=h).status_code == 422   # strict bool
    assert not sup.ops("getup")
    assert c.post("/api/behaviour/getup", json={"confirm_clear": True}, headers=h).json()["plan"] == "getup_back_i2w"
    assert c.post("/api/behaviour/damp", headers=h).status_code == 200 and sup.ops("damp")
    assert c.post("/api/behaviour/stop").json()["state"] == "STOPPED"               # no token
    r = c.post("/api/stop")                                                           # no token: the sim's STOP and the supervisor's
    assert r.status_code == 200 and r.json()["confirmed"] and calls == ["stop"]
    assert _wait(lambda: len(sup.ops("stop")) == 2)


def test_sim_page_has_the_import_map_and_the_files(sim):
    c, _, _ = sim
    page = c.get("/").text
    assert '<script type="importmap">' in page and page.index("importmap") < page.index("</head>")
    for name, ctype in backend.PAGE_FILES.items():
        r = c.get("/" + name)
        assert r.status_code == 200 and r.headers["content-type"] == ctype, name
    assert c.get("/ui/app.js").status_code == 404                                    # the old second page is gone


# ------------------------------------------------------------------------------------------------------------------ shared pieces
def test_endpoint_must_be_local():
    for ok in ("tcp://127.0.0.1:5571", "tcp://localhost:5571", "ipc:///tmp/behaviour"):
        assert check_local_endpoint(ok) == ok
    for bad in ("tcp://0.0.0.0:5571", "tcp://192.168.1.5:5571", "tcp://example.com:5571", "tcp://127.0.0.1", "http://127.0.0.1:5571"):
        with pytest.raises(ValueError):
            check_local_endpoint(bad)


def test_proxy_never_raises_and_backs_off():
    n = []

    class Broken:
        def __init__(self, *a):
            pass

        def request(self, op, **kw):
            n.append(op)
            raise RuntimeError("boom")

    t = [0.0]
    p = BehaviourProxy("tcp://127.0.0.1:5999", client_factory=Broken, clock=lambda: t[0])
    assert p.status()["available"] is False and n == ["status"]
    t[0] = 1.0
    assert p.status()["available"] is False and n == ["status"]                       # within retry_s: no new request
    t[0] = 2.5
    p.status()
    assert n == ["status", "status"]
    assert p.command("getup", {"confirm_clear": True})[0] == 503
    assert p.command("selfdestruct")[0] == 404


def test_page_is_csp_clean():
    """The robot server's CSP (script-src 'self', style-src 'self'): no inline script, inline style or event handler attribute in the page,
    no style= attributes in markup the scripts build, and no external URL anywhere."""
    html = (backend.STATIC / "index.html").read_text()
    assert not re.search(r"<script(?![^>]*\bsrc=)", html) and "<style" not in html
    assert not re.search(r"\sstyle\s*=", html) and not re.search(r"\son[a-z]+\s*=", html)
    for name in backend.PAGE_FILES:
        text = (backend.STATIC / name).read_text()
        assert not re.search(r"(src|href)\s*=\s*[\"']?(https?:)?//", text), name
        assert "https://" not in text and "http://" not in text, name
        if name.endswith(".js"):
            assert not re.search(r"style\s*=\s*[\"'\\]", text), name                  # innerHTML with style="..." would be refused
            assert "window.confirm(" not in text and "window.prompt(" not in text and "confirm(\"" not in text, name   # would freeze the heartbeat


def test_robot_task_row_keeps_davids_buttons():
    """The robot's task chips (Dávid's data-say row, incl. 'Arms down' after 'Stop task') all send their sentence via /api/say."""
    js = (backend.STATIC / "app.js").read_text()
    row = '["What do you see?", "what do you see"], ["Bring me the cup", "bring me the cup"], ["Release", "release"], ["Stop task", "stop"], ["Arms down", "arms down"]'
    assert row in js


def test_behaviour_panel_has_resume():
    """The panel's Resume button (POLICY_HOLD under SONIC -> forwarding again) calls the token-protected resume op."""
    from humanoid_arc_bme.ui.backend import STATIC
    html, js = (STATIC / "index.html").read_text(), (STATIC / "app.js").read_text()
    assert 'id="bh-resume"' in html and '$("bh-resume").onclick' in js and 'API.behaviour("resume")' in js
