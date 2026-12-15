"""HTTP side of the live view: the shared operator page (humanoid_arc_bme/ui/static, also served by the robot runtime's web server), a small
JSON / JPEG API over `LiveSim`, the stack's own command gateway under /gw and the behaviour supervisor under /api/behaviour/*.

Everything except the page itself, its three.js files and STOP (/api/stop, /api/behaviour/stop) needs the bearer token. Bind it to loopback
or a Tailscale address only (`command_gateway.check_bind_host` is applied by `serve`).
"""


# No `from __future__ import annotations` here: FastAPI resolves the handlers' annotations (Request, the request models) at run time,
# and with string annotations the nested handlers lose them and every request fails with 422.
import hmac
import threading

from humanoid_arc_bme.ui.backend import IMPORTMAP, PAGE_FILES, STATIC, THREE_DIR, THREE_FILES, BehaviourProxy, capabilities  # noqa: F401 - THREE_DIR: patched by tests


class ClientTracker:
    """Which page clients (X-Client ids) sent a heartbeat within `window_s`: the page warns when a second one is connected (a hidden tab
    throttled to 1 Hz next to the live one makes the deadman see an erratic heartbeat). Display only: nothing here touches the deadman."""

    def __init__(self, window_s: float = 3.0, clock=None):
        import time
        self.window_s, self.clock, self._seen, self._lock = window_s, clock or time.monotonic, {}, threading.Lock()

    def seen(self, client: str) -> int:
        now = self.clock()
        with self._lock:
            self._seen[client] = now
            for k in [k for k, t in self._seen.items() if now - t > self.window_s]:
                del self._seen[k]
            return len(self._seen)


def page_html() -> str:
    """The shared page with the import map of the 3D view's three.js (only this server serves three.js; the robot page has no 3D view)."""
    return (STATIC / "index.html").read_text().replace("</head>", IMPORTMAP + "</head>", 1)


def create_ui_app(live, token: str, nav_planner=None, t_gmap_odom=lambda: (0.0, 0.0, 0.0), behaviour: "BehaviourProxy | None" = None):
    from fastapi import Body, Depends, FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    from pydantic import BaseModel

    from humanoid_arc_bme.onboard.runtime.command_gateway import StackCommandService, create_app

    if not token:
        raise ValueError("a token is required")
    app = FastAPI(title="G1 simulation view", docs_url=None, redoc_url=None, openapi_url=None)
    ses = live.ses
    behaviour = behaviour if behaviour is not None else BehaviourProxy()     # the sim supervisor; lazy, no socket until asked

    def auth(request: Request) -> None:
        got = request.headers.get("authorization", "")
        if not hmac.compare_digest(got.encode("utf-8", "replace"), f"Bearer {token}".encode()):
            raise HTTPException(status_code=401, detail="token")

    def client_of(request: Request) -> str:
        return (request.headers.get("x-client") or "ui")[:40]

    tracker = ClientTracker()

    class Heartbeat(BaseModel):
        held: bool = False
        mode: str = "ros"
        vx: float = 0.0
        vy: float = 0.0
        wz: float = 0.0

    class Goal(BaseModel):
        x: float
        y: float

    class Waypoints(BaseModel):
        points: list[list[float]]

    class Door(BaseModel):
        door: str
        open: bool

    class Mode(BaseModel):
        mode: str

    class Fault(BaseModel):
        name: str
        on: bool

    @app.get("/", response_class=HTMLResponse)
    @app.get("/index.html", response_class=HTMLResponse)
    def index() -> str:
        return page_html()

    def page_file(name: str):
        def serve_file() -> Response:
            return Response(content=(STATIC / name).read_bytes(), media_type=PAGE_FILES[name], headers={"Cache-Control": "no-store"})
        return serve_file

    for name in PAGE_FILES:                                         # the page's own files: no token, like the page
        if name != "index.html":
            app.add_api_route("/" + name, page_file(name), methods=["GET"])

    # no token: a module import cannot send one, and these are public library files
    if not all((THREE_DIR / f).is_file() for f in THREE_FILES):
        print(f"[ui] three.js is missing in {THREE_DIR}: the 3D view will not load. Run ./setup.sh", flush=True)

    @app.get("/vendor/three/{name:path}")
    def three(name: str) -> Response:
        if name not in THREE_FILES or not (THREE_DIR / name).is_file():
            raise HTTPException(status_code=404, detail="not found (run ./setup.sh)")
        return Response(content=(THREE_DIR / name).read_bytes(), media_type="application/javascript; charset=utf-8")

    @app.get("/api/capabilities", dependencies=[Depends(auth)])
    def caps() -> dict:
        return capabilities("sim", add=["navmap"] if nav_planner is not None else [], behaviour_endpoint=behaviour.endpoint)

    @app.get("/api/behaviour/status", dependencies=[Depends(auth)])
    def behaviour_status() -> dict:
        return behaviour.status()

    def behaviour_answer(op: str, body: dict) -> JSONResponse:
        code, r = behaviour.command(op, body)
        return JSONResponse(r, status_code=code)

    @app.post("/api/behaviour/getup", dependencies=[Depends(auth)])
    def behaviour_getup(body: dict = Body(default_factory=dict)) -> JSONResponse:    # the proxy checks it (400, as on the robot)
        return behaviour_answer("getup", body)

    @app.post("/api/behaviour/damp", dependencies=[Depends(auth)])
    def behaviour_damp() -> JSONResponse:
        return behaviour_answer("damp", {})

    @app.post("/api/behaviour/resume", dependencies=[Depends(auth)])
    def behaviour_resume() -> JSONResponse:
        return behaviour_answer("resume", {})

    @app.post("/api/behaviour/release", dependencies=[Depends(auth)])
    def behaviour_release(body: dict = Body(default_factory=dict)) -> JSONResponse:   # the proxy checks confirm_unsupervised (400)
        return behaviour_answer("release", body)

    @app.post("/api/behaviour/auto_getup", dependencies=[Depends(auth)])
    def behaviour_auto_getup(body: dict = Body(default_factory=dict)) -> JSONResponse:
        return behaviour_answer("auto_getup", body)

    @app.get("/api/plan", dependencies=[Depends(auth)])
    def plan() -> dict:
        return live.plan

    @app.post("/api/heartbeat", dependencies=[Depends(auth)])
    def heartbeat(hb: Heartbeat, request: Request) -> dict:
        """The operator's hold-to-run heartbeat, as the robot's UI sends it. No heartbeat, no motion: the runtime's deadman."""
        st = dict(live.snap["state"])
        st["clients"] = tracker.seen(client_of(request))
        try:
            st["heartbeat"] = ses.rt.heartbeat(hb.model_dump(), client=client_of(request))
        except Exception as exc:  # noqa: BLE001 - refused heartbeats are shown, not raised
            st["heartbeat_error"] = f"{type(exc).__name__}: {exc}"[:160]
        return st

    @app.get("/api/img/{name}.jpg", dependencies=[Depends(auth)])
    def image(name: str) -> Response:
        got = live.image(name)
        if got is None:
            raise HTTPException(status_code=404, detail="no such image yet")
        return Response(content=got[1], media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Frame": str(got[0])})

    @app.get("/api/cloud", dependencies=[Depends(auth)])
    def cloud() -> JSONResponse:
        return JSONResponse(live.snap["cloud"] or {"frame": -1, "scan": [], "map": [], "trail": []})

    @app.get("/api/geometry.bin", dependencies=[Depends(auth)])
    def geometry() -> Response:
        return Response(content=live.view.geometry, media_type="application/octet-stream")

    @app.get("/api/poses", dependencies=[Depends(auth)])
    def poses() -> JSONResponse:
        return JSONResponse(live.snap.get("poses") or {"t": 0.0, "bodies": []})

    @app.get("/api/points.bin", dependencies=[Depends(auth)])
    def points() -> Response:
        return Response(content=live.snap.get("points") or b"\0\0\0\0", media_type="application/octet-stream",
                        headers={"Cache-Control": "no-store", "X-Frame": str(live.snap["frame"])})

    @app.post("/api/waypoints", dependencies=[Depends(auth)])
    def waypoints(w: Waypoints) -> dict:
        return live.call("waypoints", points=w.points)

    @app.post("/api/door", dependencies=[Depends(auth)])
    def door(d: Door) -> dict:
        return live.call("door", door=d.door, open=d.open)

    @app.get("/api/guard", dependencies=[Depends(auth)])
    def guard() -> JSONResponse:
        """The safety gate's flagged points (world cm) and corridor; `available` false when the source has nothing to show."""
        return JSONResponse(live.guard())

    @app.post("/api/clear_memory", dependencies=[Depends(auth)])
    def clear_memory() -> dict:
        return live.call("clear_memory")

    @app.get("/api/map", dependencies=[Depends(auth)])
    def lidar_map() -> dict:
        return {"cells": live.map_cells()}

    @app.post("/api/stop")
    @app.post("/api/behaviour/stop")                                 # the behaviour panel's Stop is the same full STOP
    def stop() -> dict:                                              # no token: STOP must always work
        try:
            r = live.call("stop", timeout=1.0)                       # the sim first, as on the robot
        finally:
            seq = behaviour.stop_async()                             # then the supervisor: queued and retried, never lost, never awaited
        return {**r, "behaviour": "forwarded", "behaviour_seq": seq}

    @app.post("/api/arm", dependencies=[Depends(auth)])
    def arm(request: Request) -> dict:
        return live.call("arm", client=client_of(request))

    @app.post("/api/disarm", dependencies=[Depends(auth)])
    def disarm() -> dict:
        return live.call("disarm")

    @app.post("/api/reset", dependencies=[Depends(auth)])
    def reset() -> dict:
        return live.call("reset", timeout=30.0)

    @app.post("/api/goal", dependencies=[Depends(auth)])
    def goal(g: Goal) -> dict:
        return live.call("goal", x=g.x, y=g.y)

    @app.post("/api/parser", dependencies=[Depends(auth)])
    def parser(m: Mode) -> dict:
        return live.call("parser", mode=m.mode)

    @app.post("/api/fault", dependencies=[Depends(auth)])
    def fault(f: Fault) -> dict:
        return live.call("fault", name=f.name, on=f.on)

    # the stack's own gateway (text -> parse -> confirm -> execute), exactly as on the robot
    app.mount("/gw", create_app(StackCommandService(ses.stack, lambda: ses.loop.latest, ses.loop.lock), token, clock=lambda: live.sim.t))
    if nav_planner is not None:                                      # click-to-go (navmap): /nav/* on the same token, T_gmap_odom identity in the sim (S-1)
        from humanoid_arc_bme.navmap.sim_glue import attach_nav
        live.nav = attach_nav(app, live, token, nav_planner, t_gmap_odom)
    return app


def serve(live, token: str, host: str, port: int, nav_planner=None, behaviour_endpoint: str | None = None) -> threading.Thread:
    """Run the app with uvicorn in a daemon thread. `host` must be loopback or a Tailscale address. `behaviour_endpoint`: the supervisor's control
    socket; default config/behaviour.yaml (or G1_BEHAVIOUR_ENDPOINT)."""
    import uvicorn

    from humanoid_arc_bme.behaviour.endpoint import resolve
    from humanoid_arc_bme.onboard.runtime.command_gateway import check_bind_host

    check_bind_host(host)
    sup_ep, sup_err = resolve(behaviour_endpoint)                    # config/behaviour.yaml control_endpoint, as on the robot
    print(f"[ui] behaviour supervisor: {sup_ep}" if sup_ep else f"[ui] behaviour panel OFF ({sup_err})", flush=True)
    app = create_ui_app(live, token, nav_planner, behaviour=BehaviourProxy(sup_ep, error=sup_err))
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning", access_log=False))
    th = threading.Thread(target=server.run, name="ui-server", daemon=True)
    th.start()
    return th
