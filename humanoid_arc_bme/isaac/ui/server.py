"""HTTP side of the live view: one page, a small JSON / JPEG API over `LiveSim`, and the stack's own command gateway under /gw.

Everything except the page itself, its three.js files and STOP needs the bearer token. Bind it to loopback or a Tailscale address only
(`command_gateway.check_bind_host` is applied by `serve`).
"""


# No `from __future__ import annotations` here: FastAPI resolves the handlers' annotations (Request, the request models) at run time,
# and with string annotations the nested handlers lose them and every request fails with 422.
import hmac
import threading
from pathlib import Path

STATIC = Path(__file__).resolve().parent / "static"
THREE_DIR = Path(__file__).resolve().parents[3] / "assets" / "web" / "three-0.170.0"      # filled by ./setup.sh
THREE_FILES = ("build/three.module.js", "examples/jsm/controls/OrbitControls.js")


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


def create_ui_app(live, token: str, nav_planner=None, t_gmap_odom=lambda: (0.0, 0.0, 0.0)):
    from fastapi import Depends, FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    from pydantic import BaseModel

    from humanoid_arc_bme.onboard.runtime.command_gateway import StackCommandService, create_app

    if not token:
        raise ValueError("a token is required")
    app = FastAPI(title="G1 simulation view", docs_url=None, redoc_url=None, openapi_url=None)
    ses = live.ses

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
    def index() -> str:
        return (STATIC / "index.html").read_text()

    # no token: a module import cannot send one, and these are public library files
    if not all((THREE_DIR / f).is_file() for f in THREE_FILES):
        print(f"[ui] three.js is missing in {THREE_DIR}: the 3D view will not load. Run ./setup.sh", flush=True)

    @app.get("/vendor/three/{name:path}")
    def three(name: str) -> Response:
        if name not in THREE_FILES or not (THREE_DIR / name).is_file():
            raise HTTPException(status_code=404, detail="not found (run ./setup.sh)")
        return Response(content=(THREE_DIR / name).read_bytes(), media_type="application/javascript; charset=utf-8")

    # the shared operator UI (same files the robot server serves): /ui/ talks to this server's heartbeat, cloud, plan and fault routes
    ui_dir = Path(__file__).resolve().parents[2] / "onboard" / "runtime" / "web" / "static"
    ui_files = {"": ("index.html", "text/html; charset=utf-8"), "index.html": ("index.html", "text/html; charset=utf-8"),
                "app.js": ("app.js", "application/javascript; charset=utf-8"), "style.css": ("style.css", "text/css; charset=utf-8")}

    @app.get("/ui/{name:path}")
    def shared_ui(name: str) -> Response:
        if name not in ui_files:
            raise HTTPException(status_code=404, detail="not found")
        f, ctype = ui_files[name]
        return Response(content=(ui_dir / f).read_bytes(), media_type=ctype, headers={"Cache-Control": "no-store"})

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
    def stop() -> dict:                                              # no token: STOP must always work
        return live.call("stop", timeout=1.0)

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


def serve(live, token: str, host: str, port: int, nav_planner=None) -> threading.Thread:
    """Run the app with uvicorn in a daemon thread. `host` must be loopback or a Tailscale address."""
    import uvicorn

    from humanoid_arc_bme.onboard.runtime.command_gateway import check_bind_host

    check_bind_host(host)
    server = uvicorn.Server(uvicorn.Config(create_ui_app(live, token, nav_planner), host=host, port=port, log_level="warning", access_log=False))
    th = threading.Thread(target=server.run, name="ui-server", daemon=True)
    th.start()
    return th
