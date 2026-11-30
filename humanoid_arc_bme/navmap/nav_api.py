"""Thin HTTP/JSON API for the goal service (implementer B). A FastAPI sub-app, mounted at /nav by the gateway / LiveSim (one line, S-1/R-1):

    app.mount("/nav", create_nav_app(goal_service, token))

Same bearer-token rule as the command gateway (constant-time compare, fail closed). STOP is NOT duplicated here: the operator's token-free
POST /api/stop stays the only stop route; /nav/cancel (token) ends a goal session and tags its stop as the service's own.
`planner` is the assumed navmap planner/map object: map_status(), layers() -> dict(origin=(x, y), res, cls=uint8[h, w], legend={code: name},
floor_z=float[h, w] | None). Unknown/optional pieces: `reloc(x, y, yaw) -> dict` and `load_map(name) -> dict` callables, both optional.
"""

from __future__ import annotations

import hmac
import logging
from typing import Any, Callable

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictStr

log = logging.getLogger(__name__)
HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}


class _Goal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: float
    y: float
    z: float = 0.0


class _Confirm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: StrictStr = Field(min_length=1, max_length=64)
    accept_relaxations: bool = False


class _Pose(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: float
    y: float
    yaw: float = 0.0


class _Name(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: StrictStr = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_.-]+$")


def rle(a: np.ndarray) -> list:
    """Row-major run-length encoding [value, count, value, count, ...] of an integer array (compact for mostly uniform grids)."""
    f = np.asarray(a).ravel()
    if f.size == 0:
        return []
    cut = np.flatnonzero(np.diff(f)) + 1
    starts = np.concatenate(([0], cut))
    counts = np.diff(np.concatenate((starts, [f.size])))
    out: list = []
    for v, n in zip(f[starts].tolist(), counts.tolist()):
        out += [v, n]
    return out


def layers_payload(layers: dict) -> dict:
    cls = np.asarray(layers["cls"], dtype=np.uint8)
    h, w = cls.shape
    out: dict[str, Any] = {"origin": [float(layers["origin"][0]), float(layers["origin"][1])], "res": float(layers["res"]), "w": w, "h": h,
                           "legend": {str(k): v for k, v in layers["legend"].items()}, "cls_rle": rle(cls)}
    fz = layers.get("floor_z")
    if fz is not None:
        mm = np.where(np.isfinite(fz), np.round(np.asarray(fz, dtype=float) * 1000.0), -32768).astype(np.int16)
        out["floor_z_mm_rle"] = rle(mm)          # -32768 = floor height unknown
    return out


def create_nav_app(service, token: str, *, planner=None, reloc: Callable[..., dict] | None = None,
                   load_map: Callable[[str], dict] | None = None) -> FastAPI:
    if not token:
        raise ValueError("token must be a non-empty string")
    planner = planner if planner is not None else service.planner
    app = FastAPI(title="humanoid_arc nav", docs_url=None, redoc_url=None, openapi_url=None)

    def auth(request: Request) -> None:
        h = request.headers.get("authorization")
        if h is None or not h.startswith("Bearer ") or not hmac.compare_digest(h[7:].encode(), token.encode()):
            raise HTTPException(401, "invalid or missing token", headers={"WWW-Authenticate": "Bearer"})

    dep = [Depends(auth)]

    @app.middleware("http")
    async def headers(request: Request, call_next):
        r = await call_next(request)
        r.headers.update(HEADERS)
        return r

    @app.exception_handler(Exception)
    async def boom(request: Request, exc: Exception) -> JSONResponse:
        log.error("nav error on %s", request.url.path, exc_info=exc)
        return JSONResponse({"detail": "internal error"}, status_code=500, headers=HEADERS)

    @app.get("/status", dependencies=dep)
    def status() -> dict:
        return service.status()

    @app.get("/state", dependencies=dep)
    def state() -> dict:
        st = service.status()
        return {k: st.get(k) for k in ("state", "id", "reason", "replans", "walked_m", "leg", "legs", "phase", "path", "goal", "limits")}

    @app.get("/map", dependencies=dep)
    def map_status() -> dict:
        return planner.map_status()

    @app.get("/layers", dependencies=dep)
    def layers() -> dict:
        if not planner.map_status().get("loaded"):
            return {"loaded": False}
        return {"loaded": True, **layers_payload(planner.layers())}

    @app.post("/goal", dependencies=dep)
    def goal(g: _Goal) -> dict:
        return service.set_goal(g.x, g.y, g.z)

    @app.post("/confirm", dependencies=dep)
    def confirm(c: _Confirm) -> dict:
        return service.confirm(c.id, c.accept_relaxations)

    @app.post("/cancel", dependencies=dep)
    def cancel() -> dict:
        return service.cancel("api")

    @app.post("/reloc", dependencies=dep)
    def do_reloc(p: _Pose) -> dict:
        if reloc is None:
            return {"accepted": False, "reason": "relocalisation is not available in this build"}
        return reloc(p.x, p.y, p.yaw)

    @app.post("/map/load", dependencies=dep)
    def do_load(n: _Name) -> dict:
        if load_map is None:
            return {"accepted": False, "reason": "map loading is not available in this build"}
        if service.s is not None and service.s.state == "RUNNING":
            return {"accepted": False, "reason": "a goal is running"}
        return load_map(n.name)

    return app
