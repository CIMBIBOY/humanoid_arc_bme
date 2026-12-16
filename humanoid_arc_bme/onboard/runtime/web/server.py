"""Operator web UI server: standard library only (http.server + JSON polling, no websockets, no CDN).

The page is the shared operator page (humanoid_arc_bme/ui/static, also served by the Isaac UI server); GET /api/capabilities tells it which
panels this backend supports. /api/behaviour/* is the behaviour supervisor (docs/behaviour_chain.md section 4) through ui.backend.BehaviourProxy.

Security model:
- Binds 127.0.0.1. The DEFAULT and recommended access is an SSH tunnel from the laptop
  (`ssh -L 8080:127.0.0.1:8080 <user>@<jetson>`). `--lan` (0.0.0.0) is refused by the CLI unless
  `--lan-plain-http-ack` is also given (UI-05): plain HTTP, so anyone on the network path can read the token and drive.
- A random token (printed once at startup) is required for every /api call (header `Authorization: Bearer <t>`; GET of
  camera images and log downloads may pass ?token=). The page reads it from the URL fragment (#token=...), which the
  browser never sends to the server.
- Exception: POST /api/stop works WITHOUT the token. Anyone who can reach the page can stop the robot; nobody without
  the token can move it. It also forwards an operator STOP to the behaviour supervisor (queued, the answer does not wait for it).
  The forward is retried in the background for a few seconds; its result is in /api/behaviour/status (last_stop). POST
  /api/behaviour/stop is the same STOP (same handler, no token, exempt from the limits); the other /api/behaviour/* calls need the token.
- While armed, only the client id that armed may send heartbeats (others can only STOP).
- UI-07: at most MAX_CONCURRENT requests are handled at once and each client IP at most RATE_PER_S requests per second
  (failed-auth requests AUTH_FAIL_PER_S); beyond that 503 / 429. STOP is exempt from both. status/plots never take the
  control lock. Camera PNGs are encoded once per frame.
- A heartbeat while the control loop is down answers 503 (the UI shows NO CONTROL LOOP).
"""

from __future__ import annotations

import collections
import hmac
import json
import math
import struct
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from humanoid_arc_bme.ui.backend import PAGE_FILES, STATIC, BehaviourProxy, capabilities

from ..costmap2d import costmap

STATIC_FILES = {"/": "index.html", **{"/" + name: name for name in PAGE_FILES}}
STOP_PATHS = ("/api/stop", "/api/behaviour/stop")   # the behaviour panel's Stop is the same STOP (runtime + supervisor), with its exemptions
MAX_BODY = 16 * 1024
MAX_CONCURRENT = 8  # request threads handled at once (STOP exempt)
SAFETY_SLOTS = 4    # extra slots only for /api/heartbeat: a slow poll (map, plots, resources) must never make the deadman heartbeat 503
RATE_PER_S = 60  # requests per second per client IP (one UI tab needs ~20: heartbeat 10, status 4, plots 2, camera 2...)
AUTH_FAIL_PER_S = 5  # failed-auth requests per second per client IP
CSP = "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'"


def _finite(o):
    """The same structure with every non-finite float replaced by None (JSON has no Infinity or NaN)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


def png_from_frame(fr, max_width: int = 320) -> bytes:
    """CameraFrame (rgb8 / bgr8 / mono8) -> PNG bytes, downscaled by striding to <= max_width. Standard library only."""
    ch = {"rgb8": 3, "bgr8": 3, "mono8": 1}.get(fr.encoding)
    if ch is None:
        raise ValueError(f"no preview for encoding {fr.encoding}")
    s = max(1, math.ceil(fr.width / max_width))
    w, h = len(range(0, fr.width, s)), len(range(0, fr.height, s))
    rows = []
    data = fr.data
    for y in range(0, fr.height, s):
        row = data[y * fr.width * ch:(y + 1) * fr.width * ch]
        if s == 1:
            px = row
        else:
            px = b"".join(row[x * ch:(x + 1) * ch] for x in range(0, fr.width, s))
        if fr.encoding == "bgr8":
            px = bytes(b for i in range(0, len(px), 3) for b in (px[i + 2], px[i + 1], px[i]))
        rows.append(b"\x00" + px)

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2 if ch == 3 else 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"".join(rows), 3)) + chunk(b"IEND", b"")


class WebApp:
    def __init__(self, runtime, token: str, host: str = "127.0.0.1", port: int = 8080, clock=time.monotonic, behaviour: BehaviourProxy | None = None):
        if not token or len(token) < 16:
            raise ValueError("token must be at least 16 characters")
        self.rt, self.token, self.host, self.port, self.clock = runtime, token, host, port, clock
        self.behaviour = behaviour if behaviour is not None else BehaviourProxy()   # lazy: no socket until the first request
        self._auth_fail_log = 0.0
        self._rate: dict[str, collections.deque] = {}
        self._fail: dict[str, collections.deque] = {}
        self._rate_lock = threading.Lock()
        self._busy = threading.BoundedSemaphore(MAX_CONCURRENT)
        self._hb_busy = threading.BoundedSemaphore(SAFETY_SLOTS)
        self._png: dict[str, tuple] = {}  # camera name -> (frame object id, stamp, png bytes)
        self.httpd: ThreadingHTTPServer | None = None
        self._thread = None

    # ---------------------------------------------------------------- dispatch (also called directly by tests)
    def authorized(self, headers, query) -> bool:
        h = headers.get("Authorization", "")
        tok = h[7:] if h.startswith("Bearer ") else headers.get("X-Token", "")
        if not tok:
            tok = (query.get("token") or [""])[0]
        return bool(tok) and hmac.compare_digest(tok.encode(), self.token.encode())

    def _over(self, table: dict, ip: str, limit: int) -> bool:
        """Sliding 1 s window per IP; True when this request exceeds `limit`."""
        now = self.clock()
        with self._rate_lock:
            q = table.setdefault(ip, collections.deque())
            while q and now - q[0] > 1.0:
                q.popleft()
            if len(q) >= limit:
                return True
            q.append(now)
            if len(table) > 256:  # bounded memory under a scan
                for k in [k for k, v in table.items() if not v][:128]:
                    del table[k]
            return False

    def handle(self, method: str, path: str, query: dict, headers, body: bytes, client_ip: str = "?") -> tuple[int, str, bytes]:
        """Returns (status, content type, body)."""
        if method == "POST" and path in STOP_PATHS:  # deliberately without the token, before any limit; both are the same full STOP
            try:
                confirmed = self.rt.stop("ui" if self.authorized(headers, {}) else f"ui_noauth:{client_ip}")
            finally:                                      # after the runtime STOP, never in its way (queued, not awaited), never lost
                seq = self.behaviour.stop_async()
            st = self.rt.sup.state
            return self._json({"ok": True, "confirmed": bool(confirmed) and st != "armed", "state": st,
                               "stop_latched": self.rt.sup.stop_latched, "behaviour": "forwarded", "behaviour_seq": seq})
        if self._over(self._rate, client_ip, RATE_PER_S):
            return 429, "application/json", b'{"error": "rate limit"}'
        if method == "GET" and path in STATIC_FILES:
            name = STATIC_FILES[path]
            return 200, PAGE_FILES[name], (STATIC / name).read_bytes()
        if not path.startswith("/api/"):
            return 404, "text/plain", b"not found"
        if path == "/api/ping":
            return self._json({"ok": True})
        if not self.authorized(headers, query if method == "GET" else {}):
            if self._over(self._fail, client_ip, AUTH_FAIL_PER_S):
                return 429, "application/json", b'{"error": "rate limit"}'
            now = self.clock()
            if now - self._auth_fail_log > 5.0:
                self._auth_fail_log = now
                self.rt._log_event("auth_failed", {"ip": client_ip, "path": path})
            return 401, "application/json", b'{"error": "token required"}'
        try:
            payload = json.loads(body or b"{}") if method == "POST" else {}
            if not isinstance(payload, dict):
                raise ValueError("JSON object expected")
            return self._route(method, path, query, payload, headers.get("X-Client", "anon"))
        except PermissionError as e:
            return 409, "application/json", json.dumps({"error": str(e)}).encode()
        except RuntimeError as e:  # ControlLoopDown: the control loop is not running
            return 503, "application/json", json.dumps({"error": str(e), "control_loop": "down"}).encode()
        except (ValueError, TypeError, KeyError) as e:
            return 400, "application/json", json.dumps({"error": f"{type(e).__name__}: {e}"}).encode()

    def _json(self, obj, code=200):
        try:
            body = json.dumps(obj, default=str, allow_nan=False)
        except ValueError:                       # an infinity or NaN (obstacle stage: "nothing in range") is not JSON: a browser cannot parse it
            body = json.dumps(_finite(obj), default=str, allow_nan=False)
        return code, "application/json", body.encode()

    def _route(self, method, path, query, p, client):
        rt = self.rt
        if method == "GET":
            if path == "/api/status":
                return self._json(rt.status())
            if path == "/api/capabilities":
                return self._json(self.capabilities())
            if path == "/api/behaviour/status":
                return self._json(self.behaviour.status())
            if path == "/api/plots":
                return self._json(rt.plots(float((query.get("since") or ["0"])[0])))
            if path.startswith("/api/camera/") and path.endswith(".png"):
                name = unquote(path[len("/api/camera/"):-4])
                fr = rt.frames.get(name)
                if fr is None:
                    return 404, "text/plain", b"no frame"
                c = self._png.get(name)
                if c is None or c[0] is not fr:
                    c = (fr, png_from_frame(fr))
                    self._png[name] = c
                return 200, "image/png", c[1]
            if path == "/api/lidar3d":                       # what the obstacle guard sees: the thinned scan + the returns behind its reading (read-only)
                dist = getattr(getattr(rt, "obstacle", None), "distance", None)
                if dist is None or not hasattr(dist, "view3d"):
                    return self._json({"error": "no lidar guard (start serve with a lidar obstacle source)", "available": False}, 404)
                try:
                    mx = int((query.get("max") or ["12000"])[0])
                except ValueError:
                    return self._json({"error": "max must be an integer"}, 400)
                return self._json(dist.view3d(max_points=max(500, min(20000, mx))))
            if path == "/api/costmap":
                mv = getattr(rt, "mapview", None)
                if mv is None:
                    return self._json({"error": "no map", "available": False}, 404)
                if hasattr(mv, "costmap"):          # map_process: computed there
                    return self._json(mv.costmap())
                idx, stamps, pose = mv.arrays()
                return self._json(costmap(idx, stamps, mv.voxel, None if pose is None else (pose["x"], pose["y"]), time.monotonic()))
            if path == "/api/walk":
                return self._json(rt.walk_settings())
            if path == "/api/map":
                mv = getattr(rt, "mapview", None)
                if mv is None:
                    return self._json({"error": "no map (start serve with --autonomy and a lidar/DLIO source)", "available": False}, 404)
                snap = mv.snapshot(since_version=int((query.get("since") or ["-1"])[0]),
                                   radius=min(30.0, float((query.get("radius") or ["12"])[0])),
                                   **({"max_points": 0} if (query.get("pts") or ["1"])[0] == "0" else {}))
                snap["goal"] = getattr(rt.nav, "path_pts", None) if rt.nav is not None else None
                snap["pose_fixes"] = getattr(getattr(rt, "mapsvc", None), "pose_fixes", 0)
                snap["person"] = getattr(rt, "_person", None)                       # follow hand: [ahead, left] m, robot frame
                return self._json(snap)
            if path == "/api/resources":
                mon = getattr(rt, "resources", None)
                return self._json(mon.latest() if mon is not None else {"error": "no monitor"}, 200 if mon is not None else 404)
            if path == "/api/logs":
                return self._json(rt.runlog.files())
            if path.startswith("/api/logs/"):
                name = unquote(path[len("/api/logs/"):])
                if name not in {f["name"] for f in rt.runlog.files()}:  # whitelist: no path traversal
                    return 404, "text/plain", b"no such log"
                return 200, "application/octet-stream", (rt.runlog.dir / name).read_bytes()
            return 404, "text/plain", b"not found"
        if path in ("/api/behaviour/getup", "/api/behaviour/damp", "/api/behaviour/resume", "/api/behaviour/release", "/api/behaviour/auto_getup"):
            code, r = self.behaviour.command(path.rsplit("/", 1)[1], p)
            return self._json(r, code)
        if path == "/api/walk":
            try:
                return self._json(rt.set_walk_settings(p, client=client))
            except (PermissionError, ValueError) as e:
                rt._log_event("walk_refused", {"asked": p, "why": str(e)})
                raise
        if path == "/api/follow":
            ok, why = rt.set_follow(str(p.get("mode", "off")), str(p.get("confirm", "")))
            return self._json({"ok": ok, "reason": why}, 200 if ok else 409)
        if path == "/api/say":
            return self._json(rt.say(p))
        if path == "/api/heartbeat":
            return self._json(rt.heartbeat(p, client=client))
        if path == "/api/obstacle/clear_memory":
            return self._json(rt.clear_obstacle_memory(str(p.get("confirm", "")), client=client))
        if path == "/api/arm/request":
            return self._json(rt.request_arm())
        if path == "/api/arm/confirm":
            ok, why = rt.confirm_arm(str(p.get("text", "")), client=client)
            return self._json({"ok": ok, "reason": why}, 200 if ok else 409)
        if path == "/api/disarm":
            return self._json({"ok": rt.disarm("operator")})
        if path == "/api/reset_stop":
            rt.reset_stop()
            return self._json({"ok": True})
        if path == "/api/damp":
            return self._json({"ok": True, "result": rt.damp()})
        if path == "/api/controller":
            ok, why = rt.select_controller(str(p.get("name", "")))
            return self._json({"ok": ok, "reason": why}, 200 if ok else 409)
        if path == "/api/walk_mode":
            m = p.get("mode")
            if m != "auto" and type(m) is not int:
                return self._json({"ok": False, "reason": "mode: 1, 2 or \"auto\""}, 400)
            ok, why = rt.set_walk_mode(m)
            return self._json({"ok": ok, "reason": why}, 200 if ok else 409)
        if path == "/api/release_vendor":
            ok, why = rt.release_vendor(str(p.get("text", "")))
            return self._json({"ok": ok, "reason": why}, 200 if ok else 409)
        if path == "/api/map/clear":
            mv = getattr(rt, "mapview", None)
            if mv is not None:
                mv.clear()
            return self._json({"ok": mv is not None})
        if path == "/api/goal/cancel":
            if rt.nav is None:
                return self._json({"ok": False}, 409)
            with rt.lock:
                rt.nav.stop()
            rt._log_event("goal_cancelled", {})
            return self._json({"ok": True})
        if path in ("/api/goto", "/api/waypoints") and getattr(rt.controller, "walk_mode", 1) != 1:
            return self._json({"ok": False, "reason": "navigation needs slow walk: change the mode on the Walking card"}, 409)
        if path == "/api/goto":
            # A goal in the ODOM frame (the frame the map shows). Only STARTS a path: the robot still moves only while armed
            # and while the HOLD input is pressed. Refused until DLIO delivers a pose.
            if rt.nav is None or not (hasattr(rt.nav, "plan_goal") or hasattr(rt.nav, "set_goal_odom")):
                return self._json({"ok": False, "reason": "no navigation module with map goals loaded"}, 409)
            raw = p.get("goals", [])
            if not isinstance(raw, list) or not raw or len(raw) > 20 or any(not isinstance(g, (list, tuple)) or len(g) != 2 for g in raw):
                raise ValueError("1..20 goals, each [x, y] metres in the odom frame")
            goals = [tuple(float(c) for c in g) for g in raw]
            if any(not math.isfinite(c) or abs(c) > 200 for g in goals for c in g):
                raise ValueError("goal coordinates must be finite and within 200 m")
            heading = p.get("heading")
            if heading is not None:
                heading = float(heading)
                if not math.isfinite(heading) or not hasattr(rt.nav, "plan_goal"):
                    raise ValueError("a goal heading must be a finite angle (rad) and needs map navigation")
            if hasattr(rt.nav, "plan_goal"):
                try:
                    with rt.lock:
                        rt.nav.stop()                                     # the old route ends now, also when the new one is refused
                        rt.nav.virtual = []                               # a new goal starts without the old "something stood here"
                        rt.require_release()
                    route = rt.nav.plan_goal(goals)                       # outside the lock: planning must not stall the control loop
                    route.heading = heading
                    with rt.lock:
                        info = rt.nav.start_goal(route)
                        rt.require_release()
                except ValueError as e:
                    return self._json({"ok": False, "reason": str(e)}, 409)
            else:
                with rt.lock:
                    info = rt.nav.set_goal_odom(goals)
            rt._log_event("goto_set", {"goals": goals, "info": info, "heading": heading})
            return self._json({"ok": True, "info": info})
        if path == "/api/waypoints":
            if rt.nav is None:
                return self._json({"ok": False, "reason": "no navigation module loaded"}, 409)
            wps = [tuple(float(c) for c in w) for w in p.get("waypoints", [])]
            if not wps:
                raise ValueError("no waypoints")
            with rt.lock:
                info = rt.nav.set_waypoints(wps)
                rt.require_release()
            rt._log_event("waypoints_set", {"waypoints": wps, "info": info})
            return self._json({"ok": True, "info": info})
        return 404, "text/plain", b"not found"

    def capabilities(self) -> dict:
        """GET /api/capabilities: the robot's panels, without the ones this run has no source for."""
        rt, drop = self.rt, []
        dist = getattr(getattr(rt, "obstacle", None), "distance", None)
        if dist is None or not hasattr(dist, "view3d"):
            drop.append("lidar3d")
        if getattr(rt, "mapview", None) is None:
            drop += ["lidar_map", "costmap", "map_clear"]
        if getattr(rt, "resources", None) is None:
            drop.append("resources")
        return capabilities("robot", drop=drop, behaviour_endpoint=self.behaviour.endpoint)

    # ---------------------------------------------------------------- http.server glue
    def make_server(self) -> ThreadingHTTPServer:
        app = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "g1_runtime"
            sys_version = ""

            def _do(self, method):
                u = urlparse(self.path)
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    return self._send(400, "text/plain", b"bad length")
                if n > MAX_BODY or n < 0:
                    return self._send(413, "text/plain", b"too large")
                is_stop = method == "POST" and u.path in STOP_PATHS
                sem = app._hb_busy if (method == "POST" and u.path == "/api/heartbeat") else app._busy
                got = sem.acquire(blocking=False)
                if not got and not is_stop:
                    return self._send(503, "application/json", b'{"error": "busy"}')
                try:
                    body = self.rfile.read(n) if n else b""
                    try:
                        code, ctype, data = app.handle(method, u.path, parse_qs(u.query), self.headers, body, self.client_address[0])
                    except Exception as e:  # noqa: BLE001 - never kill the server thread
                        code, ctype, data = 500, "application/json", json.dumps({"error": f"{type(e).__name__}: {e}"}).encode()
                    self._send(code, ctype, data)
                finally:
                    if got:
                        sem.release()

            def _send(self, code, ctype, data):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", CSP)
                self.send_header("Referrer-Policy", "no-referrer")
                if ctype == "application/octet-stream":
                    self.send_header("Content-Disposition", "attachment")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                self._do("GET")

            def do_POST(self):  # noqa: N802
                self._do("POST")

            def log_message(self, fmt, *args):  # heartbeats at 10 Hz would flood the console
                pass

        Handler.timeout = 5.0  # a stalled client cannot hold a request thread for long
        self.httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        return self.httpd

    def start(self) -> None:
        if self.httpd is None:
            self.make_server()
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="g1-web", daemon=True)
        self._thread.start()

    def close(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        self.behaviour.close()
