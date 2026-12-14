"""What the two servers of the operator page share: the page's files, the capability list and the behaviour supervisor proxy.

The page (static/) is served by the robot runtime's web server (onboard/runtime/web/server.py, standard library) and by the Isaac UI server
(isaac/ui/server.py, FastAPI). Each server keeps its own security model (token, bind address, STOP without token, rate limits); this module
holds no HTTP code, only what both answer the same way:

- GET /api/capabilities: which panels the backend supports (`capabilities`), so robot-only and sim-only panels show only where they work.
- /api/behaviour/{status,getup,stop,damp,resume,release,auto_getup}: the behaviour supervisor (docs/behaviour_chain.md section 4) through
  `behaviour.client.BehaviourClient` (`BehaviourProxy`). A missing supervisor is an answer ({"available": false}), never an exception.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from humanoid_arc_bme.behaviour.endpoint import check_local_endpoint, resolve  # noqa: F401 - check_local_endpoint: re-exported

STATIC = Path(__file__).resolve().parent / "static"
JS = "application/javascript; charset=utf-8"
PAGE_FILES = {"index.html": "text/html; charset=utf-8", "style.css": "text/css; charset=utf-8", "app.js": JS, "view3d.js": JS,
              "map2d.js": JS, "hbworker.js": JS}

# the sim's 3D view: a pinned three.js download (./setup.sh, checksum-verified); only the Isaac server serves it and adds the import map
THREE_DIR = Path(__file__).resolve().parents[2] / "assets" / "web" / "three-0.170.0"
THREE_FILES = ("build/three.module.js", "examples/jsm/controls/OrbitControls.js")
IMPORTMAP = ('<script type="importmap">\n{"imports": {"three": "/vendor/three/build/three.module.js",\n'
             '             "three/addons/": "/vendor/three/examples/jsm/"}}\n</script>\n')

# Panels of the page that differ by backend (each name is a data-cap in index.html or a has() in the page's JS). The Drive card (arm,
# hold to run, joystick, keys) and STOP are on every backend and need no capability. Common: tell (sentences), cameras, behaviour.
COMMON_PANELS = ("tell", "cameras", "behaviour")
ROBOT_PANELS = ("status", "controller", "reset_stop", "damp", "release_vendor", "walk_settings", "drive_modes", "map2d", "lidar_map", "lidar3d", "costmap",
                "goto", "map_clear", "preflight", "resources", "plots", "events", "logs", "say", "robot_json")
SIM_PANELS = ("view3d", "doors", "faults", "scenario_reset", "parser", "detector", "safety_gate", "standins", "sim_state")


def capabilities(backend: str, drop=(), add=(), **info) -> dict:
    """The answer of GET /api/capabilities. `backend` is "robot" or "sim"; `drop` / `add` adjust the panel set to what this run has."""
    if backend not in ("robot", "sim"):
        raise ValueError("backend: robot | sim")
    panels = (set(COMMON_PANELS) | set(ROBOT_PANELS if backend == "robot" else SIM_PANELS) | set(add)) - set(drop)
    return {"backend": backend, "title": "G1 Operator" if backend == "robot" else "G1 Simulation", "panels": sorted(panels), **info}


# ----------------------------------------------------------------------------------------------------------- behaviour supervisor proxy
BEHAVIOUR_COMMANDS = ("getup", "stop", "damp", "resume", "release", "auto_getup")
LINK_ERRORS = ("supervisor not answering", "supervisor link", "bad reply", "no behaviour client", "no supervisor endpoint")   # no answer at all
STOP_FORWARD_S = 3.0                       # the supervisor STOP forward retries this long (each try: one client timeout)
STOP_TRY_S = 1.0                           # one STOP try waits this long: a supervisor answers within a 20 ms tick; a short try made a slow
                                           # (loaded) one count as "NOT reached" while it did receive every retried stop


def _link_failed(reply: dict) -> bool:
    return isinstance(reply, dict) and reply.get("ok") is False and str(reply.get("error", "")).startswith(LINK_ERRORS)


class BehaviourProxy:
    """The servers' side of /api/behaviour/*. Never raises and never blocks a request longer than the client timeout.

    - status(): cached 0.25 s (several tabs, one request); after a failed request the next try waits `retry_s`, so a missing supervisor
      costs one timeout per `retry_s`, not one per poll.
    - command(op, body): getup needs {"confirm_clear": true} (the operator confirmed the 2 m area is clear), auto_getup {"value": bool}.
    - stop_async(): what the page's STOP sends besides the runtime STOP: queued to one worker thread so the runtime STOP answers at once;
      retried for STOP_FORWARD_S until the supervisor answers. Its result is `last_stop` ({seq, result: pending | stopped | refused |
      not reached}), part of status(). STOP has its own client (socket), so it never waits behind a status poll.
    - endpoint: given, else config/behaviour.yaml's control_endpoint (behaviour.endpoint). A bad or missing one never raises: the
      proxy answers {"available": false, "error": ...} and the page shows it; the servers and their STOP start as usual.
    """

    def __init__(self, endpoint: str | None = None, timeout_s: float = 0.4, retry_s: float = 2.0, client_factory=None, clock=time.monotonic,
                 error: str = "", forward_s: float = STOP_FORWARD_S):
        self.endpoint, err = ("", error) if error else resolve(endpoint)
        self.config_error = f"no supervisor endpoint: {err}" if err else ""
        self.forward_s = forward_s
        self.timeout_s, self.retry_s, self.clock = timeout_s, retry_s, clock
        self._factory = client_factory
        self._clients: dict = {}
        self._lock = threading.Lock()
        self._cache: tuple[float, dict] | None = None
        self._down_since: float | None = None
        self._down_error = ""
        self._stop_evt = threading.Event()
        self._stop_thread: threading.Thread | None = None
        self._stop_seq = 0
        self.last_stop: dict | None = None                       # the last forwarded STOP: {seq, t, result, reply} (shown by status)

    def _client(self, which: str):
        if self.config_error:
            return None, self.config_error
        with self._lock:
            c = self._clients.get(which)
            if c is None:
                try:
                    timeout = STOP_TRY_S if which == "stop" else self.timeout_s
                    if self._factory is not None:
                        c = self._factory(self.endpoint, timeout)
                    else:
                        from humanoid_arc_bme.behaviour.client import BehaviourClient
                        c = BehaviourClient(self.endpoint, timeout_s=timeout)
                except Exception as e:  # noqa: BLE001 - no pyzmq on this machine: the panel says so
                    return None, f"no behaviour client: {type(e).__name__}: {e}"
                self._clients[which] = c
            return c, ""

    def _request(self, which: str, op: str, **fields) -> dict:
        c, err = self._client(which)
        if c is None:
            return {"ok": False, "error": err}
        try:
            return c.request(op, **fields)
        except Exception as e:  # noqa: BLE001 - the client should not raise; a page must never see a 500 for it
            return {"ok": False, "error": f"supervisor link: {type(e).__name__}: {e}"}

    def _down(self, reply: dict) -> dict:
        self._down_since, self._down_error = self.clock(), str(reply.get("error", "supervisor not answering"))
        return {"available": False, "error": self._down_error, "endpoint": self.endpoint}

    def status(self) -> dict:
        now = self.clock()
        if self._cache is not None and now - self._cache[0] < 0.25:
            return self._cache[1]
        if self._down_since is not None and now - self._down_since < self.retry_s:
            out = {"available": False, "error": self._down_error, "endpoint": self.endpoint, "retry_in_s": round(self.retry_s - (now - self._down_since), 1)}
        else:
            r = self._request("status", "status")
            if _link_failed(r) or not isinstance(r, dict) or "state" not in r:
                out = self._down(r if isinstance(r, dict) else {})
            else:
                self._down_since = None
                out = {"available": True, **r}
        if self.last_stop is not None:
            out = {**out, "last_stop": self.last_stop}
        self._cache = (self.clock(), out)
        return out

    def command(self, op: str, body: dict | None = None) -> tuple[int, dict]:
        """(HTTP status, answer). 400 for a malformed request, 503 when no supervisor answers, 409 when it refused, else 200."""
        body = body if isinstance(body, dict) else {}
        if op not in BEHAVIOUR_COMMANDS:
            return 404, {"ok": False, "error": f"unknown behaviour command {op!r}"}
        fields: dict = {}
        if op == "getup":
            if body.get("confirm_clear") is not True:
                return 400, {"ok": False, "error": "get up needs confirm_clear: true (the operator confirms nobody and nothing is within 2 m)"}
            fields["confirm_clear"] = True
        elif op == "auto_getup":
            if type(body.get("value")) is not bool:
                return 400, {"ok": False, "error": "auto_getup needs value: true or false"}
            fields["value"] = body["value"]
        elif op == "release":
            if body.get("confirm_unsupervised") is not True:
                return 400, {"ok": False, "error": "release needs confirm_unsupervised: true (SONIC keeps running WITHOUT the supervisor)"}
            fields["confirm_unsupervised"] = True
        r = self._request("stop" if op == "stop" else "cmd", op, **fields)
        self._cache = None                                        # the next status shows the effect
        if op == "stop":
            self._record_stop(None, r)
        if _link_failed(r) or not isinstance(r, dict):
            return 503, {"ok": False, **self._down(r if isinstance(r, dict) else {})}
        self._down_since = None
        return (409 if r.get("ok") is False else 200), {"available": True, **r}

    def _record_stop(self, seq: int | None, r: dict) -> None:
        reached = isinstance(r, dict) and not _link_failed(r)
        result = ("stopped" if r.get("ok") is not False else "refused") if reached else "not reached"
        with self._lock:
            if seq is None:
                self._stop_seq += 1
                seq = self._stop_seq
            elif seq != self._stop_seq:
                return                                           # a newer STOP is on its way: its result is the one to show
            self.last_stop = {"seq": seq, "t": time.time(), "result": result, "reply": r}
            self._cache = None

    def stop_async(self) -> int:
        """Forward an operator STOP to the supervisor without waiting for it (call it after the runtime STOP, in a finally).
        Returns the forward's number: status()["last_stop"] with that seq (or later) carries its result."""
        with self._lock:
            self._stop_seq += 1
            seq = self._stop_seq
            self.last_stop = {"seq": seq, "t": time.time(), "result": "pending"}
            self._cache = None
            self._stop_evt.set()
            if self._stop_thread is None:
                self._stop_thread = threading.Thread(target=self._stop_worker, name="behaviour-stop", daemon=True)
                self._stop_thread.start()
        return seq

    def _stop_worker(self) -> None:
        while True:
            self._stop_evt.wait(30.0)
            with self._lock:                                     # checked under the lock: a STOP set just now is never lost
                if not self._stop_evt.is_set():
                    self._stop_thread = None                     # idle: the next STOP starts a new worker
                    return
                self._stop_evt.clear()
                seq = self._stop_seq
            deadline = time.monotonic() + self.forward_s
            while True:                                          # until the supervisor answers, a newer STOP comes, or forward_s
                r = self._request("stop", "stop")
                if not _link_failed(r) or self.config_error or time.monotonic() >= deadline or self._stop_evt.wait(0.2):
                    break
            self._record_stop(seq, r)

    def close(self) -> None:
        with self._lock:
            for c in self._clients.values():
                try:
                    c.close()
                except Exception:  # noqa: BLE001
                    pass
            self._clients.clear()
