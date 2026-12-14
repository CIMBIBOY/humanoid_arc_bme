"""Client of the behaviour supervisor's local control socket (docs/behaviour_chain.md section 4).

The supervisor answers JSON requests on a ZMQ REP socket bound to loopback (default tcp://127.0.0.1:5571). This client is used by the
robot runtime (sub-mode reports), by the robot web server and by the Isaac UI server (the /api/behaviour/* proxy).

Every call has a timeout and never raises on a missing or silent supervisor: it returns {"ok": False, "error": ...}. After a timeout the
REQ socket is replaced (a REQ socket that sent without a reply cannot send again).
"""
from __future__ import annotations

import json
import threading

DEFAULT_ENDPOINT = "tcp://127.0.0.1:5571"
OPS = ("status", "getup", "stop", "damp", "resume", "release", "sub_mode", "auto_getup")


class BehaviourClient:
    def __init__(self, endpoint: str = DEFAULT_ENDPOINT, timeout_s: float = 0.5):
        import zmq
        self._zmq = zmq
        self._ctx = zmq.Context.instance()
        self.endpoint = endpoint
        self.timeout_ms = int(timeout_s * 1000)
        self._lock = threading.Lock()
        self._sock = None

    def _socket(self):
        if self._sock is None:
            s = self._ctx.socket(self._zmq.REQ)
            s.setsockopt(self._zmq.LINGER, 0)
            s.setsockopt(self._zmq.RCVTIMEO, self.timeout_ms)
            s.setsockopt(self._zmq.SNDTIMEO, self.timeout_ms)
            s.connect(self.endpoint)
            self._sock = s
        return self._sock

    def _drop(self) -> None:
        if self._sock is not None:
            self._sock.close(0)
            self._sock = None

    def request(self, op: str, **fields) -> dict:
        if op not in OPS:
            return {"ok": False, "error": f"unknown op {op!r}"}
        msg = json.dumps({"op": op, **fields}).encode()
        with self._lock:
            try:
                s = self._socket()
                s.send(msg)
                reply = json.loads(s.recv().decode())
            except self._zmq.Again:
                self._drop()
                return {"ok": False, "error": "supervisor not answering"}
            except (self._zmq.ZMQError, ValueError) as e:
                self._drop()
                return {"ok": False, "error": f"supervisor link: {e}"}
        return reply if isinstance(reply, dict) else {"ok": False, "error": "bad reply"}

    def status(self) -> dict:
        return self.request("status")

    def close(self) -> None:
        with self._lock:
            self._drop()


class SubModeReporter:
    """Robot runtime -> supervisor: the SONIC sub-mode ('grab' while TaskExecutor.grabbing(), else 'walk'). report() is called every
    stack tick and never blocks: a daemon thread sends the newest value on a change (retrying every retry_s until acknowledged) and
    re-sends it every resend_s even when acknowledged, so a restarted supervisor, or one that reset the sub-mode to walk at a new
    get-up, has the runtime's value again within resend_s; a slow or absent supervisor never delays the control tick."""

    def __init__(self, client: BehaviourClient, retry_s: float = 1.0, resend_s: float = 2.0, clock=None):
        import time
        self.client, self.retry_s, self.resend_s, self._clock = client, retry_s, resend_s, clock or time.monotonic
        self._acked_t = 0.0
        self._want: str | None = None
        self._acked: str | None = None
        self._evt = threading.Event()
        self.sent = self.failed = 0
        threading.Thread(target=self._run, name="behaviour-submode", daemon=True).start()

    def report(self, grabbing: bool) -> None:
        v = "grab" if grabbing else "walk"
        if v != self._want:
            self._want = v
            self._evt.set()

    def _run(self) -> None:
        while True:
            self._evt.wait(self.retry_s)
            self._evt.clear()
            want = self._want
            if want is None or (want == self._acked and self._clock() - self._acked_t < self.resend_s):
                continue
            r = self.client.request("sub_mode", value=want)
            if r.get("ok"):
                self._acked, self._acked_t = want, self._clock()
                self.sent += 1
            else:
                self.failed += 1
