"""The supervisor's local control socket (docs/behaviour_chain.md section 4): ZMQ REP, JSON in / out, loopback only.

poll(handler) answers every pending request without blocking (called once per supervisor tick, from the loop thread, so a request
never races the state machine). A request that is not a JSON object gets {"ok": false, "error": ...}; the handler's reply is sent as
JSON (numpy scalars as plain numbers). Client: behaviour/client.py.
"""
from __future__ import annotations

import json

import numpy as np

from .client import DEFAULT_ENDPOINT


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def is_loopback_endpoint(ep: str) -> bool:
    host = ep.split("://", 1)[-1].rsplit(":", 1)[0]
    return host.startswith("127.") or host in ("localhost", "[::1]")


class ControlServer:
    def __init__(self, endpoint: str = DEFAULT_ENDPOINT):
        if not is_loopback_endpoint(endpoint):
            raise ValueError(f"control endpoint {endpoint} is not loopback (the runtime / UI proxy it with their token rules)")
        import zmq
        self.zmq = zmq
        self.sock = zmq.Context.instance().socket(zmq.REP)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.bind(endpoint)
        self.endpoint = endpoint
        self.served = 0

    def poll(self, handler, limit: int = 20) -> int:
        n = 0
        while n < limit and self.sock.poll(0):
            raw = self.sock.recv()
            try:
                req = json.loads(raw.decode())
                rep = handler(req) if isinstance(req, dict) else {"ok": False, "error": "request must be a JSON object"}
            except ValueError as e:
                rep = {"ok": False, "error": f"bad JSON: {e}"}
            self.sock.send(json.dumps(rep, default=_jsonable).encode())
            n += 1
        self.served += n
        return n

    def close(self) -> None:
        self.sock.close(0)
