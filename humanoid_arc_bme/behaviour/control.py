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

    def poll(self, handler, limit: int = 20) -> int:
        """Answer up to `limit` waiting requests; every request gets exactly one reply (REP), whatever it contains: a multipart
        message, bad UTF-8 / JSON, JSON nested past the parser's recursion limit, a handler exception, an unserialisable reply."""
        n = 0
        while n < limit and self.sock.poll(0):
            parts = self.sock.recv_multipart()
            try:
                if len(parts) != 1:
                    raise ValueError(f"{len(parts)} message parts (one JSON object expected)")
                req = json.loads(parts[0].decode())
                rep = handler(req) if isinstance(req, dict) else {"ok": False, "error": "request must be a JSON object"}
                out = json.dumps(rep, default=_jsonable).encode()
            except Exception as e:  # noqa: BLE001 - the loop's thread: nothing a client sends may end it
                out = json.dumps({"ok": False, "error": f"bad request: {type(e).__name__}: {str(e)[:200]}"}).encode()
            self.sock.send(out)
            n += 1
        return n

    def close(self) -> None:
        self.sock.close(0)
