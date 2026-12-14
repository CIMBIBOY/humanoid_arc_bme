"""The one gateway to SONIC's ZMQ input (docs/behaviour_chain.md section 3).

  sonic side  PUB bound to tcp://127.0.0.1:<sonic_port> (5556); the deploy (--input-type zmq_manager) connects to it. The socket is
              sonic_start.ZmqTransport (peer monitor: `connected()` of the start sender).
  input side  SUB bound to <input_endpoint> (default tcp://127.0.0.1:5572; the runtime's GrootPlannerController CONNECTS a PUB to it
              with `groot.sonic_input_endpoint`). NOT 5557: the deploy binds its own ZMQ output there (--zmq-out-port default).

poll(forward) drains the input every supervisor tick. Messages are forwarded to SONIC only when the supervisor says so (state SONIC);
otherwise they are dropped and counted. A `command` with stop=1 (the deploy's 'O': the policy exits, the robot drops) is never
forwarded: stopping SONIC is the supervisor's job (stop gate + its own command). Undecodable messages are dropped.
The start sender of a get-up (sonic_start.SonicStarter: IDLE stream, start at the gate) sends through `starter_transport()`.
All calls come from the supervisor's single loop thread (ZMQ sockets are not thread-safe).
"""
from __future__ import annotations

from .standup_core import SS

DEFAULT_INPUT = "tcp://127.0.0.1:5572"


class _StarterTransport:
    """The gateway's PUB as a SonicStarter transport; close() is a no-op (the gateway outlives every get-up's starter)."""

    def __init__(self, pub):
        self.pub = pub

    def send(self, msg: bytes):
        self.pub.send(msg)

    def poll_peers(self) -> int:
        return self.pub.poll_peers()

    def close(self):
        pass


class SonicGateway:
    def __init__(self, sonic_port: int = 5556, input_endpoint: str = DEFAULT_INPUT, pub=None, sub=None):
        """`pub` / `sub` injectable for tests (pub: send, poll_peers, close; sub: recv_all() -> list[bytes], close)."""
        if pub is None:
            pub = SS.ZmqTransport(int(sonic_port), "127.0.0.1")
        if sub is None:
            sub = _ZmqSub(input_endpoint)
        self.pub, self.sub = pub, sub
        self.forwarded = self.dropped = self.refused_stop = self.bad = 0
        self.last_forward_t: float | None = None
        self.last_rx_t: float | None = None

    def starter_transport(self) -> _StarterTransport:
        return _StarterTransport(self.pub)

    def connected(self) -> bool:
        try:
            return self.pub.poll_peers() > 0
        except Exception:  # noqa: BLE001
            return False

    def send(self, msg: bytes) -> None:
        self.pub.send(msg)

    def send_idle(self) -> None:
        self.pub.send(SS.planner_idle_message())

    def poll(self, forward: bool, now: float) -> list[str]:
        """Drain the input; forward if `forward`. Returns notes for the event log (refused stop commands)."""
        notes = []
        for msg in self.sub.recv_all():
            self.last_rx_t = now
            try:
                topic, fields = SS.decode(msg)
            except Exception:  # noqa: BLE001
                self.bad += 1
                continue
            if topic == "command" and fields.get("stop"):
                self.refused_stop += 1
                notes.append("runtime sent the deploy's stop command (stop=1): not forwarded (use the supervisor's stop / damp)")
                continue
            if forward:
                self.pub.send(msg)
                self.forwarded += 1
                self.last_forward_t = now
            else:
                self.dropped += 1
        return notes

    def close(self) -> None:
        for s in (self.sub, self.pub):
            try:
                s.close()
            except Exception:  # noqa: BLE001
                pass


class _ZmqSub:
    def __init__(self, endpoint: str):
        import zmq
        self.zmq = zmq
        self.sock = zmq.Context.instance().socket(zmq.SUB)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.setsockopt(zmq.RCVHWM, 200)
        self.sock.setsockopt(zmq.SUBSCRIBE, b"")
        self.sock.bind(endpoint)

    def recv_all(self, limit: int = 200) -> list[bytes]:
        out = []
        while len(out) < limit:
            try:
                out.append(self.sock.recv(flags=self.zmq.NOBLOCK))
            except self.zmq.Again:
                break
        return out

    def close(self):
        self.sock.close(0)
