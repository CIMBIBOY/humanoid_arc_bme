"""Where the behaviour supervisor's control socket is: ONE source, the supervisor's own config file.

`control_endpoint` in config/behaviour.yaml (the file `python -m humanoid_arc_bme.behaviour run` reads by default) is what the
supervisor binds. The robot web server, the Isaac UI server and the runtime's sub-mode reporter all read it from there, so nobody
keeps a second copy of the port. G1_BEHAVIOUR_ENDPOINT may override it (tests, a second sim), through the same loopback check.
A supervisor started with another --config or --control is NOT found here: start the servers with the same G1_BEHAVIOUR_ENDPOINT.
A config without control_endpoint means the client's DEFAULT_ENDPOINT, as for the supervisor itself (cli.py).
Light module (yaml only): the web servers import it without the supervisor's dependencies.
"""
from __future__ import annotations

import ipaddress
import os
from pathlib import Path
from urllib.parse import urlparse

CONFIG = Path(__file__).resolve().parents[2] / "config" / "behaviour.yaml"     # = behaviour.cli.DEFAULT_CONFIG
ENV = "G1_BEHAVIOUR_ENDPOINT"


def check_local_endpoint(endpoint: str) -> str:
    """The supervisor's socket is local only (contract: 127.0.0.1): refuse any other host. Returns the endpoint or raises ValueError."""
    u = urlparse(endpoint)
    if u.scheme == "ipc":
        return endpoint
    if u.scheme != "tcp" or not u.port:
        raise ValueError(f"behaviour endpoint {endpoint!r}: tcp://127.0.0.1:PORT expected")
    host = u.hostname or ""
    if host != "localhost":
        try:
            if not ipaddress.ip_address(host).is_loopback:
                raise ValueError
        except ValueError:
            raise ValueError(f"behaviour endpoint {endpoint!r} is not loopback: the supervisor is local only") from None
    return endpoint


def supervisor_endpoint(config: str | Path | None = None) -> str:
    """G1_BEHAVIOUR_ENDPOINT if set, else `control_endpoint` of the supervisor's config file; loopback-checked. Raises ValueError."""
    env = os.environ.get(ENV)
    if env:
        return check_local_endpoint(env)
    path = Path(config) if config is not None else CONFIG
    try:
        import yaml
        cfg = yaml.safe_load(path.read_text()) or {}
    except Exception as e:  # noqa: BLE001 - missing file, bad yaml, no pyyaml: one error type for the callers
        raise ValueError(f"cannot read {path}: {type(e).__name__}: {e}") from None
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: a mapping expected")
    from .client import DEFAULT_ENDPOINT
    return check_local_endpoint(str(cfg.get("control_endpoint") or DEFAULT_ENDPOINT))


def resolve(endpoint: str | None = None) -> tuple[str, str]:
    """(endpoint, "") or ("", error): `endpoint` if given, else `supervisor_endpoint()`. Never raises (a UI must start without it)."""
    try:
        return (check_local_endpoint(endpoint) if endpoint else supervisor_endpoint()), ""
    except ValueError as e:
        return "", str(e)
