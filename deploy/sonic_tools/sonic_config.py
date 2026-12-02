"""Reads config/sonic.yaml, checks it, and prints `export SONIC_*=...` lines for deploy/sonic (bash). Exit 2 + message on a bad config."""
from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
TOP = {"tmux_session", "deploy", "ui", "logging", "vendor", "send"}
BINDS = {"tailscale", "lan", "localhost"}


class ConfigError(ValueError):
    pass


def load(path: Path | str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(cfg, dict):
        raise ConfigError("sonic.yaml must be a mapping")
    unknown = set(cfg) - TOP
    if unknown:
        raise ConfigError(f"unknown key(s): {sorted(unknown)}")
    if cfg.get("logging") != "always":
        raise ConfigError("logging must stay 'always': a run without logs is not allowed")
    ui, dep, off = cfg.get("ui") or {}, cfg.get("deploy") or {}, cfg.get("vendor") or {}
    for key, kind in (("slam", bool), ("obstacle_guard", bool), ("mapping", bool)):
        if not isinstance(ui.get(key), kind):
            raise ConfigError(f"ui.{key} must be true or false")
    if ui["obstacle_guard"] and not ui["slam"]:
        raise ConfigError("ui.obstacle_guard needs ui.slam: true (the guard reads the lidar); a guard without a lidar is refused")
    if ui.get("bind") not in BINDS:
        raise ConfigError(f"ui.bind must be one of {sorted(BINDS)}")
    limits = ui.get("limits")
    if not isinstance(limits, str) or not (REPO / "config" / limits).is_file():
        raise ConfigError(f"ui.limits: config/{limits} does not exist")
    if not isinstance(ui.get("extra_args", []), list):
        raise ConfigError("ui.extra_args must be a list")
    if not isinstance(cfg.get("tmux_session"), str) or not cfg["tmux_session"]:
        raise ConfigError("tmux_session must be a name")
    if not isinstance(dep.get("dir"), str) or not isinstance(dep.get("input_type"), str):
        raise ConfigError("deploy.dir and deploy.input_type are required")
    if not isinstance(off.get("vendor_mode"), str) or not isinstance(off.get("confirm"), bool):
        raise ConfigError("vendor.vendor_mode (name) and vendor.confirm (true/false) are required")
    if not isinstance((cfg.get("send") or {}).get("target"), str) or ":" not in cfg["send"]["target"]:
        raise ConfigError("send.target must look like user@host:/path/")
    return cfg


def sensors_file(cfg: dict) -> str:
    ui = cfg["ui"]
    if not ui["slam"]:
        return ""
    return "config/autonomy_lidar.yaml" if ui["obstacle_guard"] else "config/autonomy_noguard.yaml"


def exports(cfg: dict) -> str:
    ui, dep, off = cfg["ui"], cfg["deploy"], cfg["vendor"]
    env = {
        "SONIC_TMUX": cfg["tmux_session"],
        "SONIC_DEPLOY_DIR": os.path.expanduser(dep["dir"]),
        "SONIC_INPUT": dep["input_type"],
        "SONIC_LIMITS": ui["limits"],
        "SONIC_BIND": ui["bind"],
        "SONIC_SLAM": "1" if ui["slam"] else "0",
        "SONIC_GUARD": "1" if ui["obstacle_guard"] else "0",
        "SONIC_SENSORS": sensors_file(cfg),
        "G1_NO_MAP": "0" if ui["mapping"] else "1",
        "SONIC_EXTRA": " ".join(shlex.quote(str(a)) for a in ui.get("extra_args", [])),
        "SONIC_VENDOR_MODE": off["vendor_mode"],
        "SONIC_SEND_TARGET": cfg["send"]["target"],
        "SONIC_OFF_CONFIRM": "1" if off["confirm"] else "0",
    }
    return "\n".join(f"export {k}={shlex.quote(v)}" for k, v in env.items())


if __name__ == "__main__":
    try:
        print(exports(load(sys.argv[1] if len(sys.argv) > 1 else REPO / "config" / "sonic.yaml")))
    except (ConfigError, OSError, yaml.YAMLError) as exc:
        print(f"sonic config error: {exc}", file=sys.stderr)
        sys.exit(2)
