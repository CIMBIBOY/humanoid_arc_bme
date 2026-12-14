"""The ONE place that makes the get-up engine importable: standup/runner and standup/scripted use flat imports (`import getup_runner`,
`from balance import ...`), so their folders go on sys.path here and nowhere else in humanoid_arc_bme. Everything in behaviour/ imports
the engine through this module:

    G   standup/runner/getup_runner.py    (Sample, Cmd, DdsLink, decide_estop, quat_to_rot, tilt_deg, load_layout, ...)
    GS  standup/runner/getup_scripted.py  (ScriptedRunner, load_checked)
    SS  standup/runner/sonic_start.py     (SonicStarter, ZmqTransport, message builders, deploy_pids, deploy_env_check)
    FG  standup/scripted/fall_guard.py    (FallGuard, classify_pose)
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNNER_DIR = REPO / "standup" / "runner"
SCRIPTED_DIR = REPO / "standup" / "scripted"
for _p in (SCRIPTED_DIR, RUNNER_DIR):              # runner first on the path (its getup_runner is the current one)
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import fall_guard as FG  # noqa: E402
import getup_runner as G  # noqa: E402
import getup_scripted as GS  # noqa: E402
import sonic_start as SS  # noqa: E402

__all__ = ["FG", "G", "GS", "SS", "REPO", "RUNNER_DIR", "SCRIPTED_DIR"]
