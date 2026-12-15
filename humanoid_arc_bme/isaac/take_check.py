"""Checks of a recorded showcase take against the demo chain, from the take's own logs (pure: no Isaac).

The chain, per cycle: get-up -> SONIC -> nav mission (safety armed; a block makes it replan) -> grab sub-mode at the object ->
the object lifted -> placed on a support -> walk sub-mode again -> large push -> fall guard -> FALL_REFLEX -> SETTLE -> get-up.
After the last cycle the robot stands (SONIC) at the end.

Sources (a run folder of scripts/isaac/e2e.sh):
  physics/supervisor.log    the behaviour supervisor's transitions "[behaviour NEW] OLD -> NEW (...)" and "sub-mode walk|grab" lines
  replay/robot.*            root pose (x y z qw qx qy qz) + joints, sim time (isaac/replay.py)
  replay/scene.*            per object 7 columns (x y z qw qx qy qz), then door angles
  showcase_timeline.json    the driver's steps (scripts/isaac/showcase.py)
Each check returns (ok, message); `check_take` runs them all.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

TRANSITION = re.compile(r"\[behaviour (\w+)\] (\w+) -> (\w+)")
SUB_MODE = re.compile(r"sub-mode (walk|grab)\b")


def transitions(log_text: str) -> list[tuple[str, str]]:
    """(from, to) of every supervisor state change of the take, in order. The take ends at the operator's stop (the session's
    shutdown: "-> POLICY_HOLD (operator stop ..." and what follows is not part of it)."""
    out = []
    for m in TRANSITION.finditer(log_text):
        if log_text[m.end():m.end() + 16].startswith(" (operator stop"):
            break
        out.append((m.group(2), m.group(3)))
    return out


def sub_modes(log_text: str) -> list[str]:
    """The SONIC sub-mode changes, in order, with repeats of the same mode collapsed."""
    out: list[str] = []
    for m in SUB_MODE.finditer(log_text):
        if not out or out[-1] != m.group(1):
            out.append(m.group(1))
    return out


def check_supervisor(trs: list[tuple[str, str]], cycles: int) -> tuple[bool, str]:
    """cycles x (SONIC -> FALL_REFLEX -> DAMP -> SETTLE -> GETUP -> HANDOVER -> SONIC) after the first get-up; no other damping."""
    to_sonic = sum(1 for a, b in trs if (a, b) == ("HANDOVER", "SONIC"))
    falls = sum(1 for a, b in trs if (a, b) == ("SONIC", "FALL_REFLEX"))
    other_damp = [(a, b) for a, b in trs if b == "DAMP" and a != "FALL_REFLEX"]
    ok = to_sonic >= cycles + 1 and falls == cycles and not other_damp
    return ok, f"get-ups to SONIC {to_sonic} (need {cycles + 1}), pushes caught by the fall guard {falls} (need {cycles}), other damping {other_damp or 'none'}"


def check_grab(modes: list[str], cycles: int) -> tuple[bool, str]:
    """Each cycle enters the grab sub-mode (guards off) and returns to walk (guards on)."""
    grabs = sum(1 for a, b in zip(modes, modes[1:]) if (a, b) == ("grab", "walk"))
    return grabs >= cycles, f"grab -> walk sub-mode rounds {grabs} (need {cycles}); sequence {' '.join(modes) or '-'}"


def _tilt_deg(q) -> float:
    w, x, y, z = q
    up_z = 1.0 - 2.0 * (x * x + y * y)                    # world z of the body z axis
    return math.degrees(math.acos(max(-1.0, min(1.0, up_z))))


def object_moves(t: np.ndarray, rows: np.ndarray, names: list[str], lift_m: float = 0.05, moved_m: float = 0.25) -> list[dict]:
    """Objects that rose >= lift_m above their start height and ended >= moved_m away: start / end pose, peak lift, end tilt."""
    out = []
    for i, name in enumerate(names):
        p = rows[:, 7 * i:7 * i + 3]
        q = rows[:, 7 * i + 3:7 * i + 7]
        if not np.all(np.isfinite(p[[0, -1]])):
            continue
        lift = float(np.nanmax(p[:, 2]) - p[0, 2])
        moved = float(np.hypot(*(p[-1, :2] - p[0, :2])))
        if lift >= lift_m and moved >= moved_m:
            k = int(np.nanargmax(p[:, 2]))
            out.append({"id": name, "start": p[0].round(3).tolist(), "end": p[-1].round(3).tolist(), "lift_m": round(lift, 3),
                        "t_peak": round(float(t[k]), 2), "moved_m": round(moved, 3), "end_tilt_deg": round(_tilt_deg(q[-1]), 1)})
    return out


def check_objects(moves: list[dict], cycles: int, support_min_z: float = 0.55, max_tilt_deg: float = 20.0) -> tuple[bool, str]:
    """cycles objects picked and placed upright on a support (not dropped on the floor)."""
    placed = [m for m in moves if m["end"][2] >= support_min_z and m["end_tilt_deg"] <= max_tilt_deg]
    desc = "; ".join(f"{m['id']} lift {m['lift_m']} m, moved {m['moved_m']} m, end z {m['end'][2]}, tilt {m['end_tilt_deg']} deg" for m in moves) or "none"
    return len(placed) >= cycles, f"placed upright on a support {len(placed)} (need {cycles}): {desc}"


def check_standing_end(robot_t: np.ndarray, robot_rows: np.ndarray, t_end: float | None = None, min_z: float = 0.65) -> tuple[bool, str]:
    """The robot stands at `t_end` (the video's last frame; default: the last logged sample)."""
    k = len(robot_t) - 1 if t_end is None else int(np.clip(np.searchsorted(robot_t, t_end), 0, len(robot_t) - 1))
    z = float(robot_rows[k, 2])
    return z >= min_z, f"pelvis height at t={robot_t[k]:.1f} s (the end) {z:.2f} m (standing >= {min_z})"


def check_timeline(timeline: list[dict]) -> tuple[bool, str]:
    """Every driver step ended ok; and at least one nav mission replanned (the reroute)."""
    bad = [f"{s['step']}={s.get('result')}" for s in timeline if s.get("result") != "ok"]
    replans = sum(int(m.group(1)) for s in timeline for m in re.finditer(r"replans? (\d+)", str(s.get("detail") or "")))
    return not bad and replans > 0, f"steps not ok: {bad or 'none'}; replans reported {replans} (need > 0)"


def load_track(folder: Path, name: str):
    from humanoid_arc_bme.isaac.replay_log import Track
    tr = Track.load(folder, name)
    return tr.t, tr.rows, tr.meta


def check_take(run: Path, cycles: int = 2, t_end: float | None = None) -> list[tuple[str, bool, str]]:
    """All checks of one run folder: [(name, ok, message)]. A missing log fails its checks (named), it does not raise."""
    run = Path(run)
    out: list[tuple[str, bool, str]] = []

    def guarded(names, fn):
        try:
            out.extend(fn())
        except (OSError, KeyError, ValueError) as e:            # a log that is missing or unreadable fails its checks
            out.extend((n, False, f"cannot check: {e}") for n in names)

    def sup():
        log = (run / "physics" / "supervisor.log").read_text(errors="replace")
        return [("supervisor chain", *check_supervisor(transitions(log), cycles)), ("grab sub-mode", *check_grab(sub_modes(log), cycles))]

    def tracks():
        rt, rrows, _ = load_track(run / "replay", "robot")
        st, srows, smeta = load_track(run / "replay", "scene")
        return [("pick and place", *check_objects(object_moves(st, srows, smeta["objects"]), cycles)), ("standing at the end", *check_standing_end(rt, rrows, t_end))]

    def steps():
        return [("driver steps + reroute", *check_timeline(json.loads((run / "showcase_timeline.json").read_text())["timeline"]))]

    guarded(["supervisor chain", "grab sub-mode"], sup)
    guarded(["pick and place", "standing at the end"], tracks)
    guarded(["driver steps + reroute"], steps)
    return out
