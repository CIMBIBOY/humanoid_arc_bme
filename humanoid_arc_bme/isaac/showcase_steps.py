"""The step sequencer of the scripted demo take (scripts/isaac/showcase.py): pure Python, no Isaac, no HTTP.

A take is a list of `Step`s. Each step's `run(ctx)` waits (with `wait_until`) on the state of the session and returns a short detail text, or raises
`StepFailed` / `StepTimeout`. `run_steps` runs them in order, writes a timeline entry per step (sim time, wall time, result, detail) and keeps a
`StatusFile` current: the text source of the video overlay.

The status file (JSON, written atomically; the same text as one line in `<path>.txt`):
    {"n": 3, "of": 14, "step": "walk_to_table", "text": "Walking to the table", "state": "running" | "ok" | "failed" | "timeout" | "skipped" | "done",
     "detail": "...", "t_sim": 41.2}
The overlay shows `text` (and may add "n/of" and `state`).
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

RESULTS = ("ok", "failed", "timeout", "skipped")


class StepFailed(Exception):
    """The step ran and the session did something other than wanted (the message is the detail logged)."""


class StepTimeout(StepFailed):
    """The awaited state did not come within the step's time."""


@dataclass
class Step:
    name: str
    text: str                                   # what the video overlay shows while the step runs
    run: Callable[[object], str | None]         # run(ctx) -> detail; raises StepFailed / StepTimeout
    on_fail: str = "continue"                   # "abort": the take ends here and the steps after it are logged as skipped

    def __post_init__(self) -> None:
        if self.on_fail not in ("continue", "abort"):
            raise ValueError("on_fail: continue | abort")


def wait_until(pred: Callable[[], object], timeout_s: float, what: str, poll_s: float = 0.25,
               clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep, fail_if: Callable[[], str | None] | None = None):
    """Poll `pred` until it returns something truthy (returned). `fail_if` -> a reason ends the wait at once with StepFailed. Else StepTimeout."""
    t_end = clock() + timeout_s
    while True:
        got = pred()
        if got:
            return got
        why = fail_if() if fail_if else None
        if why:
            raise StepFailed(f"{what}: {why}")
        if clock() >= t_end:
            raise StepTimeout(f"{what}: not within {timeout_s:g} s")
        sleep(poll_s)


class StatusFile:
    """The current step for the video overlay: `path` (JSON) and `path`.txt (one line). `path` None = no file."""

    def __init__(self, path: str | os.PathLike | None):
        self.path = Path(path) if path else None

    def write(self, **fields) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = f"[{fields.get('n', 0)}/{fields.get('of', 0)}] {fields.get('text', '')}" + (f" ({fields['state']})" if fields.get("state") not in (None, "running") else "")
        for p, body in ((self.path, json.dumps(fields)), (self.path.with_name(self.path.name + ".txt"), line)):
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(body)
            os.replace(tmp, p)


@dataclass
class Timeline:
    entries: list = field(default_factory=list)

    def add(self, **e) -> dict:
        self.entries.append(e)
        return e

    def ok(self, name: str) -> bool:
        return any(e["step"] == name and e["result"] == "ok" for e in self.entries)


def run_steps(steps: list[Step], ctx, sim_time: Callable[[], float], status: StatusFile | None = None, log: Callable[..., None] = print,
              wall: Callable[[], float] = time.monotonic) -> Timeline:
    """Run `steps` in order; a failed step with on_fail "abort" skips the rest. Every step's entry: n, step, text, t_sim (start), t_sim_end,
    wall_s, result (ok | failed | timeout | skipped), detail."""
    status = status or StatusFile(None)
    tl, n_all, aborted = Timeline(), len(steps), None
    for n, st in enumerate(steps, 1):
        base = {"n": n, "of": n_all, "step": st.name, "text": st.text}
        if aborted:
            e = tl.add(**base, t_sim=round(sim_time(), 2), t_sim_end=round(sim_time(), 2), wall_s=0.0, result="skipped", detail=f"after {aborted} failed")
            status.write(**base, state="skipped", detail=e["detail"], t_sim=e["t_sim"])
            log(f"SHOWCASE {n}/{n_all} {st.name} skipped")
            continue
        t0, w0 = sim_time(), wall()
        status.write(**base, state="running", t_sim=round(t0, 2))
        log(f"SHOWCASE {n}/{n_all} {st.name} start t_sim {t0:.1f}")
        try:
            detail, result = st.run(ctx) or "", "ok"
        except StepTimeout as exc:
            detail, result = str(exc), "timeout"
        except StepFailed as exc:
            detail, result = str(exc), "failed"
        except Exception as exc:  # noqa: BLE001 - a bug in one step must not leave the take half-logged
            detail, result = f"{type(exc).__name__}: {exc}", "failed"
        t1 = sim_time()
        e = tl.add(**base, t_sim=round(t0, 2), t_sim_end=round(t1, 2), wall_s=round(wall() - w0, 1), result=result, detail=detail)
        status.write(**base, state=result, detail=detail, t_sim=round(t1, 2))
        log(f"SHOWCASE {n}/{n_all} {st.name} {result} sim {t0:.1f}..{t1:.1f} {detail}")
        if result != "ok" and st.on_fail == "abort":
            aborted = st.name
    status.write(n=n_all, of=n_all, step="done", text="Take finished", state="done", t_sim=round(sim_time(), 2))
    return tl


# ----------------------------------------------------------------------------------------------------------- where to go (from the scene file)
def room_of(rooms: list[dict], x: float, y: float) -> str | None:
    for r in rooms:
        x0, y0, x1, y1 = r["rect"]
        if x0 <= x <= x1 and y0 <= y <= y1:
            return r["id"]
    return None


def pick_target(scene: dict, start_xy: tuple[float, float], prefer: str | None = None) -> dict | None:
    """The movable clutter object lying on a fixed support: `prefer` (an object id) first, else one in another room than `start_xy`, then the nearest:
    {"id", "role", "xy", "room", "support", "same_room"}. None when the scene has none."""
    by_id = {o["id"]: o for o in scene["objects"]}
    here = room_of(scene["rooms"], *start_xy)
    cands = []
    for o in scene["objects"]:
        sup = by_id.get(o.get("support") or "")
        if o.get("class") != "clutter" or o.get("mobility") != "movable" or not o.get("role") or sup is None or sup.get("mobility") != "fixed":
            continue
        xy = (float(o["pose"][0]), float(o["pose"][1]))
        cands.append({"id": o["id"], "role": o["role"], "xy": xy, "room": o.get("room"), "support": sup["id"], "same_room": o.get("room") == here,
                      "_d": math.hypot(xy[0] - start_xy[0], xy[1] - start_xy[1])})
    cands.sort(key=lambda c: (c["id"] != prefer, c["same_room"], c["_d"]))
    return {k: v for k, v in cands[0].items() if k != "_d"} if cands else None


def ring_goals(centre: tuple[float, float], start: tuple[float, float], radii=(1.0, 1.2, 0.85), n: int = 16) -> list[tuple[float, float]]:
    """Candidate standing points around `centre` (the table side of the object): for each radius, the bearings sorted by distance to `start`, so
    the first the planner accepts is the one on the robot's side."""
    out = []
    for r in radii:
        pts = [(centre[0] + r * math.cos(2 * math.pi * k / n), centre[1] + r * math.sin(2 * math.pi * k / n)) for k in range(n)]
        out += sorted(pts, key=lambda p: math.hypot(p[0] - start[0], p[1] - start[1]))
    return out


def push_direction(rooms: list[dict], x: float, y: float, yaw: float, run_m: float = 3.0) -> tuple[str, dict]:
    """The push direction ("backward" or "forward" of the heading) with the longer free run to the walls of the robot's room, and both runs (m).
    A big push slides the robot ~2 m; one into a wall leaves it propped up and the get-up refuses it (the precheck wants it flat)."""
    rect = next((r["rect"] for r in rooms if r["rect"][0] <= x <= r["rect"][2] and r["rect"][1] <= y <= r["rect"][3]), None)
    if rect is None:
        return "backward", {}

    def run(dx: float, dy: float) -> float:
        ts = [((rect[2] if dx > 0 else rect[0]) - x) / dx for dx in [dx] if abs(dx) > 1e-9]
        ts += [((rect[3] if dy > 0 else rect[1]) - y) / dy for dy in [dy] if abs(dy) > 1e-9]
        return min(ts) if ts else run_m
    fx, fy = math.cos(yaw), math.sin(yaw)
    runs = {"forward": round(run(fx, fy), 2), "backward": round(run(-fx, -fy), 2)}
    return max(runs, key=runs.get), runs


def leg_sentences(x: float, y: float, yaw: float, tx: float, ty: float, max_move_m: float = 2.5, min_turn_deg: float = 8.0) -> tuple[str | None, str | None, float]:
    """The next operator sentences towards (tx, ty) from the pose: ("turn left 40 degrees" or None, "go forward 2.5 meters" or None, distance m).
    One call = one closed-loop leg: the driver says them, then reads the pose again. Distances are capped at `max_move_m` (the grammar's limit is 3 m)."""
    dist = math.hypot(tx - x, ty - y)
    err = math.degrees((math.atan2(ty - y, tx - x) - yaw + math.pi) % (2 * math.pi) - math.pi)
    turn = None
    if abs(err) >= min_turn_deg and dist > 0.05:
        turn = f"turn {'left' if err > 0 else 'right'} {abs(err):.0f} degrees"
    move = f"go forward {min(dist, max_move_m):.1f} meters" if dist >= 0.15 else None
    return turn, move, dist


# ------------------------------------------------------------------------------------------------------------- where to stand to pick
def _yaw_of(pose: list[float]) -> float:
    """Yaw of a scene pose [x, y, z, qw, qx, qy, qz]."""
    w, x, y, z = pose[3:7]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def in_box(x: float, y: float, o: dict, grow_m: float = 0.0) -> bool:
    """Is the floor point inside the object's aabb (own frame), grown by grow_m?"""
    (x0, y0, _), (x1, y1, _) = o["aabb"]
    yaw = _yaw_of(o["pose"])
    dx, dy = x - float(o["pose"][0]), y - float(o["pose"][1])
    lx, ly = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
    return x0 - grow_m <= lx <= x1 + grow_m and y0 - grow_m <= ly <= y1 + grow_m


def pick_stand(scene: dict, target: dict, stance_m: tuple[float, float] = (0.42, 0.18), standoff_m: float = 1.3, robot_r_m: float = 0.30,
               n: int = 24, stand_wall_m: float = 0.55) -> dict | None:
    """Where to stop so that the executor's own docking solves the top grasp: on the open side of the object's support, looking at the object.

    For each bearing from the object outward (n of them) the robot's final pelvis point P (stance reach |stance| from the object, the object
    `stance_m` = (ahead, toward the arm side) of the pelvis, as pick_object.STANCE_M) and the standing point S (`standoff_m` out) must be clear
    of every fixed object (grown by the robot's radius, the support included), inside the room, and the ray from the object must leave the
    support's footprint before P. Of those the bearing with the shortest way out of the support wins (the object is near that edge), then the
    one nearest the robot's side (the standing point also `stand_wall_m` from the room's walls). Returns {"stand": (x, y), "yaw": facing the object, "dock": (x, y) of P, "bearing", "edge_m": object-to-edge}
    or None."""
    by_id = {o["id"]: o for o in scene["objects"]}
    sup = by_id[target["support"]]
    tx, ty = target["xy"]
    fixed = [o for o in scene["objects"] if o.get("aabb") and o.get("class") not in ("door", "window", "clutter")]   # furniture, movable chairs too: the planner and the guard see them
    rect = next((r["rect"] for r in scene["rooms"] if r["id"] == target.get("room")), None)
    ahead, side = stance_m
    rho = math.hypot(ahead, side)
    best = None
    for k in range(n):
        b = 2 * math.pi * k / n
        u = (math.cos(b), math.sin(b))
        pts = {"P": (tx + rho * u[0], ty + rho * u[1]), "S": (tx + standoff_m * u[0], ty + standoff_m * u[1])}
        edge = next((e / 100.0 for e in range(0, 200, 2) if not in_box(tx + e / 100.0 * u[0], ty + e / 100.0 * u[1], sup)), None)
        if edge is None or edge + 0.12 > rho:
            continue
        ok = True
        for name, (px, py) in pts.items():
            wm = stand_wall_m if name == "S" else robot_r_m              # the standing point keeps the guard's turn clearance from the walls (a turn in place is held within ~0.3 m)
            if rect is not None and not (rect[0] + wm <= px <= rect[2] - wm and rect[1] + wm <= py <= rect[3] - wm):
                ok = False
            ok = ok and not any(in_box(px, py, o, robot_r_m if name == "S" or o["id"] != sup["id"] else 0.12) for o in fixed)
        # the free run in between (walking in from S)
        ok = ok and not any(in_box(tx + s * u[0], ty + s * u[1], o, 0.15) for o in fixed if o["id"] != sup["id"] for s in (0.7, 0.9, 1.1))
        if ok and (best is None or edge < best["edge_m"] - 1e-9):
            best = {"stand": pts["S"], "yaw": math.atan2(-u[1], -u[0]), "dock": pts["P"], "bearing": round(b, 3), "edge_m": round(edge, 3)}
    return best


def place_spot(scene: dict, support_id: str, clear_m: float = 0.15, inset_m: float = 0.10) -> tuple[float, float] | None:
    """A free spot on the top of a support (a desk), at least `clear_m` from every object lying on it, `inset_m` inside its top's rim, which a
    robot at the support's edge can reach (a standing point that `pick_stand` solves). Of those the one with the most room around it wins."""
    by_id = {o["id"]: o for o in scene["objects"]}
    sup = by_id[support_id]
    top = max(sup.get("support_surfaces") or [], key=lambda s: s["z"], default=None)
    if top is None:
        return None
    x0, y0, x1, y1 = top["rect"]
    yaw, (cx, cy) = _yaw_of(sup["pose"]), (float(sup["pose"][0]), float(sup["pose"][1]))
    others = [(float(o["pose"][0]), float(o["pose"][1])) for o in scene["objects"] if o.get("support") == support_id]
    cands = []
    nx, ny = int((x1 - x0 - 2 * inset_m) / 0.05) + 1, int((y1 - y0 - 2 * inset_m) / 0.05) + 1
    for i in range(max(nx, 1)):
        for j in range(max(ny, 1)):
            lx, ly = x0 + inset_m + 0.05 * i, y0 + inset_m + 0.05 * j
            p = (cx + math.cos(yaw) * lx - math.sin(yaw) * ly, cy + math.sin(yaw) * lx + math.cos(yaw) * ly)
            room = min((math.hypot(p[0] - q[0], p[1] - q[1]) for q in others), default=1.0)
            if room >= clear_m:
                cands.append((min(room, 0.30), p))
    cands.sort(key=lambda c: -c[0])
    for _room, p in cands:
        if pick_stand(scene, {"xy": p, "support": support_id, "room": sup.get("room")}):
            return (round(p[0], 3), round(p[1], 3))
    return None
