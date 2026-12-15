"""Scripted operator for ONE demo take of the whole pipeline in the supervised UI session (scripts/isaac/e2e.sh).

    scripts/isaac/e2e.sh NAME &                     (the session: physics process + render process + the web page)
    python3 scripts/isaac/showcase.py --out $ARC_DATA_DIR/pipe_runs/NAME        (plain python3, standard library only)

The driver is a client of the page's own HTTP API, nothing else: behaviour get-up with confirm, arm, the hold-to-run heartbeat (a thread beats
at 10 Hz like the page's worker; `held` only while the driver wants motion, and never on the first beat of a changed mode), sentences through the
command gateway (/gw: command, confirm), the map planner's route (/nav/goal, cancelled; click-to-go itself falls today, so the legs are spoken) and the supervisor state (/api/behaviour/status). The single
SIM-ONLY back door is the push (isaac/sim_push.py): a file the physics process picks up (`$OUT/sim_only_push.json`).

Sequence: robot lying -> operator get-up -> SONIC -> arm -> walk by a sentence -> spoken legs along the planner's route to the table with the object (another room when the
scene has one) -> "pick up the <object>" (SIM: grasp assisted) -> walk -> "place it on the front" -> LARGE push -> fall guard -> reflex -> SETTLE
-> get-up (the plan the supervisor picks: i2w supine, f3w prone) -> SONIC -> arm -> a final short walk. Every step waits on the session's state
with a timeout, and the take goes on after a failed step where it can (a failed pick still lets the push and the get-up happen).

Outputs (in --out, or --take-dir): `showcase_timeline.json` (steps: n, step, text, t_sim, t_sim_end, wall_s, result, detail; plus the scene
target, the push and the grasp-assist events) and the OVERLAY TEXT SOURCE `showcase_status.json` / `showcase_status.json.txt`: the current step
(`text`, `n`/`of`, `state`, `t_sim`), rewritten at every step change. The video overlay reads it (isaac/showcase_steps.py documents the fields).
Console lines: `SHOWCASE n/of step ...`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from humanoid_arc_bme.isaac import sim_push as SP  # noqa: E402
from humanoid_arc_bme.isaac.showcase_steps import Step, StatusFile, StepFailed, pick_target, leg_sentences, ring_goals, push_direction, run_steps, wait_until  # noqa: E402

ASSIST_LABEL = "SIM: grasp assisted"
DONE_TASK = ("succeeded", "failed", "idle")


class Session:
    """The page's client: token, requests, the heartbeat thread and the newest state it answered."""

    def __init__(self, url: str, client: str = "showcase"):
        m = re.match(r"(https?://[^/#]+)/?#token=(\S+)", url)
        if not m:
            raise SystemExit(f"showcase: no http://host:port/#token=... in {url!r}")
        self.base, self.token, self.client = m.group(1), m.group(2), client
        self.state: dict = {}
        self.hold = False
        self.mode = "ros"
        self._last_mode = "ros"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def api(self, path: str, body: dict | None = None, timeout: float = 5.0) -> tuple[int, dict]:
        req = urllib.request.Request(self.base + path, method="GET" if body is None else "POST",
                                     headers={"Authorization": "Bearer " + self.token, "X-Client": self.client, "Content-Type": "application/json"},
                                     data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode() or "{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read().decode() or "{}")
            except ValueError:
                return e.code, {}
        except (urllib.error.URLError, OSError, ValueError):
            return 0, {}

    # the heartbeat: the page's beatSim(), at 10 Hz, from a thread (the answer is the state feed)
    def start(self) -> None:
        self._thread = threading.Thread(target=self._beat_loop, name="heartbeat", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.hold = False
        self._stop.set()
        if self._thread:
            self._thread.join(2.0)

    def _beat_loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            mode = self.mode
            held = bool(self.hold) and mode == self._last_mode            # the first beat of a new input mode is never held
            self._last_mode = mode
            code, st = self.api("/api/heartbeat", {"held": held, "mode": mode, "vx": 0.0, "vy": 0.0, "wz": 0.0}, timeout=1.5)
            if code == 200 and st:
                self.state = st
            self._stop.wait(max(0.0, 0.1 - (time.monotonic() - t0)))

    def sim_t(self) -> float:
        return float(self.state.get("t", 0.0) or 0.0)

    def behaviour(self) -> dict:
        return self.api("/api/behaviour/status", timeout=2.0)[1]

    def task(self) -> dict:
        return self.state.get("task") or {}


def say(ses: Session, text: str, timeout_s: float, what: str, tries: int = 3) -> str:
    """`say_once`, arming first (the page's armForTask) and saying it again when the safety layer disarmed the robot at the start (tilt limit)."""
    for k in range(tries):
        arm(ses)
        try:
            return say_once(ses, text, timeout_s, what)
        except StepFailed as exc:
            if "disarmed" not in str(exc) or k == tries - 1:
                raise
            time.sleep(2.0)


def say_once(ses: Session, text: str, timeout_s: float, what: str) -> str:
    """The page's sendSentence: command -> (Understood) -> confirm with the id only -> wait for the task to end. Returns the final task message."""
    code, j = ses.api("/gw/api/command", {"text": text}, timeout=8.0)
    if code != 200 or not j.get("accepted"):
        raise StepFailed(f"{what}: sentence {text!r} refused ({code} {j.get('reason') or j.get('detail') or ''})")
    if j.get("executed"):
        return "executed"
    code, c = ses.api("/gw/api/confirm", {"id": j["id"], "accept_relaxations": bool(j.get("relaxations"))}, timeout=8.0)   # the page's /nav Go does the same
    s = (c or {}).get("status") or {}
    if code != 200 or s.get("state") == "failed":
        raise StepFailed(f"{what}: could not start ({code} {s.get('message') or c})")
    return run_task(ses, timeout_s, what)


def run_task(ses: Session, timeout_s: float, what: str) -> str:
    """Hold to run (latch) while the executor's task runs; ends at succeeded / failed. Fails on a fall, a latched stop or the supervisor leaving SONIC."""
    ses.mode, ses.hold = "ros", True
    time.sleep(0.4)                                               # the first beat of a mode change is not held
    seen = {"running": False}

    def finished():
        t = ses.task()
        seen["running"] |= t.get("state") == "running"
        return t if t.get("state") in ("succeeded", "failed") or (seen["running"] and t.get("state") == "idle") else None

    def broken():
        s = ses.state
        if (s.get("truth") or {}).get("fallen"):
            return "the robot fell"
        if s.get("stop_latched"):
            return "stop latched"
        return None
    try:
        t = wait_until(finished, timeout_s, what, fail_if=broken)
    finally:
        ses.hold = False
    if t.get("state") == "failed":
        raise StepFailed(f"{what}: task failed ({t.get('phase')}: {t.get('message')})")
    return f"{t.get('state')} {t.get('message') or ''}".strip()


def plan_path(ses: Session, goals: list[tuple[float, float]], what: str) -> list[tuple[float, float]]:
    """The route the map planner finds to the first goal it accepts, WITHOUT starting click-to-go (the plan is cancelled; the walk is sentences)."""
    refused = []
    for gx, gy in goals:
        code, j = ses.api("/nav/goal", {"x": round(gx, 3), "y": round(gy, 3), "z": 0.0}, timeout=8.0)
        if code == 200 and j.get("accepted"):
            ses.api("/nav/cancel", {}, timeout=4.0)
            return [tuple(p[:2]) for p in j["path"]]
        refused.append(str(j.get("reason") or j.get("detail") or code))
    raise StepFailed(f"{what}: the planner refused {len(refused)} goals ({sorted(set(refused))[:3]})")


def walk_path(ses: Session, path: list[tuple[float, float]], what: str, tol_m: float = 0.35) -> str:
    """Walk the path's corners with sentences, closed loop on the pose (turn, go forward, look again); no click-to-go."""
    n = 0
    for wx, wy in path[1:]:
        for _ in range(8):
            t = ses.state["truth"]
            turn, move, dist = leg_sentences(t["x"], t["y"], t["yaw"], wx, wy)
            if dist < tol_m or move is None:
                break
            for sent in (turn, move):
                if sent:
                    say(ses, sent, 90.0, what)
                    n += 1
    t = ses.state["truth"]
    return f"{n} sentences, ended at ({t['x']:.2f}, {t['y']:.2f}) for the corner ({path[-1][0]:.2f}, {path[-1][1]:.2f})"


def arm(ses: Session) -> str:
    def armed():
        if (ses.state or {}).get("armed"):
            return True
        code, j = ses.api("/api/arm", {}, timeout=8.0)
        return bool(j.get("ok"))
    wait_until(armed, 30.0, "arm", poll_s=1.0)
    return "armed"


args_stand_s = 8.0


def get_up(ses: Session, timeout_s: float) -> str:
    wait_until(lambda: ses.behaviour().get("state") in ("LYING", "SETTLE"), 60.0, "supervisor idle", poll_s=0.5)
    plan = ses.behaviour().get("plan")
    for _ in range(8):                                           # a refusal is the precheck of a robot still rocking: ask again a little later
        code, j = ses.api("/api/behaviour/getup", {"confirm_clear": True}, timeout=8.0)
        if code == 200 and j.get("ok") is not False:
            break
        time.sleep(2.5)
    else:
        raise StepFailed(f"get-up refused ({code} {j.get('error') or j.get('reason') or ''})")
    wait_until(lambda: ses.behaviour().get("state") == "SONIC", timeout_s, f"get-up ({plan}) to SONIC", poll_s=0.5,
               fail_if=lambda: ses.behaviour().get("state") in ("FAULT", "STOPPED") and "supervisor " + ses.behaviour().get("state"))
    time.sleep(args_stand_s)                                     # the page disarms and resets at a new deploy: let that pass, then arm; SONIC stands first
    return f"plan {plan}, SONIC up at t_sim {ses.sim_t():.1f}"


def build_steps(ses: Session, args, scene: dict | None, info: dict) -> list[Step]:
    tgt = info.get("target")
    obj = tgt["role"] if tgt else "can"

    def ready(_c):
        wait_until(lambda: ses.state.get("ready") and ses.behaviour().get("available"), args.boot_timeout_s, "session up", poll_s=1.0)
        wait_until(lambda: ses.behaviour().get("state") == "LYING", 120.0, "robot lying", poll_s=0.5)
        t = ses.state["truth"]
        info["start"] = [t["x"], t["y"]]
        if scene:
            info["target"] = pick_target(scene, (t["x"], t["y"]), args.target)
        return f"lying at ({t['x']:.2f}, {t['y']:.2f}), plan {ses.behaviour().get('plan')}, target {info['target']}"

    def getup(_c):
        return get_up(ses, args.getup_timeout_s)

    def arm_step(_c):
        return arm(ses)

    def walk1(_c):
        return say(ses, "go forward 1 meter", 90.0, "walk by sentence")

    def to_table(_c):
        t = info.get("target")
        if t is None:
            raise StepFailed("the scene has no movable object on a fixed support")
        here = (ses.state["truth"]["x"], ses.state["truth"]["y"])
        return walk_path(ses, plan_path(ses, ring_goals(t["xy"], here), "walk to the table"), "walk to the table")

    def pick(_c):
        r = say(ses, f"pick up the {info['target']['role'] if info.get('target') else obj}", 300.0, "pick")
        ga = ses.state.get("grasp_assist") or {}
        last = ga.get("last") or {}
        info["assist"] = ga
        return f"{r}; {ASSIST_LABEL}: {last.get('event')} (hand to object {last.get('distance_m', last.get('nearest_m'))} m)"

    def carry(_c):
        t = info.get("target")
        here = (ses.state["truth"]["x"], ses.state["truth"]["y"])
        goals = ring_goals(t["xy"], here, radii=(2.0, 2.4, 1.7)) if t else []
        goals = [g for g in goals if math.hypot(g[0] - here[0], g[1] - here[1]) > 1.0]
        return walk_path(ses, plan_path(ses, goals, "walk with the object"), "walk with the object")

    def place(_c):
        return say(ses, "place it on the front", 120.0, "place")

    def push(_c):
        ladder = [float(v) for v in args.push_speeds]
        out = []
        direction = args.push_dir
        if direction == "auto":
            t = ses.state["truth"]
            direction, runs = push_direction(scene["rooms"], t["x"], t["y"], t["yaw"]) if scene else ("backward", {})
            out.append(f"auto direction {direction} (free run {runs})")
        info["push_dir"] = direction
        for sp in ladder:
            ses.mode, ses.hold = "ros", False
            SP.drop_push(args.push_file, direction, sp)
            info.setdefault("pushes", []).append({"t_sim": round(ses.sim_t(), 2), "dir": direction, "speed": sp})
            try:
                wait_until(lambda: ses.behaviour().get("state") != "SONIC", 4.0, f"fall reaction to a {sp} m/s push")
            except StepFailed:
                out.append(f"{sp} m/s: stayed up")
                continue
            b = ses.behaviour()
            return "; ".join(out + [f"{sp} m/s {direction}: supervisor {b.get('state')}, fall guard {b.get('fall_guard')}, pose {b.get('pose')}"])
        raise StepFailed("the robot stayed up for every push: " + "; ".join(out))

    def reflex(_c):
        seen = []

        def settled():
            b = ses.behaviour()
            if not seen or seen[-1] != b.get("state"):
                seen.append(b.get("state"))
            return b if b.get("state") in ("SETTLE", "LYING", "FAULT", "STOPPED") else None
        b = wait_until(settled, 90.0, "reflex to SETTLE", poll_s=0.25)
        if b["state"] in ("FAULT", "STOPPED"):
            raise StepFailed(f"ended in {b['state']} ({b.get('faults')})")
        info["landed_pose"], info["next_plan"] = b.get("pose"), b.get("plan")
        return f"{' -> '.join(seen)}; landed {b.get('pose')}, next plan {b.get('plan')}"

    def settle(_c):
        time.sleep(args.settle_s)
        b = ses.behaviour()
        return f"{b.get('state')}, pose {b.get('pose')}, plan {b.get('plan')}"

    def getup2(_c):
        return get_up(ses, args.getup_timeout_s)

    def walk_final(_c):
        return say(ses, "go forward 1 meter", 90.0, "final walk")

    return [
        Step("ready", "Robot lying on the floor", ready, on_fail="abort"),
        Step("getup", "Operator: get up", getup, on_fail="abort"),
        Step("arm", "Operator: arm", arm_step, on_fail="abort"),
        Step("walk_sentence", 'Say: "go forward 1 meter"', walk1),
        Step("to_table", "Walking to the table (spoken legs)", to_table),
        Step("pick", f"Say: \"pick up the {obj}\" ({ASSIST_LABEL})", pick),
        Step("carry", "Walking with the object", carry),
        Step("place", 'Say: "place it on the front"', place),
        Step("push", "SIM-ONLY: large push", push, on_fail="abort"),
        Step("reflex", "Fall guard -> reflex -> settle", reflex, on_fail="abort"),
        Step("settle", "Settled on the floor", settle),
        Step("getup2", "Operator: get up again", getup2, on_fail="abort"),
        Step("arm2", "Operator: arm", arm_step),
        Step("walk_final", 'Say: "go forward 1 meter"', walk_final),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", help="the e2e.sh run folder ($ARC_DATA_DIR/pipe_runs/NAME): the page address is read from its log.txt, outputs go here")
    ap.add_argument("--url", help="http://host:port/#token=... of the page (default: SIM_UI_READY in --out/log.txt)")
    ap.add_argument("--scene", default=os.environ.get("SCENE"), help="scene folder (its scene.json names the table and the object); default env SCENE")
    ap.add_argument("--target", help="id of the object to pick (default: one in another room than the start, else the nearest)")
    ap.add_argument("--take-dir", help="where the timeline and the status file go (default --out)")
    ap.add_argument("--push-dir", default="auto", choices=("auto",) + SP.DIRECTIONS,
                    help="backward: falls supine (get-up i2w); forward: prone (f3w); auto: the one with the longer free run in the room")
    ap.add_argument("--push-speeds", type=float, nargs="+", default=[1.6, 2.0, 2.4, 2.8], help="m/s, tried in order until the robot goes down")
    ap.add_argument("--push-file", help="the SIM-ONLY push trigger (default --out/sim_only_push.json)")
    ap.add_argument("--settle-s", type=float, default=3.0)
    ap.add_argument("--boot-timeout-s", type=float, default=600.0)
    ap.add_argument("--getup-timeout-s", type=float, default=420.0)
    args = ap.parse_args()
    out = Path(args.out) if args.out else None
    take = Path(args.take_dir or args.out or ".")
    url = args.url
    if not url:
        if out is None:
            ap.error("--out or --url")
        t_end = time.time() + args.boot_timeout_s
        while not url and time.time() < t_end:
            m = re.search(r"SIM_UI_READY (\S+)", (out / "log.txt").read_text(errors="replace")) if (out / "log.txt").exists() else None
            url = m.group(1) if m else None
            if not url:
                time.sleep(2.0)
        if not url:
            raise SystemExit("showcase: no SIM_UI_READY in the log (the session is not up)")
    args.push_file = args.push_file or str((out or take) / "sim_only_push.json")
    scene = None
    if args.scene and (Path(args.scene) / "scene.json").exists():
        scene = json.loads((Path(args.scene) / "scene.json").read_text())
    ses, info = Session(url), {"target": None}
    ses.start()
    status = StatusFile(take / "showcase_status.json")
    try:
        steps = build_steps(ses, args, scene, info)
        tl = run_steps(steps, ses, ses.sim_t, status)
    finally:
        ses.close()
    doc = {"scene": args.scene and Path(args.scene).name, "info": {k: v for k, v in info.items()}, "timeline": tl.entries,
           "note": "SIM-ONLY: the push (isaac/sim_push.py) and the grasp assist (isaac/grasp_assist.py) are simulator aids"}
    take.mkdir(parents=True, exist_ok=True)
    (take / "showcase_timeline.json").write_text(json.dumps(doc, indent=1, default=str))
    ok = sum(e["result"] == "ok" for e in tl.entries)
    print(f"SHOWCASE_DONE {ok}/{len(tl.entries)} steps ok, timeline {take / 'showcase_timeline.json'}", flush=True)
    return 0 if ok == len(tl.entries) else 1


if __name__ == "__main__":
    sys.exit(main())
