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
from humanoid_arc_bme.isaac.showcase_steps import pick_stand, place_spot, Step, StatusFile, StepFailed, pick_target, leg_sentences, ring_goals, push_direction, run_steps, wait_until  # noqa: E402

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
        self.safety_log: list[tuple[float, str, str]] = []        # (t_sim, sub-mode "walk"/"grab", safety label) at every change
        self.nav_replans = 0                                       # replans of the nav missions since the driver last reset it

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
                sf = st.get("safety") or {}
                key = (str(sf.get("mode")), str(sf.get("label")))
                if not self.safety_log or self.safety_log[-1][1:] != key:
                    self.safety_log.append((float(st.get("t", 0.0) or 0.0), *key))
            self._stop.wait(max(0.0, 0.1 - (time.monotonic() - t0)))

    def sim_t(self) -> float:
        return float(self.state.get("t", 0.0) or 0.0)

    def safety_since(self, t_sim: float) -> str:
        """The sub-mode / safety label changes since `t_sim`, e.g. "walk ARMED (lidar+camera) > grab OFF (grab) > walk ARMED (lidar+camera)"."""
        i = next((n for n, e in enumerate(self.safety_log) if e[0] >= t_sim), len(self.safety_log))
        run = ([self.safety_log[i - 1]] if i else []) + self.safety_log[i:]
        return " > ".join(f"{m} {lab}" for _t, m, lab in run) or "?"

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
        tt, tr = ses.sim_t(), (ses.state.get("truth") or {})
        if tt - seen.get("trace", -9.0) >= 1.0:                    # a console trace of the task: where it is and what it does
            seen["trace"] = tt
            print(f"SHOWCASE   task t_sim {tt:.1f} pose ({tr.get('x', 0):.2f}, {tr.get('y', 0):.2f}, {math.degrees(tr.get('yaw', 0)):.0f} deg) {t.get('state')} {t.get('phase')} {str(t.get('message') or '')[:60]}", flush=True)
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


def nav_mission(ses: Session, goals: list[tuple[float, float]], what: str, timeout_s: float = 240.0) -> str:
    """A NAV MISSION through the stack's own goal service (the page's click-to-go: /nav/goal -> /nav/confirm, armed, hold to run): the first goal the
    planner accepts. The service walks the route itself and REPLANS around what the safety layer reports (blocked / evidence on the route / floor
    missing, config nav: keys), so an obstacle makes it go another way, not stop. Ends at SUCCEEDED; FAILED / STOPPED fail the step."""
    refused = []
    for gx, gy in goals:
        arm(ses)
        code, j = ses.api("/nav/goal", {"x": round(gx, 3), "y": round(gy, 3), "z": 0.0}, timeout=8.0)
        if code == 200 and j.get("accepted"):
            break
        refused.append(str(j.get("reason") or j.get("detail") or code))
    else:
        raise StepFailed(f"{what}: the planner refused {len(refused)} goals ({sorted(set(refused))[:3]})")
    length = j.get("length_m")
    ses.mode, ses.hold = "ros", True
    time.sleep(0.4)
    code, c = ses.api("/nav/confirm", {"id": j["id"], "accept_relaxations": bool(j.get("relaxations"))}, timeout=8.0)
    if code != 200 or not c.get("started"):
        ses.hold = False
        raise StepFailed(f"{what}: not started ({c.get('reason') or c.get('detail') or code})")
    seen = {"running": False, "replans": 0}

    last = {"t": -1e9}

    def done():
        st = ses.api("/nav/state", timeout=2.0)[1]
        if ses.sim_t() - last["t"] >= 2.0:                        # a console trace of the walk (pose, nav state, replans)
            last["t"], tt = ses.sim_t(), ses.state["truth"]
            print(f"SHOWCASE   nav t_sim {last['t']:.1f} pose ({tt['x']:.2f}, {tt['y']:.2f}, {math.degrees(tt['yaw']):.0f} deg) {st.get('state')} leg {st.get('leg')}/{st.get('legs')} replans {st.get('replans')} safety {(ses.state.get('safety') or {}).get('label')}", flush=True)
        seen["running"] |= st.get("state") == "RUNNING"
        seen["replans"] = max(seen["replans"], int(st.get("replans") or 0))
        return st if st.get("state") in ("SUCCEEDED", "FAILED", "STOPPED") else None

    def broken():
        s = ses.state
        if (s.get("truth") or {}).get("fallen"):
            return "the robot fell"
        return "stop latched" if s.get("stop_latched") else None
    try:
        st = wait_until(done, timeout_s, what, poll_s=0.5, fail_if=broken)
    finally:
        ses.hold = False
        ses.api("/nav/cancel", {}, timeout=4.0)
    ses.nav_replans += seen["replans"]
    t = ses.state["truth"]
    if st.get("state") != "SUCCEEDED":
        raise StepFailed(f"{what}: {st.get('state')} {st.get('reason') or ''} after {seen['replans']} replans")
    return f"nav mission {length} m, replans {seen['replans']}, ended at ({t['x']:.2f}, {t['y']:.2f})"


def nav_retry(ses: Session, goals: list[tuple[float, float]], what: str, tries: int = 3) -> str:
    """`nav_mission` again from where the robot stands when the goal service gave up (no progress, a persistent stop, a refused start):
    an operator would just send the goal again. The last failure is raised."""
    for k in range(tries):
        try:
            return nav_mission(ses, goals, what) + (f" (attempt {k + 1})" if k else "")
        except StepFailed as exc:
            if k == tries - 1 or "fell" in str(exc) or "stop latched" in str(exc):
                raise
            print(f"SHOWCASE   {what}: {exc}; sending the goal again", flush=True)
            time.sleep(1.0)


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
    for attempt in range(3):                                     # the get-up itself may fault (the supervisor damps and settles): the operator presses Get up again
        for _ in range(36):                                      # a refusal is the precheck of a robot still rocking (or a loaded machine: lowstate rate): ask again a little later
            code, j = ses.api("/api/behaviour/getup", {"confirm_clear": True}, timeout=8.0)
            if code == 200 and j.get("ok") is not False:
                break
            time.sleep(2.5)
        else:
            raise StepFailed(f"get-up refused ({code} {j.get('error') or j.get('reason') or ''})")
        try:
            wait_until(lambda: ses.behaviour().get("state") == "SONIC", timeout_s, f"get-up ({plan}) to SONIC", poll_s=0.5,
                       fail_if=lambda: (ses.behaviour().get("state") in ("FAULT", "STOPPED", "DAMP")) and "supervisor " + ses.behaviour().get("state"))
            break
        except StepFailed as exc:
            if attempt == 2 or "FAULT" in str(exc) or "STOPPED" in str(exc):
                raise
            print(f"SHOWCASE   get-up attempt {attempt + 1} ended ({exc}); again", flush=True)
            wait_until(lambda: ses.behaviour().get("state") in ("LYING", "SETTLE"), 60.0, "supervisor idle", poll_s=0.5)
            plan = ses.behaviour().get("plan")
    time.sleep(args_stand_s)                                     # the page disarms and resets at a new deploy: let that pass, then arm; SONIC stands first
    return f"plan {plan}, SONIC up at t_sim {ses.sim_t():.1f}"


def face(ses: Session, tx: float, ty: float, tol_deg: float = 8.0) -> str:
    """Turn in place (spoken, closed loop on the pose) until the robot looks at (tx, ty)."""
    for _ in range(4):
        t = ses.state["truth"]
        turn, _move, _d = leg_sentences(t["x"], t["y"], t["yaw"], tx, ty, min_turn_deg=tol_deg)
        if turn is None:
            break
        say(ses, turn, 60.0, "face the object")
    return "facing"


def close_in(ses: Session, look_at: tuple[float, float], close_to_m: float, legs: int = 3) -> list[str]:
    """Close in (spoken legs, safety layer armed) to `close_to_m` from the object: the pick's docking only corrects the sideways error when it has a long
    way to drive, which a desk-top object seen at 1 m or more does not allow; the robot at its final spot (0.46 m from it) has none."""
    notes = []
    for _ in range(legs):
        t = ses.state["truth"]
        ahead = math.hypot(look_at[0] - t["x"], look_at[1] - t["y"]) - close_to_m
        if ahead < 0.08:
            break
        try:
            say(ses, f"go forward {min(ahead, 1.0):.2f} meters", 60.0, "close in")
        except StepFailed as exc:                                    # the safety layer is armed and holds the robot at its stop distance from the desk: the pick's own approach (guards off) goes on
            notes.append(f"close in stopped ({exc})")
            break
        notes.append(f"closed in {min(ahead, 1.0):.2f} m")
    return notes


def go_stand(ses: Session, stand: dict, look_at: tuple[float, float], what: str, lead_in_m: float = 0.8, close_to_m: float = 0.5) -> str:
    """Nav missions to the standing point through a lead-in point `lead_in_m` further out (so the last leg already points at the object: the
    camera-only safety stage often fails closed on a turn in place near a desk), then a turn only when the heading is still off by > 10 deg."""
    sx, sy = stand["stand"]
    ux, uy = -math.cos(stand["yaw"]), -math.sin(stand["yaw"])
    notes = []
    try:
        notes.append(nav_mission(ses, [(sx + lead_in_m * ux, sy + lead_in_m * uy)], what + " (lead-in)"))
    except StepFailed as exc:
        notes.append(f"no lead-in ({exc})")
    notes.append(nav_retry(ses, [(sx, sy)], what))
    t = ses.state["truth"]
    err = abs(math.degrees((math.atan2(look_at[1] - t["y"], look_at[0] - t["x"]) - t["yaw"] + math.pi) % (2 * math.pi) - math.pi))
    if err > 10.0:
        face(ses, *look_at, tol_deg=10.0)
    notes += close_in(ses, look_at, close_to_m)
    t = ses.state["truth"]
    return f"{'; '.join(notes)}; facing {math.degrees(t['yaw']):.0f} deg (want {math.degrees(stand['yaw']):.0f})"


def cycle_steps(ses: Session, args, scene: dict | None, info: dict, k: int) -> list[Step]:
    """One cycle: get up, a NAV MISSION through the rooms to the standing point at a desk (the stack replans around what the safety layer flags),
    "pick up the <object>" (grab sub-mode: the safety layer is off, the robot steps in, picks), "place it on the front", back off (safety on
    again), LARGE push, fall guard, reflex. The objects alternate: cycle k picks `targets[k]`."""
    sfx = f"_c{k + 1}"
    cyc = info.setdefault("cycles", [])
    cyc.append({})
    me = cyc[-1]

    def ready(_c):
        wait_until(lambda: ses.state.get("ready") and ses.behaviour().get("available"), args.boot_timeout_s, "session up", poll_s=1.0)
        wait_until(lambda: ses.behaviour().get("state") == "LYING", 120.0, "robot lying", poll_s=0.5)
        t = ses.state["truth"]
        me["start"] = [t["x"], t["y"]]
        return f"lying at ({t['x']:.2f}, {t['y']:.2f}), plan {ses.behaviour().get('plan')}"

    def plan_targets(_c):
        if not scene:
            raise StepFailed("no scene.json: no object to pick")
        wait_until(lambda: ses.state.get("truth"), 30.0, "the first state", poll_s=0.2)
        here = (ses.state["truth"]["x"], ses.state["truth"]["y"])
        ids = list(args.targets)
        src = pick_target(scene, here, ids[k % len(ids)])
        if src is None or src["id"] != ids[k % len(ids)]:
            raise StepFailed(f"targets {ids}: not movable clutter on a fixed support in this scene")
        me.update(pick=src, from_desk=src["support"])
        me["pick_stand"] = pick_stand(scene, src, standoff_m=args.standoff_m, robot_r_m=0.45)       # 0.45: the planner keeps >= 0.45 m from furniture, else it refuses the goal
        if not me["pick_stand"]:
            raise StepFailed(f"no clear standing point for the pick {src['id']}")
        return f"pick {src['id']} from {src['support']} (stand {tuple(round(v, 2) for v in me['pick_stand']['stand'])})"

    def getup(_c):
        return get_up(ses, args.getup_timeout_s)

    def arm_step(_c):
        return arm(ses)

    def to_pick(_c):
        t0, ses.nav_replans = ses.sim_t(), 0
        r = go_stand(ses, me["pick_stand"], me["pick"]["xy"], "walk to the desk", close_to_m=args.dock_d_m)
        me["replans"] = ses.nav_replans
        return f"{r}; replans {me['replans']} in total; safety {ses.safety_since(t0)}"

    def tour(_c):
        t0, ses.nav_replans = ses.sim_t(), 0
        notes = [nav_retry(ses, [tuple(wp)], f"mission to ({wp[0]:.1f}, {wp[1]:.1f})") for wp in args.tour_points]
        t = ses.state["truth"]
        return f"{'; '.join(notes)}; replans {ses.nav_replans} in total; safety {ses.safety_since(t0)}; at ({t['x']:.2f}, {t['y']:.2f})"

    def pick(_c):
        t0 = ses.sim_t()
        for attempt in range(args.pick_tries):
            try:
                r = say(ses, f"pick up the {args.label}", 300.0, "pick")
                break
            except StepFailed as exc:                                # the docking missed the line-up (a few cm), or the object is out of view after it: stand up again and repeat
                if attempt == args.pick_tries - 1 or not any(w in str(exc) for w in ("line up", "do not see")):
                    raise
                print(f"SHOWCASE   pick: {exc}; walking to the stand again", flush=True)
                go_stand(ses, me["pick_stand"], me["pick"]["xy"], "walk to the desk (again)", close_to_m=args.dock_d_m)
        else:
            raise StepFailed("pick: no attempt left")
        ga = ses.state.get("grasp_assist") or {}
        info["assist"] = ga
        lift = ga.get("lift_m")
        me["lift_m"] = lift
        if lift is None or lift < args.min_lift_m:
            raise StepFailed(f"{r}; the object was not lifted (truth rise {lift} m, want >= {args.min_lift_m} m); {ASSIST_LABEL}: {(ga.get('last') or {}).get('event')}")
        return f"{r}; {ASSIST_LABEL}: object lifted {lift} m (truth); safety {ses.safety_since(t0)}"

    def place(_c):
        t0 = ses.sim_t()
        r = say(ses, "place it on the front", 180.0, "place")
        return f"{r}; safety {ses.safety_since(t0)}"

    def back_off(_c):
        t0, t = ses.sim_t(), ses.state["truth"]
        r = nav_retry(ses, [tuple(me["pick_stand"]["stand"])], "back off from the desk")
        return f"{r}; safety {ses.safety_since(t0)}; label now {(ses.state.get('safety') or {}).get('label')}"

    def push(_c):
        ladder = [float(v) for v in args.push_speeds]
        out = []
        direction = args.push_dir
        if direction == "auto":
            t = ses.state["truth"]
            direction, runs = push_direction(scene["rooms"], t["x"], t["y"], t["yaw"]) if scene else ("backward", {})
            out.append(f"auto direction {direction} (free run {runs})")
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
        me["landed_pose"], me["next_plan"] = b.get("pose"), b.get("plan")
        return f"{' -> '.join(seen)}; landed {b.get('pose')}, next plan {b.get('plan')}"

    def settle(_c):
        time.sleep(args.settle_s)
        b = ses.behaviour()
        return f"{b.get('state')}, pose {b.get('pose')}, plan {b.get('plan')}"

    first = k == 0
    if args.no_pick:
        return [
            *([Step("ready", "Robot lying on the floor", ready, on_fail="abort")] if first else []),
            Step("getup" + sfx, "Operator: get up", getup, on_fail="abort"),
            Step("arm" + sfx, "Operator: arm", arm_step, on_fail="abort"),
            Step("tour" + sfx, "Mission: walk through the rooms (safety layer ARMED; it replans around obstacles)", tour),
            Step("push" + sfx, "SIM-ONLY: large push", push, on_fail="abort"),
            Step("reflex" + sfx, "Fall guard -> reflex -> settle", reflex, on_fail="abort"),
            Step("settle" + sfx, "Settled on the floor", settle),
        ]
    return [
        *([Step("ready", "Robot lying on the floor", ready, on_fail="abort")] if first else []),
        Step("targets" + sfx, f"Choosing the {args.label} and the desk from the scene", plan_targets, on_fail="abort"),
        Step("getup" + sfx, "Operator: get up", getup, on_fail="abort"),
        Step("arm" + sfx, "Operator: arm", arm_step, on_fail="abort"),
        Step("to_pick" + sfx, "Mission: walk through the rooms to the desk (safety layer ARMED; it replans around obstacles)", to_pick),
        Step("pick" + sfx, f"Say: \"pick up the {args.label}\" (safety OFF in grab; {ASSIST_LABEL})", pick),
        Step("place" + sfx, 'Say: "place it on the front"', place),
        Step("back_off" + sfx, "Backing off from the desk (safety layer ARMED again)", back_off),
        Step("push" + sfx, "SIM-ONLY: large push", push, on_fail="abort"),
        Step("reflex" + sfx, "Fall guard -> reflex -> settle", reflex, on_fail="abort"),
        Step("settle" + sfx, "Settled on the floor", settle),
    ]


def build_steps(ses: Session, args, scene: dict | None, info: dict) -> list[Step]:
    steps = [st for k in range(args.cycles) for st in cycle_steps(ses, args, scene, info, k)]
    steps.append(Step("getup_end", "Operator: get up", lambda _c: get_up(ses, args.getup_timeout_s), on_fail="abort"))
    steps.append(Step("arm_end", "Operator: arm", lambda _c: arm(ses)))
    if args.only:
        steps = [st for st in steps if st.name.split("_c")[0] in args.only or st.name in args.only]
    return steps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", help="the e2e.sh run folder ($ARC_DATA_DIR/pipe_runs/NAME): the page address is read from its log.txt, outputs go here")
    ap.add_argument("--url", help="http://host:port/#token=... of the page (default: SIM_UI_READY in --out/log.txt)")
    ap.add_argument("--scene", default=os.environ.get("SCENE"), help="scene folder (its scene.json names the table and the object); default env SCENE")
    ap.add_argument("--targets", nargs="+", default=["obj_019", "obj_020"], help="ids of the mugs, one per cycle (cycle k picks targets[k] and places at the desk of targets[k+1]); default: the scene's two mugs on the r0 and r1 desks")
    ap.add_argument("--standoff-m", type=float, default=0.9, help="how far from the object the pick starts: the head camera looks down 47 deg, a small object on a desk is seen from about 1 m (it must be in view for the detector)")
    ap.add_argument("--label", default="cup", help="the object word of the sentence (COCO class of the detector)")
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--no-pick", action="store_true", help="the take without the object part: get up, arm, a mission through the rooms (--tour), push, fall, get up")
    ap.add_argument("--tour", nargs="+", default=["3.7,1.7", "5.4,1.7", "2.2,1.2"], help="x,y of the mission's goals one after the other (--no-pick): through the door of the first room into the next one and back")
    ap.add_argument("--dock-d-m", type=float, default=0.5, help="the robot closes in to this distance from the object before it says the pick (its final spot is 0.46 m from it)")
    ap.add_argument("--pick-tries", type=int, default=3, help="the pick is tried again from the stand when the docking misses the line-up or the object is out of view")
    ap.add_argument("--min-lift-m", type=float, default=0.05, help="the picked object must rise this far (truth height of the glued object) or the pick step fails")
    ap.add_argument("--only", nargs="+", help="debug: run only these steps (names without the _cN suffix), e.g. ready targets getup arm to_pick pick")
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
    args.tour_points = [tuple(float(v) for v in w.split(",")) for w in args.tour]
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
