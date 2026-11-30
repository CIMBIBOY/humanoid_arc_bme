"""Check the sim UI's "click a goal -> it arms and runs by itself" flow over the HTTP API, replaying what static/index.html does (no browser).

    python3 scripts/isaac/ui_autorun_check.py --url 'http://127.0.0.1:PORT/#token=TOKEN' --goal 2.32,1.43 [--seconds 60] --out result.json

The page (index.html, tool "goal"): POST /api/goal {x, y} with mode "waypoints"; runToGoal(): if not armed POST /api/arm; then the latch is set, so
every 100 ms heartbeat is {held: latch && mode == lastMode, mode: "waypoints"} (the first beat of a new mode is never held); endAutoRun() clears the
latch once >= 2.5 s have passed and nav.state is SUCCEEDED / FAILED / STOPPED / IDLE / missing. This script does the same calls in the same order
and records the state feed (pose, armed, nav) so the flow can be checked against the robot's motion. It does not execute the page's JavaScript.
"""
import argparse
import json
import math
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--goal", required=True)
ap.add_argument("--seconds", type=float, default=60.0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
base, token = a.url.split("/#token=")
HDR = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


def api(path, body=None, timeout=5.0):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=HDR, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode()[:200]}


log = {"goal": [float(v) for v in a.goal.split(",")], "events": [], "feed": []}
mode, last_mode, latch = "ros", "ros", False
for _ in range(20):                                                   # idle page: beats, not held
    st, S = api("/api/heartbeat", {"held": False, "mode": mode})
    time.sleep(0.1)
log["before"] = {"armed": S.get("armed"), "pose": S.get("pose"), "nav": S.get("nav")}
gx, gy = log["goal"]
mode = "waypoints"
st, g = api("/api/goal", {"x": gx, "y": gy})
log["events"].append({"t": 0.0, "goal_http": st, "goal_resp": g})
t0 = time.time()
auto = None
if g.get("ok"):
    if not S.get("armed"):
        st, r = api("/api/arm", {}, timeout=10.0)
        log["events"].append({"t": round(time.time() - t0, 2), "arm_http": st, "arm_resp": r})
        if r.get("ok"):
            latch, auto = True, time.time()
    else:
        latch, auto = True, time.time()
ended = None
while time.time() - t0 < a.seconds:
    held = latch and mode == last_mode
    last_mode = mode
    st, S = api("/api/heartbeat", {"held": held, "mode": mode})
    nav = S.get("nav") or {}
    p = S.get("pose") or {}
    log["feed"].append({"t": round(time.time() - t0, 2), "held_sent": held, "armed": S.get("armed"), "held": S.get("held"), "nav_state": nav.get("state"), "nav_reason": nav.get("reason"),
                        "x": p.get("x"), "y": p.get("y"), "hb_err": S.get("heartbeat_error"),
                        "safety": (S.get("safety") or {}).get("level"), "reasons": (S.get("safety") or {}).get("reasons"), "cmd": S.get("cmd"), "fallen": (S.get("truth") or {}).get("fallen")})
    if auto is not None and time.time() - auto >= 2.5 and nav.get("state") in ("SUCCEEDED", "FAILED", "STOPPED", "IDLE", None):
        latch, ended = False, {"t": round(time.time() - t0, 2), "nav_state": nav.get("state")}
        auto = None
        break
    time.sleep(0.1)
f = log["feed"]
xy = [(e["x"], e["y"]) for e in f if e["x"] is not None]
log["result"] = {"auto_run_ended": ended, "moved_m": round(math.dist(xy[0], xy[-1]), 3) if len(xy) > 1 else None,
                 "final_goal_dist_m": round(math.dist(xy[-1], (gx, gy)), 3) if xy else None, "armed_seen": any(e["armed"] for e in f),
                 "held_true_seen": any(e["held_sent"] for e in f), "nav_states": sorted({str(e["nav_state"]) for e in f})}
open(a.out, "w").write(json.dumps(log, indent=1))
print("UI_AUTORUN", json.dumps(log["result"]))
