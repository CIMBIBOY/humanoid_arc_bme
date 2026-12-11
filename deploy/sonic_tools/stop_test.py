"""`sonic stoptest`: how fast does the robot stop? Read-only: it watches the command and the localiser's pose while YOU drive with the page
(hold W, release; or press STOP) and prints each stop's speed, time, distance and braking rate. Nothing is commanded from here.
Usage: stop_test.py <runtime start log> [seconds]. The pose comes at about 5 Hz, so repeat each speed 3 times and check one with a tape."""
import json
import math
import re
import sys
import threading
import time
import urllib.request

log = open(sys.argv[1], errors="replace").read()
hit = re.findall(r"open: (http://[^#\s]+)#token=([A-Za-z0-9_-]+)", log)
if not hit:
    sys.exit("no address in the runtime log: is `sonic --ui` running?")
base, token = hit[-1][0].rstrip("/"), hit[-1][1]
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 180.0


def get(path):
    req = urllib.request.Request(base + path, headers={"Authorization": "Bearer " + token, "X-Token": token})
    return json.load(urllib.request.urlopen(req, timeout=2))


print(f"Watching for {secs:.0f} s (Ctrl-C to end). Hold W for at least 3 s, then release. Mark the floor where you release.")
hist, release, last_cmd = [], None, 0.0          # hist: (t, x, y); release: (t, x, y, cmd, speed)
end = time.monotonic() + secs
try:
    while time.monotonic() < end:
        t0 = time.monotonic()
        cmd = get("/api/status")["cmd"]
        pose = get("/api/map?pts=0").get("pose")
        t = time.monotonic()
        if not (pose and pose.get("healthy")):
            time.sleep(0.05)
            continue
        hist = [h for h in hist if t - h[0] <= 6.0] + [(t, pose["x"], pose["y"])]
        v_cmd = math.hypot(cmd[0], cmd[1])
        past = [h for h in hist if t - h[0] >= 0.8]
        speed = math.dist(past[-1][1:], hist[-1][1:]) / (t - past[-1][0]) if past else 0.0
        if release is None and last_cmd >= 0.3 and v_cmd < 0.3:
            release = (t, pose["x"], pose["y"], last_cmd, speed, t)
        elif release is not None:
            moving = speed > 0.06
            if moving:
                release = release[:5] + (t,)
            if v_cmd >= 0.3:
                release = None                           # driven again before it stood: not a stop
            elif t - release[5] > 1.0:
                t_r, x, y, c, v, t_stop = release
                dist, dt = math.dist((x, y), (pose["x"], pose["y"])), max(0.05, t_stop - t_r - 0.4)
                a = v * v / (2 * dist) if dist > 0.02 else float("nan")
                print(f"STOP  commanded {c:.2f} m/s, measured {v:.2f} m/s | travelled {dist:.2f} m, about {dt:.1f} s | braking about {a:.2f} m/s^2")
                release = None
        last_cmd = v_cmd
        time.sleep(max(0.0, 0.1 - (time.monotonic() - t0)))
except KeyboardInterrupt:
    pass
