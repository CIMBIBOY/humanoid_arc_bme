"""`sonic heading`: record the localiser's pose for 30 s with the robot STANDING STILL and say whether it holds. Read-only; nothing is commanded.
Usage: heading_check.py <runtime start log with the 'open: http://...#token=' line> [seconds]"""
import json
import math
import re
import sys
import time
import urllib.request

log = open(sys.argv[1], errors="replace").read()
hit = re.findall(r"open: (http://[^#\s]+)#token=([A-Za-z0-9_-]+)", log)
if not hit:
    sys.exit("no address in the runtime log: is `sonic --ui` running?")
base, token = hit[-1][0].rstrip("/"), hit[-1][1]
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
yaws, xy, bad = [], [], 0
print(f"Keep the robot standing still and do not touch any key. Recording {secs:.0f} s...")
end = time.monotonic() + secs
while time.monotonic() < end:
    req = urllib.request.Request(base + "/api/map?pts=0", headers={"Authorization": "Bearer " + token, "X-Token": token})
    try:
        p = json.load(urllib.request.urlopen(req, timeout=3)).get("pose")
    except OSError as e:
        sys.exit(f"the web client does not answer ({e})")
    if p and p.get("healthy"):
        yaws.append(p["yaw"]); xy.append((p["x"], p["y"]))
    else:
        bad += 1
    time.sleep(0.5)
if len(yaws) < 10:
    sys.exit(f"FAIL: no healthy localiser pose ({bad} bad samples)")
turn = max(abs(math.degrees(math.remainder(a - yaws[0], 2 * math.pi))) for a in yaws)
move = max(math.dist(p, xy[0]) for p in xy)
ok = turn <= 3.0 and move <= 0.10 and not bad
print(f"heading moved at most {turn:.1f} deg, position at most {move:.2f} m, unhealthy samples {bad}")
print("OK: the localiser holds while standing." if ok else "FAIL: it drifts while standing. Do not use click-to-go; send the run folder.")
sys.exit(0 if ok else 1)
