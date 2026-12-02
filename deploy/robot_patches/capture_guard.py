#!/usr/bin/env python3
"""Save what the robot's lidar obstacle guard sees, while the robot STANDS (read-only: only GET /api/lidar3d, nothing is sent to the robot).

    python3 capture_guard.py --url http://ROBOT:8080 --token TOKEN --n 20 --out guard_capture.json

Needs the patch robot_patch_deadman_and_lidar3d.patch on the robot. The token is only sent as the Authorization header and is NOT written to the file.
It prints, per snapshot: the forward / rear reading, how many returns the guard USED, how many it ignored inside min_range, and the position of the
nearest returns (x forward, y left, z up from the ground, metres), so a phantom 0.4 m ahead can be traced to a body part, a person or a mount error.
"""
import argparse
import json
import time
import urllib.error
import urllib.request


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--every", type=float, default=0.5)
    ap.add_argument("--max-points", type=int, default=6000)
    ap.add_argument("--out", default="guard_capture.json")
    a = ap.parse_args()
    snaps = []
    for i in range(a.n):
        req = urllib.request.Request(f"{a.url.rstrip('/')}/api/lidar3d?max={a.max_points}", headers={"Authorization": "Bearer " + a.token, "X-Client": "capture-guard"})
        try:
            with urllib.request.urlopen(req, timeout=3) as r:
                d = json.load(r)
        except (urllib.error.URLError, OSError, ValueError) as e:
            print(f"{i:3d}  no answer: {e}")
            time.sleep(a.every)
            continue
        d["wall"] = time.time()
        snaps.append(d)
        f, rr = d.get("fwd") or {}, d.get("rear") or {}
        used = [[round(v / 100, 2) for v in p] for p in (f.get("used") or [])]
        print(f"{i:3d}  scan_age {d.get('age_s')} s  fwd {f.get('distance')}  rear {rr.get('distance')}  used(x,y,z) {used}  ignored_near {d.get('ignored_near_count')}  pts {d.get('n_points')}")
        time.sleep(a.every)
    with open(a.out, "w") as fh:
        json.dump({"snapshots": snaps}, fh)
    print(f"saved {len(snaps)} snapshots to {a.out}")
    return 0 if snaps else 1


if __name__ == "__main__":
    raise SystemExit(main())
