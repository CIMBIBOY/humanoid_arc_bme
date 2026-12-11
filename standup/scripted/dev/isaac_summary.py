"""Per-trial summary of a run_isaac_batch.sh result: isaac_summary.py isaac/NAME.json [names...]
z_max: highest pelvis height; z_end / tilt_end: at the end of the get-up phase; result from the harness."""
import json
import sys

r = json.load(open(sys.argv[1]))
names = sys.argv[2:]
for k, tr in enumerate(r["trials"]):
    L = [e for e in tr["log"] if e["ph"] == "getup"]
    if not L:
        print(k, tr.get("result"))
        continue
    zs = [e["z"] for e in L]
    t0 = L[0]["t"]
    # lowest tilt reached after plan time 11 s (the crouch-to-feet transition)
    late = [e for e in L if e["t"] - t0 > 11.0]
    tmin = min((e["tilt"] for e in late), default=None)
    print(json.dumps({"k": k, "traj": names[k] if k < len(names) else None, "result": tr.get("result"),
                      "z_max": max(zs), "tilt_min_after_11s": tmin, "z_end": zs[-1], "tilt_end": L[-1]["tilt"],
                      "events": tr.get("events")}))
