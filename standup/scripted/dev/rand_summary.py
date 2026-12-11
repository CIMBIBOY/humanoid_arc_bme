"""Summary of a run_isaac_rand.sh result: rand_summary.py isaac/NAME.json [N_RANDOM]"""
import json, sys
import numpy as np
d = json.load(open(sys.argv[1])); n = int(sys.argv[2]) if len(sys.argv) > 2 else 999
for t in d["trials"]:
    c = t.get("cond", {}); ev = t["events"]; post = t.get("post") or {}
    log = t["log"]; z = np.array([r["z"] for r in log]); tl = np.array([r["tilt"] for r in log]); ts = np.array([r["t"] for r in log])
    vz = np.diff(z) / np.maximum(np.diff(ts), 1e-3)
    tag = "RAND " if t["k"] < n else "ABORT"
    print(tag, t["k"], t["result"][:60], "| mu %.2f dm %+.2f pd %.2f yaw %+.2f" % (c.get("friction", 0), c.get("dmass", 0), c.get("pd", 0), c.get("yaw", 0)),
          "| rt", t.get("rt_trial"), "rt_stand", t.get("rt_factor_stand"), "| getup_s", ev.get("getup_s"),
          "| post maxtilt", post.get("max_tilt"), "drift", post.get("drift_m"),
          "| end z %.3f tilt %.1f, max z %.2f, min vz %.2f m/s" % (z[-1], tl[-1], z.max(), vz.min()))
