"""rand_v9: trials 0-2 forced abort at 20 s (conditions of rand_v8 trials that stood), 3-7 the 5 failing rand_v8
conditions, 8-27 fresh (seed 2). Reads the harness log (live) and, if present, isaac/rand_v9.json."""
import json, os, sys
import numpy as np
L = (__import__("os").environ["ARC_DATA_DIR"] + "/pipeline_test/runs/sc_rand_v9.log")
res = {}
for l in open(L, errors="replace"):
    if l.startswith("RAND_TRIAL"):
        k = int(l.split()[1]); res[k] = json.loads(l.split(" ", 2)[2])
for k in sorted(res):
    c = res[k]["cond"]
    try:
        p = np.load(f"isaac/rand_v9_k{k}.npz"); rt = int(p["retries"].max()); r_end = int(p["row"][-2]) if len(p["row"]) > 1 else None
    except Exception:
        rt, r_end = None, None
    grp = "ABORT20" if k < 3 else ("V8FAIL " if k < 8 else "FRESH  ")
    print(grp, k, c["src"], res[k]["result"][:40], "mu %.2f dm %+.2f pd %.2f" % (c["friction"], c["dmass"], c["pd"]), "retries", rt, "last row", r_end)
if os.path.exists("isaac/rand_v9.json"):
    d = json.load(open("isaac/rand_v9.json"))
    for t in d["trials"][:3]:
        log = t["log"]; ts = np.array([r["t"] for r in log]); z = np.array([r["z"] for r in log]); tl = np.array([r["tilt"] for r in log])
        vz = np.diff(z) / np.maximum(np.diff(ts), 1e-3)
        i0 = int(np.argmax(z))
        print("abort trial", t["k"], "max z %.2f at %.1f s; z/tilt after:" % (z[i0], ts[i0]),
              [(round(float(ts[j]), 1), round(float(z[j]), 2), round(float(tl[j]))) for j in range(i0, len(ts), 5)][:14],
              "min vz %.2f m/s, end z %.2f tilt %.0f" % (vz[i0:].min(), z[-1], tl[-1]))
