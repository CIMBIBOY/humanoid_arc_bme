"""req.py SRVDIR PLAN.npz LAYOUT POSE SEEDS [stop_t] [hold] -> prints the trial summaries (via the server queue)"""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / "standup/scripted/night/isaac_getup"))
from ig_client import Pool
d, plan, lay, pose, seeds = sys.argv[1:6]
if "-" in seeds:
    a, b = seeds.split("-"); sl = list(range(int(a), int(b) + 1))
else:
    sl = [int(x) for x in seeds.split(",")]
job = dict(plan=plan, layout=lay, seeds=sl, pose=pose)
import os
if os.environ.get("REQ_SAVE"): job["save"] = os.environ["REQ_SAVE"]
if len(sys.argv) > 6 and sys.argv[6] != "none": job["stop_t"] = float(sys.argv[6])
if len(sys.argv) > 7: job["hold"] = float(sys.argv[7])
r = Pool([d]).map([job])[0]
if "error" in r: print(r["error"]); sys.exit(1)
out = sys.argv[8] if len(sys.argv) > 8 else None
if out: json.dump(r, open(out, "w"))
for t in r["trials"]:
    print(t["seed"], t["result"], t["verdict"], t["fault"], "done", t["done_t"], "z/tilt", t["end_z"], t["end_tilt"], "ret", t["retries"], "pre", (t["precheck"] or [""])[0][:90], "hf", t["hand_floor"]["t"], "hs", t["hand_self"]["t"])
