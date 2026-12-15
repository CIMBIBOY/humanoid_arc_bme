"""Per fall-direction breakdown of a replay variant: python3 dirbreak.py result.json [variant_name]"""
import json, sys, collections
d = json.load(open(sys.argv[1]))["replay"]
v = [x for x in d["variants"] if len(sys.argv) < 3 or x["name"] == sys.argv[2]][0]
grp = {0: "forward", 1: "fwd-diag", 7: "fwd-diag", 2: "side", 6: "side", 3: "back-diag", 5: "back-diag", 4: "back"}
b = collections.defaultdict(lambda: collections.Counter())
for e in v["per_event"]:
    k = grp.get(e["cls"], "?")
    b[k]["n"] += 1
    b[k]["dex"] += e["dex_floor_n"] > 0
    b[k]["wrist"] += e["wrist_floor_n"] > 0
    b[k]["cup"] += bool(e["obj_floor"])
    b[k]["anyhand_or_cup"] += (e["dex_floor_n"] > 0) or bool(e["obj_floor"])
print(v["name"], "events", len(v["per_event"]))
for k in ("forward", "fwd-diag", "side", "back-diag", "back"):
    c = b[k]
    print(f"  {k:10s} n={c['n']:2d}  hand links on floor {c['dex']:2d}  wrist on floor {c['wrist']:2d}  cup on floor {c['cup']:2d}  hand link or cup {c['anyhand_or_cup']:2d}")
