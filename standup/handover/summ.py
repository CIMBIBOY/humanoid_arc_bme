import json, sys
for f in sys.argv[1:]:
    r = json.load(open(f)); out = []
    for t in r["trials"]:
        s, e = t["summary"], t["events"]
        valid = "init_done" in e and e.get("wall_first_to_init_done") is not None and abs((e["init_done"] - e["first_cmd"]) - e["wall_first_to_init_done"]) < 0.25 and e["wall_first_to_init_done"] >= (r["args"].get("ramp") or 3.0) - 0.2
        out.append((("S" if s["survived"] else "F") + ("" if valid else "?"), s["max_tilt_after_first_cmd"], s["min_z_after_first_cmd"], s["fall_t"], s["final"]["tilt"]))
    v = [o for o in out if "?" not in o[0]]
    print(f.rsplit("/", 1)[-1], "valid survive %d/%d" % (sum(o[0] == "S" for o in v), len(v)), out)
