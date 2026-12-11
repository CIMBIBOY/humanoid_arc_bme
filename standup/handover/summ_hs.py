"""Summary of handover_sim result files: one line per trial + totals. Usage: summ_hs.py RESULT.json ..."""
import json, sys
for f in sys.argv[1:]:
    try:
        r = json.load(open(f))
    except Exception as e:  # noqa: BLE001
        print(f, "NO RESULT", e); continue
    print(f.rsplit("/", 1)[-1], r["args"].get("pose"), f"{r['passed']}/{r.get('valid', r['n'])} PASS of valid ({r['n']} run)")
    for t in r["trials"]:
        print("  ", t["k"], t["result"], "getup_s", t["events"].get("getup_s"), "post", t.get("post"), "check", {k: round(v, 3) if isinstance(v, float) else v for k, v in (t.get("finished_check") or {}).items()})
