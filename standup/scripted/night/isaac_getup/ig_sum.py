"""ig_sum.py DIR [DIR..]: one line per trial + totals (stood, hand-floor/self time, fail phases)"""
import json, sys, collections
for d in sys.argv[1:]:
    r = json.load(open(f"{d}/result.json"))
    n = len(r["trials"]); st = sum(t["result"] == "STOOD" for t in r["trials"]); pc = sum(t["verdict"] == "precheck" for t in r["trials"])
    def hf(t, k):
        return t[k]["t"]
    ok_hf = [t for t in r["trials"] if t["result"] == "STOOD" and hf(t, "hand_floor") == 0 and hf(t, "hand_self") == 0]          # from plan start + 0.3 s
    ok_hf0 = [t for t in ok_hf if t.get("hand_floor_pre", 0) == 0 and t.get("hand_self_pre", 0) == 0]                          # also during ramp / first 0.3 s
    fails = collections.Counter()
    for t in r["trials"]:
        if t["result"] != "STOOD":
            ph = None
            ev = [e for e in t["events"] if "DEVIATION" in e[1] or "DAMP" in e[1]]
            fails[(t["verdict"], t["fault"], (ev[0][1][:60] if ev else ""))] += 1
    rt = sum(1 for t in r["trials"] if t["result"] == "STOOD" and t["retries"] > 0)
    print(f"{d}: stood {st}/{n} (precheck fails {pc}; stood w/ plan retry {rt}); hands-free(plan+0.3 s on) {len(ok_hf)}, hands-free(incl. ramp) {len(ok_hf0)}")
    for k, v in fails.most_common(): print("    ", v, k)
