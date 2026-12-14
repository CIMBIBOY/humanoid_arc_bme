"""lims.py RUN_DIR... : per-phase max over all trials of the safe-limit metrics (from r.json 'lim' / 'onsets' / 'coll')"""
import json, sys, collections
A = collections.defaultdict(lambda: collections.defaultdict(float)); n = 0; stood = 0
for d in sys.argv[1:]:
    for t in json.load(open(d + "/r.json"))["trials"]:
        n += 1; stood += t["result"] == "STOOD"
        for ph, l in (t.get("lim") or {}).items():
            a = A[ph]
            a["hand_rel"] = max(a["hand_rel"], *l["hand_speed_rel_torso"]); a["dex"] = max(a["dex"], *l["F_floor_dex"]); a["wristF"] = max(a["wristF"], *l["F_floor_wrist"])
            a["hand_body"] = max(a["hand_body"], *l["F_hand_trunk"], *l["F_self"]); a["tau"] = max(a["tau"], l["tau_ratio_peak"][0]); a["dq"] = max(a["dq"], l["dq_ratio_peak"][0])
        for o in t.get("onsets") or []:
            A[o[0]]["onset"] = max(A[o[0]]["onset"], o[3])
        for ph, c in (t.get("coll") or {}).items():
            A[ph]["hclr_min"] = min(A[ph].get("hclr_min", 9.0), c.get("hclr_min", 9.0))
print(f"stood {stood}/{n}")
print("phase       hand_rel dex3_floor wristF hand_body tau_ratio onset hclr_min")
for ph, a in A.items():
    print(f"{ph:10s} {a['hand_rel']:8.2f} {a['dex']:10.0f} {a['wristF']:7.0f} {a['hand_body']:9.0f} {a['tau']:9.2f} {a['onset']:6.2f} {a.get('hclr_min', 9):8.3f}")
