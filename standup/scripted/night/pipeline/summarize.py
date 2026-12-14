"""Per-stage pass counts over pipeline result.json files.  python3 summarize.py RUNDIR [RUNDIR ...]   (RUNDIR contains result.json)"""
import json, sys, statistics as S
from pathlib import Path

rows = []
for d in sys.argv[1:]:
    f = Path(d) / "result.json"
    if not f.exists():
        continue
    r = json.load(open(f))
    for c in r["cycles"]:
        c["_inst"] = Path(d).name
        rows.append(c)
full = [c for c in rows if not c.get("final_getup_only")]
fin = [c for c in rows if c.get("final_getup_only")]
def cnt(key, pool=None, val=True):
    pool = full if pool is None else pool
    return sum(1 for c in pool if c.get(key) == val)
print(f"cycles run: {len(full)} full + {len(fin)} final get-up-only; instances: {sorted({c['_inst'] for c in rows})}")
tot = len(rows)
print(f"getup_ok (scripted plan from the landed/lying pose, no teleport, all cycles incl. final): {sum(1 for c in rows if c.get('getup_ok'))}/{tot}")
print(f"  ... incl. teleport fallback: {sum(1 for c in rows if c.get('getup_ok_incl_teleport', c.get('getup_ok')))}/{tot}")
by = {}
for c in rows:
    for a in c.get("getup_attempts", []):
        by.setdefault(a["plan"], [0, 0])
        by[a["plan"]][1] += 1
        by[a["plan"]][0] += bool(a["ok"])
print("get-up attempts by plan (ok/total):", by)
print(f"swap_ok (no fall in 5 s after the SONIC hand-over): {sum(1 for c in rows if c.get('swap_ok'))}/{sum(1 for c in rows if 'swap_ok' in c)}")
print(f"pick_ok: {cnt('pick_ok')}/{len(full)}")
print(f"trip_triggered (a fall followed the trip/push): {cnt('trip_triggered')}/{len(full)}")
print(f"fg fired / swap SONIC->guard happened: {cnt('swapped_to_fg')}/{len(full)}")
lat = [c["fg_latency_from_onset_s"] for c in full if c.get("fg_latency_from_onset_s") is not None]
if lat:
    print(f"fg detect latency from fall onset (last tilt<12 deg before pelvis<0.5 m), s: n={len(lat)} median {S.median(lat):.2f} min {min(lat):.2f} max {max(lat):.2f}")
print(f"hand-hand contact cycles: {sum(1 for c in full if c.get('hand_hand_contact_n',0)>0)}/{len(full)}   hand-body (hip/torso/legs) contact cycles: {sum(1 for c in full if c.get('hand_body_contact_n',0)>0)}/{len(full)}")
print(f"hand_floor_contact: {cnt('hand_floor_contact')}/{len(full)}   hand_self_contact: {cnt('hand_self_contact')}/{len(full)}   object_floor_contact: {cnt('object_floor_contact')}/{len(full)}")
def kinds(c):
    ks = {k.split("|")[0] for k in (c.get("hand_floor_pairs") or {})}
    return {"hand": any("hand_" in k for k in ks), "wrist": any("wrist" in k for k in ks), "left": any(k.startswith("left") for k in ks), "right": any(k.startswith("right") for k in ks)}
kk = [kinds(c) for c in full]
print(f"  hand-floor split: Dex3 hand links {sum(k['hand'] for k in kk)}/{len(full)}, wrist only (no hand link) {sum(1 for k in kk if k['wrist'] and not k['hand'])}/{len(full)}, left {sum(k['left'] for k in kk)}, right (the carrying hand) {sum(k['right'] for k in kk)}")
both = sum(1 for c in full if not c.get("hand_floor_contact") and not c.get("object_floor_contact"))
print(f"  hands AND object free of the floor (whole cycle): {both}/{len(full)};  among cycles that fell: {sum(1 for c in full if c.get('fell') and not c.get('hand_floor_contact') and not c.get('object_floor_contact'))}/{sum(1 for c in full if c.get('fell'))}")
for key in ("head_peak_acc_ms2", "head_peak_acc_w10ms_ms2", "head_peak_acc_w20ms_ms2", "head_peak_acc_w50ms_ms2"):
    v = [c[key] for c in full if c.get(key) is not None]
    if v:
        print(f"  {key}: n={len(v)} median {S.median(v):.0f} max {max(v):.0f} m/s2 (= {S.median(v)/9.81:.0f} g / {max(v)/9.81:.0f} g)")
hp = [c["head_peak_acc_ms2"] for c in full if c.get("head_peak_acc_ms2") is not None]
if hp:
    print(f"head peak acceleration m/s2 (whole stand+walk+fall): median {S.median(hp):.0f} max {max(hp):.0f}")
ordered = {}
for c in rows:
    ordered.setdefault(c["_inst"], []).append(c)
# recovered(k): cycle k fell and the NEXT cycle started from the landed pose (not teleported) and its scripted get-up worked
rec = []
for inst, cs in ordered.items():
    for a, b in zip(cs[:-1], cs[1:]):
        if a.get("fell"):
            rec.append((inst, a["k"], b.get("start"), bool(b.get("getup_ok")), b.get("plan")))
land = [r for r in rec if r[2] == "landed"]
print(f"fell -> next cycle starts from the landed pose: {len(land)}/{len(rec)} (others were teleported onto the back first); recovered (scripted get-up OK from the landed pose): {sum(1 for r in land if r[3])}/{len(land)}")
print("get-up by start kind (ok/total, first attempt+retries, no teleport fallback):", {kind: [sum(1 for c in rows if c.get('start') == kind and c.get('getup_ok')), sum(1 for c in rows if c.get('start') == kind)] for kind in ('spawn', 'landed', 'teleport')})
for c in full:
    print(" ", c["_inst"], c["k"], c.get("plan"), "getup", c.get("getup_ok"), "swap", c.get("swap_ok"), "pick", c.get("pick_ok"), "trip", c.get("trip_triggered"), "fg", c.get("swapped_to_fg"),
          "lat", c.get("fg_latency_from_onset_s"), "handF", c.get("hand_floor_contact"), "handS", c.get("hand_self_contact"), "objF", c.get("object_floor_contact"),
          "head", c.get("head_peak_acc_ms2"), "landed", (c.get("landed") or {}).get("pose"), c.get("result"))
