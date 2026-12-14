"""coll_sum.py RES.json [RES2.json ...] : per plan phase over all trials: seeds with contact (>0 s) / mean s / min hand clearance for each contact kind."""
import json, sys, collections
agg = collections.OrderedDict()
n = 0
for f in sys.argv[1:]:
    for t in json.load(open(f))["trials"]:
        n += 1
        for ph, d in (t.get("coll") or {}).items():
            a = agg.setdefault(ph, collections.defaultdict(list))
            for k in ("floor", "self", "arm_arm", "arm_leg", "arm_trunk", "hand_trunk"):
                a[k].append(d.get(k, 0.0))
            a["hclr_min"].append(d.get("hclr_min", 9)); a["hh"].append(d.get("hh_min", 9)); a["hz"].append(d.get("hz_min", 9)); a["hd3_min"].append(d.get("hd3_min", 9)); a["viol"].append(d.get("clr_viol_s", 0.0))
print(f"{n} trials; per phase: [seeds with contact / mean s of contact]  floor | hand-self(+other robot parts) | arm-arm | arm-leg | arm-trunk | hand-trunk(hip/pelvis/thigh...) | min clearance (m) | seeds violating clearance")
for ph, a in agg.items():
    def f(k):
        v = a[k]; return f"{sum(x > 0 for x in v)}/{sum(v) / max(len(v), 1):.2f}"
    print(f"{ph:7s} {f('floor'):>9s} {f('self'):>9s} {f('arm_arm'):>9s} {f('arm_leg'):>9s} {f('arm_trunk'):>9s} {f('hand_trunk'):>9s}  hclr {min(a['hclr_min']):+.3f} hd3(body) {min(a['hd3_min']):.3f} hand-hand {min(a['hh']):.3f} hand-z {min(a['hz']):+.3f}  viol {sum(x > 0 for x in a['viol'])}/{sum(a['viol'])/max(len(a['viol']),1):.2f}s")
