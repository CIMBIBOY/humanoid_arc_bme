"""markdown tables for REPORT.md: python mk_tables.py base_x.json final_x.json"""
import sys, json, numpy as np
sys.path.insert(0, '.')
from fg_eval import summarize, by_class
B = json.load(open(sys.argv[1])); F = json.load(open(sys.argv[2]))
def row(lab, s, R):
    d = summarize(s, R)
    ends = ', '.join(f'{k} {v}' for k, v in d['ends'].items())
    lat = '' if d['latency_med'] is None else f"{d['latency_med']:.2f} / {d['latency_max']:.2f}"
    lead = '' if d['lead_min'] is None else f"{d['lead_min']:.2f}"
    return (f"| {lab} {s} | {d['hand_ok']}/40 | {d['floor_contacts']} | {d['self_contacts']} | {d['f_torso_med']:.0f} / {d['f_torso_max']:.0f} | "
            f"{d['a_head_med']:.1f} / {d['a_head_max']:.1f} | {d['a_torso_med']:.1f} | {d['tau_sat_max']:.2f} | {d['ext_max']:.0f} | {d['hand_v_med']:.2f} / {d['hand_v_max']:.2f} | {d['fired']} | {lat} | {lead} | {d['cls_ok']}/{d['cls_n']} | {ends} |")
print("| run | hand_ok (no floor, no self) | hand floor | hand self | torso F med/max N | head acc 15 ms med/max g | torso acc med g | motor sat. s max | ext. joint load max (x EFF) | hand speed med/max m/s | fired | latency med/max s | lead min s | class ok | end poses |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for s in ('D0', 'D1', 'D2'):
    print(row('baseline', s, B[s])); print(row('guard', s, F[s]))
print()
print("by direction class (hand_ok /10, median head acc g, median torso F N), baseline -> guard")
for s in ('D0', 'D1'):
    b = by_class(B[s]); f = by_class(F[s])
    print(f"- {s}: " + "; ".join(f"{k}: {b[k]['hand_ok']}->{f[k]['hand_ok']}/10, head {b[k]['a_head']}->{f[k]['a_head']}, torso {b[k]['f_torso']:.0f}->{f[k]['f_torso']:.0f}" for k in ('fwd', 'back', 'left', 'right')))
