"""bk_cmp.py BASE_DIR NEW_DIR : paired per-seed comparison of two ig_sim runs (stood, hand-floor force / time, hand-body/hand-hand, shoulder-pitch and wrist torque)."""
import json, sys
import numpy as np
b, n = sys.argv[1:3]
def load(d):
    r = json.load(open(f"{d}/result.json")); out = {}
    for t in r["trials"]:
        z = np.load(f"{d}/s{t['seed']}_ticks.npz", allow_pickle=True); tm = np.abs(z["tau_meas"]); lim = t.get("lim", {})
        ph = [p for p in lim if p in ("situp", "tuck", "squat", "rise", "stand")]
        out[t["seed"]] = dict(res=t["result"], verdict=t["verdict"], Ffloor=max([max(lim[p]["F_floor"]) for p in ph] or [0]), Ffl_tuck=max(lim.get("tuck", {}).get("F_floor", [0])),
                              Ftrunk=max([max(lim[p]["F_hand_trunk"]) for p in ph] or [0]), Fself=max([max(lim[p]["F_self"]) for p in ph] or [0]),
                              hf_t=t["hand_floor"]["t"], hs_t=t["hand_self"]["t"], ho_t=t["hand_other"]["t"], shP=max(tm[:, 15].max(), tm[:, 22].max()), shR=max(tm[:, 16].max(), tm[:, 23].max()),
                              wr=tm[:, [19, 20, 21, 26, 27, 28]].max(), wr_tuck=None, tauR=t.get("tau_peak_ratio_max"))
    return out
B, N = load(b), load(n)
print(f"{'seed':>4} | {'res':>9} | F_floor max N (base -> new) | tuck F_floor | hand-floor s | hand-body F / s | hand-hand s | shoulder pitch Nm | shoulder roll Nm | wrist max Nm")
for s in sorted(B):
    x, y = B[s], N[s]
    print(f"{s:>4} | {x['res'][:5]}>{y['res'][:5]} | {x['Ffloor']:6.0f} -> {y['Ffloor']:6.0f} | {x['Ffl_tuck']:5.0f} -> {y['Ffl_tuck']:5.0f} | {x['hf_t']:5.2f} -> {y['hf_t']:5.2f} | {max(x['Ftrunk'],x['Fself']):.0f}/{x['hs_t']:.2f} -> {max(y['Ftrunk'],y['Fself']):.0f}/{y['hs_t']:.2f} | {x['ho_t']:.2f} -> {y['ho_t']:.2f} | {x['shP']:5.1f} -> {y['shP']:5.1f} | {x['shR']:5.1f} -> {y['shR']:5.1f} | {x['wr']:5.1f} -> {y['wr']:5.1f}")
