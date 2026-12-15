"""summarize_swap.py RUN_DIR ... : per run: cycles, stood (get-up reached the gate on the first attempt), swap_ok (no fall in the stand window), swing metric means / maxes,
min link z (floor check). Metrics from *_runner_k?.npz of the successful attempt (the _aN file when the first attempt failed)."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from swap_metrics import metrics
for d in sys.argv[1:]:
    r = json.load(open(os.path.join(d, "result.json")))
    cs = r["cycles"]
    n = len(cs)
    stood1 = sum(1 for c in cs if c.get("getup_attempts") and c["getup_attempts"][0]["ok"])
    stood = sum(1 for c in cs if c.get("getup_ok"))
    sw = sum(1 for c in cs if c.get("swap_ok"))
    rows = []
    for c in cs:
        if not c.get("swap_ok"):
            continue
        k = c["k"]
        fs = sorted(glob.glob(os.path.join(d, f"*_runner_k{k}*.npz")))
        f = fs[-1] if fs else None
        m = metrics(f) if f else None
        if m and len(c["getup_attempts"]) == 1:
            rows.append(m)
    def agg(key, fn): return fn([x[key] for x in rows]) if rows else float("nan")
    mz = [c["min_link_z"] for c in cs if c.get("min_link_z")]
    mzs = [c["min_link_z_stand"] for c in cs if c.get("min_link_z_stand")]
    print(f"{os.path.basename(d)}: cycles {n} stood_first_try {stood1} stood_any {stood} swap_ok {sw} | metrics n={len(rows)} (first-attempt successes): "
          f"pitch_p2p mean {agg('pitch_p2p', np.mean):.1f} max {agg('pitch_p2p', np.max):.1f}; gy_pitch_peak mean {agg('gy_pitch_peak', np.mean):.2f} max {agg('gy_pitch_peak', np.max):.2f}; "
          f"gy_roll_peak mean {agg('gy_roll_peak', np.mean):.2f} max {agg('gy_roll_peak', np.max):.2f}; leg_dq_p99 mean {agg('leg_dq_p99', np.mean):.1f}; pitch_gate {agg('pitch_gate', np.mean):.2f}; "
          f"min_link_z(all phases) {min((x['all'] for x in mz), default=float('nan')):.3f} arm {min((x['arm'] for x in mz), default=float('nan')):.3f} stand-window {min((x['all'] for x in mzs), default=float('nan')):.3f}")
    print("   info:", open(os.path.join(d, "info.txt")).read().strip())
