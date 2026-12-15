"""Per-scenario real-time accounting from run_scenarios reports (timing_profile + starts). Plain Python.

    python3 scripts/isaac/timing_report.py gates/A.json [gates/B.json ...]
"""
import json
import sys

for f in sys.argv[1:]:
    d = json.load(open(f))
    st = d.get("starts", [])
    print(f"== {f.split('/')[-1]}  cameras={d.get('args', {}).get('cameras') or 'all'}  starts {len(st)}, fell {sum(bool(s['fallen']) for s in st)}, "
          f"transient max {max([s['transient_m'] for s in st] or [0]):.2f} m")
    for k, v in d["scenarios"].items():
        tp = v.get("timing_profile") or {}
        print(f"  {k}: {'na' if v.get('na') else 'PASS' if v.get('pass') else 'FAIL'} {str(v.get('reason', ''))[:60]:60s} rtf {tp.get('rtf')} drift {tp.get('drift_s')} s "
              f"lag_max {tp.get('lag_max_s')} s, steps lag>50ms {tp.get('phys_steps_lag_gt50ms')} >100ms {tp.get('phys_steps_lag_gt100ms')} of {tp.get('phys_steps')}; "
              f"sleep {tp.get('sleep_s')} cb {tp.get('callbacks_s')} engine+render {tp.get('engine_and_render_s')} outside {tp.get('outside_steps_s')}")
