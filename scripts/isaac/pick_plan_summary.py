"""Summarise the per-trial JSON results of pick_plan_sim.py: python3 pick_plan_summary.py "<glob>" [...]. Prints successes per group (file name minus the
trailing _<n>), failure reasons, tilt / closure-drift statistics. Pure python."""

from __future__ import annotations

import glob
import json
import re
import sys
from collections import Counter, defaultdict


def summarize(rows: dict) -> dict:
    groups = defaultdict(list)
    for name, r in rows.items():
        groups[re.sub(r"_\d+$", "", name)].append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        n = len(rs)
        tilts = [r["tilt_max_deg"] for r in rs if r.get("tilt_max_deg") is not None]
        drifts = [r["closure_drift_max"] for r in rs if r.get("closure_drift_max") is not None]
        out[g] = {"trials": n, "successes": sum(1 for r in rs if r.get("success")),
                  "falls": sum(1 for r in rs if r.get("fell")),
                  "reasons": dict(Counter(r.get("failure_reason") or "ok" for r in rs)),
                  "tilt_max_deg_worst": max(tilts) if tilts else None,
                  "closure_drift_worst": max(drifts) if drifts else None,
                  "lift_max_m_median": sorted(r["lift_max_m"] for r in rs if r.get("lift_max_m") is not None)[len([1 for r in rs if r.get("lift_max_m") is not None]) // 2]
                  if any(r.get("lift_max_m") is not None for r in rs) else None}
    return out


def main(argv) -> int:
    rows = {}
    for pat in argv:
        for f in sorted(glob.glob(pat)):
            try:
                rows[f.rsplit("/", 1)[-1][:-5]] = json.load(open(f))
            except (OSError, ValueError):
                print("unreadable:", f)
    for g, s in summarize(rows).items():
        print(f"{g}: {s['successes']}/{s['trials']} ok, falls {s['falls']}, worst tilt {s['tilt_max_deg_worst']}, worst closure drift {s['closure_drift_worst']}, "
              f"median lift {s['lift_max_m_median']}\n    {s['reasons']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
