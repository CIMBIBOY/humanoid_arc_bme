#!/usr/bin/env python3
"""Apply the hand-over gate (runner/gate_spec.py through the runner's own FinishedCheck) to the traces saved by gate_stats.py and
print the end-state distribution the tolerances were chosen from.

    python gate_analyse.py gate_stats.npz            # (GR00T_WBC_DIR is not needed here)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "runner"))
import getup_runner as g  # noqa: E402


def analyse(path, cfg=None):
    z = np.load(path)
    n = int(z["n"])
    out = {"episodes": n, "aborted": 0, "no_gate": 0, "gate": []}
    for i in range(n):
        meta = z[f"e{i:04d}_meta"]
        if meta[2] == 1:
            out["aborted"] += 1
            continue
        t, q, dq, quat, gy = (z[f"e{i:04d}_{k}"] for k in ("t", "q", "dq", "quat", "gyro"))
        fc = g.FinishedCheck(cfg or g.DoneCfg())
        gate = None
        for k in range(len(t)):
            s = g.Sample(t=t[k], q=q[k], dq=dq[k], tau=np.zeros(29), quat=quat[k], gyro=gy[k], acc=np.zeros(3))
            h, _ = g.estimate_height(q[k], quat[k])
            if fc.update(t[k], s, h, g.tilt_deg(quat[k])):
                gate = k
                break
        if gate is None:
            out["no_gate"] += 1
            continue
        d = np.abs(q[gate] - g.SONIC_DEFAULT)
        out["gate"].append({"episode": i, "t_after_plan_end": float(t[gate] - t[0]), "leg": float(d[:12].max()),
                            "waist": float(d[12:15].max()), "arm": float(d[15:].max()), "retries": int(meta[3]),
                            "v": dict(fc.last)})
    return out


def report(o) -> str:
    gs = o["gate"]
    lines = [f"episodes {o['episodes']}: gate reached {len(gs)}, plan aborted {o['aborted']}, plan ended but gate never held {o['no_gate']}"]
    for k in ("leg", "waist", "arm", "t_after_plan_end"):
        c = np.array([x[k] for x in gs])
        lines.append(f"  {k:18s} min {c.min():.3f} median {np.median(c):.3f} p95 {np.percentile(c, 95):.3f} p99 {np.percentile(c, 99):.3f} max {c.max():.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(analyse(sys.argv[1])))
