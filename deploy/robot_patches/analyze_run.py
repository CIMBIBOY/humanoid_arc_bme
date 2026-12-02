#!/usr/bin/env python3
"""Summarise one robot run folder (events.jsonl, cmd.jsonl, state.jsonl): what moved, tilt, yaw tracking, guard readings, disarms and why.
    python3 analyze_run.py ~/g1_runs/run_20261203_101500 [--out report_run.txt]
numpy only. Same numbers as the 2026-12-02 analysis in docs/click_to_go_experiments.md, so runs can be compared."""
import argparse
import collections
import json
import math
import sys

import numpy as np


def rows(path):
    out = []
    try:
        with open(path) as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    L = []
    P = lambda s="": (L.append(s), print(s))  # noqa: E731
    ev, cmd, stt = rows(f"{a.run}/events.jsonl"), rows(f"{a.run}/cmd.jsonl"), rows(f"{a.run}/state.jsonl")
    P(f"run {a.run}: {len(ev)} events, {len(cmd)} command rows, {len(stt)} state rows")
    for e in ev:
        if e.get("kind") == "transition" and e.get("to") != e.get("from"):
            P(f"  transition {e.get('from')} -> {e.get('to')}  reason={e.get('reason')}  heartbeat_age={e.get('heartbeat_age')}  state_age={e.get('state_age')}")
    names = collections.Counter(e.get("event") for e in ev if e.get("kind") == "event")
    P("  events: " + ", ".join(f"{k} x{v}" for k, v in names.most_common(12)))
    if cmd:
        vx = np.array([c["cmd"][0] for c in cmd]); vy = np.array([c["cmd"][1] for c in cmd]); wz = np.array([c["cmd"][2] for c in cmd])
        dur = cmd[-1]["wall"] - cmd[0]["wall"]
        P(f"  commands: {dur:.0f} s, {len(cmd) / max(dur, 1e-9):.0f} rows/s; vx max {vx.max():.2f} min {vx.min():.2f}; |vy| max {abs(vy).max():.2f}; |wz| max {abs(wz).max():.2f}")
        P(f"  walking rows (vx>0.05): {(vx > 0.05).sum()}  ~{(vx > 0.05).sum() * dur / len(cmd):.0f} s; sources {dict(collections.Counter(c.get('source') for c in cmd))}")
        ob = collections.Counter((c.get("obstacle") or {}).get("reason") for c in cmd)
        P(f"  obstacle stage reasons (rows): {dict(ob)}")
        d = [c["obstacle"]["distance"] for c in cmd if (c.get("obstacle") or {}).get("reason") == "blocked" and c["obstacle"].get("distance") is not None]
        if d:
            P(f"  blocked readings: n {len(d)} median {np.median(d):.2f} m min {min(d):.2f} max {max(d):.2f}  (constant value = a phantom, see capture_guard.py)")
        held = sum(1 for c in cmd if c.get("held"))
        P(f"  rows with the input held: {held}")
    if stt:
        T = np.array([s["wall"] for s in stt]); q = np.array([s["state"]["imu"]["quat"] for s in stt], float)
        tl = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1)))
        P(f"  tilt (IMU quaternion, {len(stt) / max(T[-1] - T[0], 1e-9):.1f} Hz): median {np.median(tl):.1f} p99 {np.percentile(tl, 99):.1f} max {tl.max():.1f} deg")
        if cmd:
            ct = np.array([c["wall"] for c in cmd]); cv = np.interp(T, ct, [c["cmd"][0] for c in cmd]); cw = np.interp(T, ct, [c["cmd"][2] for c in cmd])
            yaw = np.unwrap(np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)))
            yr = np.gradient(yaw, T)
            m = cv > 0.15
            P(f"  while walking (vx cmd>0.15, {int(m.sum())} state rows): tilt p99 {np.percentile(tl[m], 99) if m.any() else float('nan'):.1f} deg")
            for lo, hi in ((-0.6, -0.2), (-0.2, -0.05), (0.05, 0.2), (0.2, 0.6)):
                k = m & (cw >= lo) & (cw < hi)
                if k.sum() > 10:
                    P(f"    wz cmd [{lo:+.2f},{hi:+.2f}): n {int(k.sum())} measured yaw rate mean {yr[k].mean():+.3f} rad/s")
    if a.out:
        with open(a.out, "w") as fh:
            fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
