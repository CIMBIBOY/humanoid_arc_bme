#!/usr/bin/env python3
"""READ-ONLY jitter meter for the real-time loop SONIC runs in (50 Hz). It only SUBSCRIBES; it never publishes.

What it does: for --seconds it listens to the robot's `rt/lowcmd` (the command stream SONIC writes, nominally every
20 ms) and `rt/lowstate` (the robot's state stream), records when each message arrives, and reports per topic the
message count and rate, the period p50 / p90 / p99 / p99.9 / max (ms), how many periods were late (longer than the
deadline plus a tolerance) and how many whole cycles were lost. It uses the same read-only SDK guard as
deploy/scripts/inventory/sdk_probe.py (the SDK's publisher class is replaced by one that raises) and needs the same
acknowledgement flag. Nothing here commands the robot, calls an RPC client or changes the Jetson's settings.

How to run it on the robot (gate R1 in docs/plan/demo-fetch-20261212.md: "SONIC loop p99 within its limit with
everything on"). Two terminals on the Jetson, SONIC already running and the robot standing on the gantry:

    1. Baseline, only SONIC running (60 s):
         python3 scripts/jetson/loop_jitter.py --i-understand-read-only --seconds 60 --out r1_baseline.json
    2. Everything on: start the real stack as in the morning (autonomy, camera, lidar, DLIO, YOLO), then in terminal A
         python3 scripts/jetson/onnx_bench.py --providers tensorrt,cuda --background yolo11n-seg --background-hz 5 --runs 600
       and in terminal B, started a few seconds later so that the bench is running during the whole window:
         python3 scripts/jetson/loop_jitter.py --i-understand-read-only --seconds 60 --out r1_loaded.json
    3. Compare r1_loaded.json with r1_baseline.json: see scripts/jetson/README.md for the pass criteria.

The arrival times are taken in a Python callback on the Jetson, so they contain the DDS delivery time and the
scheduling noise of this process. Read the loaded run against the baseline run, not against zero. Exit code: 0 when
the lowcmd p99 period is at most --max-p99-ms (default 25), 1 when it is larger or no lowcmd arrived (SONIC is not
publishing), 2 on a usage error (also: the acknowledgement flag is missing).
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "deploy", "scripts", "inventory"))
from probe_common import percentile, require_ack, utc_stamp, write_json  # noqa: E402
from sdk_probe import MAX_ARRIVALS, TopicRecorder, detect_iface, guard_sdk  # noqa: E402

LOWCMD, LOWSTATE = "rt/lowcmd", "rt/lowstate"
TOPIC_TYPES = {LOWCMD: "LowCmd_", LOWSTATE: "LowState_"}   # both in unitree_sdk2py.idl.unitree_hg.msg.dds_
PERCENTILES = (("p50", 50.0), ("p90", 90.0), ("p99", 99.0), ("p99.9", 99.9))


def period_stats(times_s: Sequence[float], deadline_ms: float, tolerance: float = 0.25) -> dict[str, Any]:
    """Statistics of the intervals between arrival times (seconds, ascending).

    `late` counts periods longer than deadline_ms * (1 + tolerance); `lost_cycles` counts whole deadlines missing
    (a period of 61 ms against 20 ms lost 2 cycles; a period under 1.5 deadlines lost none). With fewer than two
    arrivals there is no period and the period fields are None.
    """
    n = len(times_s)
    out: dict[str, Any] = {"count": n, "deadline_ms": deadline_ms, "late_above_ms": round(deadline_ms * (1 + tolerance), 3)}
    dts = [(b - a) * 1e3 for a, b in zip(times_s, times_s[1:])]
    if not dts:
        return {**out, "mean_hz": None, "period_ms": None, "late": 0, "lost_cycles": 0}
    span = times_s[-1] - times_s[0]
    out["mean_hz"] = round((n - 1) / span, 3) if span > 0 else None
    out["period_ms"] = {k: round(percentile(dts, q), 3) for k, q in PERCENTILES} | {"max": round(max(dts), 3)}
    out["late"] = sum(1 for d in dts if d > out["late_above_ms"])
    out["lost_cycles"] = sum(max(0, round(d / deadline_ms) - 1) for d in dts)
    return out


def record_arrivals(seconds: float, iface: str | None, domain: int, topics: dict[str, type], sdk, sleep: Callable[[float], None] = time.sleep,
                    mono: Callable[[], float] = time.monotonic) -> dict[str, list[float]]:
    """Subscribe to `topics` ({name: DDS message type}) for `seconds` and return the arrival times of each (seconds,
    `mono` clock). The SDK's publisher class is disabled first, so nothing in this process can write to the bus."""
    guard_sdk(sdk)
    if iface:
        sdk.ChannelFactoryInitialize(domain, iface)
    else:
        sdk.ChannelFactoryInitialize(domain)
    recorders = {name: TopicRecorder(name, typ.__name__, mono=mono) for name, typ in topics.items()}
    subs = []
    for name, typ in topics.items():
        sub = sdk.ChannelSubscriber(name, typ)
        sub.Init(recorders[name], 0)
        subs.append(sub)
    sleep(seconds)
    for sub in subs:
        sub.Close()
    return {name: list(rec.t_mono) for name, rec in recorders.items()}


def build_report(arrivals: dict[str, list[float]], deadline_ms: float, state_deadline_ms: float, tolerance: float,
                 max_p99_ms: float) -> dict[str, Any]:
    """Per-topic period statistics plus the verdict on the lowcmd stream (the one SONIC owns)."""
    topics = {LOWCMD: period_stats(arrivals[LOWCMD], deadline_ms, tolerance),
              LOWSTATE: period_stats(arrivals[LOWSTATE], state_deadline_ms, tolerance)}
    cmd = topics[LOWCMD]
    if cmd["period_ms"] is None:
        verdict = {"ok": False, "reason": "no rt/lowcmd arrived: SONIC is not publishing (or the wrong --iface / --domain)"}
    elif cmd["period_ms"]["p99"] > max_p99_ms:
        verdict = {"ok": False, "reason": f"lowcmd p99 period {cmd['period_ms']['p99']} ms > {max_p99_ms} ms"}
    else:
        verdict = {"ok": True, "reason": f"lowcmd p99 period {cmd['period_ms']['p99']} ms <= {max_p99_ms} ms"}
    return {"topics": topics, "max_p99_ms": max_p99_ms, "verdict": verdict}


def format_report(rep: dict[str, Any]) -> str:
    head = f"{'topic':<12}{'count':>7}{'Hz':>8}{'p50':>8}{'p90':>8}{'p99':>8}{'p99.9':>8}{'max':>8}{'late':>6}{'lost':>6}   deadline"
    lines = [head, "-" * len(head)]
    for name, t in rep["topics"].items():
        p = t["period_ms"] or {}
        cell = lambda k: f"{p[k]:>8.2f}" if k in p else f"{'-':>8}"  # noqa: E731
        hz = f"{t['mean_hz']:>8.1f}" if t["mean_hz"] else f"{'-':>8}"
        lines.append(f"{name:<12}{t['count']:>7}{hz}{cell('p50')}{cell('p90')}{cell('p99')}{cell('p99.9')}{cell('max')}"
                     f"{t['late']:>6}{t['lost_cycles']:>6}   {t['deadline_ms']:g} ms (late above {t['late_above_ms']:g})")
    lines.append("periods in ms between message arrivals; late = longer than the late threshold; lost = whole cycles missing")
    lines.append(("PASS: " if rep["verdict"]["ok"] else "FAIL: ") + rep["verdict"]["reason"])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, sdk=None, topic_types: dict[str, type] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    require_ack(argv, "loop_jitter.py")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--i-understand-read-only", action="store_true", help="required: this script only subscribes")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--iface", default="auto", help="network interface on 192.168.123.x; 'auto' finds it, 'none' lets the SDK pick")
    ap.add_argument("--domain", type=int, default=0)
    ap.add_argument("--deadline-ms", type=float, default=20.0, help="period of the SONIC command loop (50 Hz)")
    ap.add_argument("--state-deadline-ms", type=float, default=2.0, help="period of rt/lowstate (500 Hz on the G1; VERIFY from the printed rate)")
    ap.add_argument("--tolerance", type=float, default=0.25, help="a period is late above deadline * (1 + tolerance)")
    ap.add_argument("--max-p99-ms", type=float, default=25.0, help="exit 1 when the lowcmd p99 period is larger")
    ap.add_argument("--out", help="write the JSON report here")
    a = ap.parse_args(argv)
    if min(a.seconds, a.deadline_ms, a.state_deadline_ms, a.max_p99_ms) <= 0 or a.tolerance < 0:
        ap.error("--seconds, the deadlines and --max-p99-ms must be positive and --tolerance not negative")
    if a.seconds * 1e3 / min(a.deadline_ms, a.state_deadline_ms) > MAX_ARRIVALS:
        ap.error(f"--seconds: the recorder keeps at most {MAX_ARRIVALS} arrivals per topic; use a shorter window")
    iface = detect_iface() if a.iface == "auto" else (None if a.iface == "none" else a.iface)
    if sdk is None:
        try:
            sdk = importlib.import_module("unitree_sdk2py.core.channel")
            idl = importlib.import_module("unitree_sdk2py.idl.unitree_hg.msg.dds_")
        except ImportError as e:
            print(f"error: unitree_sdk2py is not importable here ({e}); run this on the robot", file=sys.stderr)
            return 2
        topic_types = {name: getattr(idl, typ) for name, typ in TOPIC_TYPES.items()}
    print(f"[loop_jitter] read-only; listening {a.seconds:g} s on iface={iface} domain={a.domain}")
    arrivals = record_arrivals(a.seconds, iface, a.domain, topic_types, sdk)
    rep = build_report(arrivals, a.deadline_ms, a.state_deadline_ms, a.tolerance, a.max_p99_ms)
    print(format_report(rep))
    if a.out:
        write_json(a.out, {"tool": "loop_jitter", "utc": utc_stamp(), "iface": iface, "domain": a.domain, "seconds": a.seconds, **rep})
        print(f"[loop_jitter] wrote {a.out}")
    return 0 if rep["verdict"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
