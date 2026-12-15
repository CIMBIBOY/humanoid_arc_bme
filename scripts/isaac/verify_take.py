"""Verify a showcase take: the demo chain from the run's logs (humanoid_arc_bme/isaac/take_check.py) and the rendered video.

    python3 scripts/isaac/verify_take.py --run <pipe_runs/NAME> [--video <renders/replay_NAME.mp4>] [--cycles 2] [--json out.json]

Video checks (ffmpeg): per second of the main view (left 2/3 of the frame) the mean luma stays in [40, 215] (no camera inside a
wall: white/black frames), and no run of > 2 s of identical frames (a frozen render). Exit code 0 only if every check passes.
No Isaac needed.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from humanoid_arc_bme.isaac import take_check as TC  # noqa: E402


def video_checks(path: Path, luma=(40.0, 215.0), frozen_s: float = 2.0) -> list[tuple[str, bool, str]]:
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=width,height,r_frame_rate", "-of", "json", str(path)],
                           capture_output=True, text=True, check=True)
    info = json.loads(probe.stdout)
    st = info["streams"][0]
    w, h, dur = int(st["width"]), int(st["height"]), float(info["format"]["duration"])
    num, den = (int(v) for v in st["r_frame_rate"].split("/"))
    fps = num / den
    main_w = w * 2 // 3
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf",
                          f"crop={main_w}:{h}:0:0,signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-", "-f", "null", "-"],
                         capture_output=True, text=True, check=True).stdout
    yavg = [float(v) for v in re.findall(r"YAVG=([0-9.]+)", out)]
    per_s = [sum(yavg[i:i + round(fps)]) / len(yavg[i:i + round(fps)]) for i in range(0, len(yavg), round(fps))]
    bad = [(i, round(v)) for i, v in enumerate(per_s) if not luma[0] <= v <= luma[1]]
    dup = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"crop={main_w}:{h}:0:0,mpdecimate=hi=64:lo=32:frac=1,showinfo", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    kept = [float(v) for v in re.findall(r"pts_time:([0-9.]+)", dup)]
    gaps = [(round(a, 1), round(b - a, 1)) for a, b in zip(kept, kept[1:]) if b - a > frozen_s]
    return [("video length", dur > 30.0, f"{dur:.1f} s at {fps:.0f} fps, {w}x{h}"),
            ("video: camera never inside a wall", not bad, f"seconds with main-view luma outside {luma}: {bad or 'none'}"),
            ("video: never frozen", not gaps, f"stretches of identical frames > {frozen_s} s (start, length): {gaps or 'none'}")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="the e2e.sh run folder")
    ap.add_argument("--video", default=None, help="the rendered take (replay_render.py output)")
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--t1", type=float, default=None, help="the render's end in robot-log time (replay_render.py --t1): the robot must stand there")
    ap.add_argument("--json", default=None, help="also write the results here")
    args = ap.parse_args()
    results = TC.check_take(Path(args.run), args.cycles, args.t1)
    if args.video:
        results += video_checks(Path(args.video))
    for name, ok, msg in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {msg}")
    if args.json:
        Path(args.json).write_text(json.dumps([{"check": n, "ok": ok, "detail": m} for n, ok, m in results], indent=1))
    passed = all(ok for _, ok, _ in results)
    print("TAKE OK" if passed else "TAKE NOT OK")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
