#!/usr/bin/env python3
"""Detection check of an exported detector on the real camera (or photos): is each lab object seen in 3 of 5 frames?

    python3 tools/vocab/check_detector.py --model ~/g1_models/lab-seg.onnx --expect cup,can --camera [--frames 5] [--interval 1.0]
    python3 tools/vocab/check_detector.py --model lab-seg.onnx --expect person --images a.jpg b.jpg c.jpg

Loads the model with the robot's own loader (humanoid_arc_bme.onboard.perception.yolo_seg.YoloSegDetector, the same
provider choice and thresholds as the autonomy stack), reads --frames frames, and prints for every class that appeared:
in how many frames it was seen, its best confidence and, with --camera, the median depth over its mask in the frames
where that depth was valid. Put ONE object in view per run. A class listed in --expect passes when it is seen in at
least --min-frames frames (default 3 of 5) and, with --camera, with a valid depth in as many of them (the plan's rule:
"seen in 3 of 5 frames with the right colour and valid depth"; the colour is not checked here).

--camera needs pyrealsense2 and the head camera, so it runs on the robot; --images runs anywhere with cv2.
Exit code: 0 when every expected class passes (or none is expected), 1 when one fails, 2 on a usage or load error.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from humanoid_arc_bme.onboard.perception.yolo_seg import YoloSegConfig, YoloSegDetector  # noqa: E402
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame, Pose  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_detector import invalid_depth  # noqa: E402


def median_mask_depth(depth: DepthFrame, mask: np.ndarray) -> float | None:
    """Median of the valid (finite, positive) depth values under `mask` in metres; None when there are none."""
    d = depth.depth[mask]
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.median(d)) if d.size else None


def summarise(frames: Sequence[Sequence[tuple[str, float, float | None]]], expect: Sequence[str], min_frames: int,
              need_depth: bool) -> dict[str, Any]:
    """`frames`: per frame the detections as (label, confidence, median depth or None). Returns per label the frames it
    was seen in, its best confidence and median depth, and `passed` per expected label."""
    seen: dict[str, dict[str, Any]] = defaultdict(lambda: {"frames": 0, "frames_with_depth": 0, "best_conf": 0.0, "depths": []})
    for dets in frames:
        for label in {d[0] for d in dets}:
            same = [d for d in dets if d[0] == label]
            r = seen[label]
            r["frames"] += 1
            r["best_conf"] = max(r["best_conf"], max(d[1] for d in same))
            depths = [d[2] for d in same if d[2] is not None]
            r["frames_with_depth"] += bool(depths)
            r["depths"] += depths
    labels = {k: {"frames": v["frames"], "frames_with_depth": v["frames_with_depth"], "best_conf": round(v["best_conf"], 3),
                  "median_depth_m": round(float(np.median(v["depths"])), 3) if v["depths"] else None} for k, v in seen.items()}
    passed = {c: (labels.get(c, {}).get("frames_with_depth" if need_depth else "frames", 0) >= min_frames) for c in expect}
    return {"frames": len(frames), "labels": labels, "passed": passed}


def grab(source: Callable[[], tuple[np.ndarray | None, DepthFrame | None]], detector: YoloSegDetector, count: int,
         interval_s: float, sleep: Callable[[float], None] = time.sleep) -> list[list[tuple[str, float, float | None]]]:
    """Run the detector on `count` frames from `source` (() -> (rgb, depth)); a missing frame counts as an empty one."""
    frames = []
    for i in range(count):
        rgb, depth = source()
        dets = [] if rgb is None else detector.detect(rgb, depth)
        frames.append([(d.label, d.confidence, None if depth is None or d.mask is None else median_mask_depth(depth, d.mask)) for d in dets])
        if i + 1 < count:
            sleep(interval_s)
    return frames


def photo_source(images: Sequence[np.ndarray]) -> Callable[[], tuple[np.ndarray, DepthFrame]]:
    """A frame source that hands out `images` one by one, each with an invalid depth frame (photos have no depth)."""
    it = iter(images)

    def source() -> tuple[np.ndarray, DepthFrame]:
        rgb = next(it)
        return rgb, invalid_depth(*rgb.shape[:2])

    return source


def format_summary(rep: dict[str, Any], need_depth: bool) -> str:
    lines = [f"{'class':<20}{'seen':>7}{'with depth':>12}{'best conf':>11}{'depth m':>9}"]
    for label, r in sorted(rep["labels"].items()):
        depth = "-" if r["median_depth_m"] is None else f"{r['median_depth_m']:.2f}"
        with_depth = f"{r['frames_with_depth']:>9}/{rep['frames']:<2}" if need_depth else f"{'-':>12}"
        lines.append(f"{label:<20}{r['frames']:>4}/{rep['frames']:<2}{with_depth}{r['best_conf']:>11.2f}{depth:>9}")
    for label, ok in rep["passed"].items():
        lines.append(f"{'PASS' if ok else 'FAIL'}: {label}" + ("" if ok else " (not seen often enough" + (" with valid depth)" if need_depth else ")")))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="the exported detector (.onnx)")
    ap.add_argument("--expect", default="", help="comma separated classes that must pass")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", action="store_true", help="the RealSense head camera (on the robot)")
    src.add_argument("--images", nargs="+", help="photo files, one frame each")
    ap.add_argument("--frames", type=int, default=5, help="frames to read with --camera")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between frames with --camera")
    ap.add_argument("--min-frames", type=int, default=3)
    ap.add_argument("--conf", type=float, default=0.35, help="detector confidence threshold (the autonomy default is 0.35)")
    a = ap.parse_args(argv)
    expect = [c.strip() for c in a.expect.split(",") if c.strip()]
    camera = None
    try:
        detector = YoloSegDetector(str(Path(a.model).expanduser()), YoloSegConfig(conf=a.conf))
        unknown = [c for c in expect if c not in detector.cfg.class_names]
        if unknown:
            raise ValueError(f"--expect {', '.join(unknown)}: not among the model's classes {', '.join(detector.cfg.class_names)}")
        if a.camera:
            from humanoid_arc_bme.onboard.sensors.realsense import RealSenseSource

            camera = RealSenseSource(Pose((0.0, 0.0, 0.0)))
            frames = grab(camera.latest, detector, a.frames, a.interval)
        else:
            import cv2

            images = []
            for path in a.images:
                bgr = cv2.imread(path)
                if bgr is None:
                    raise ValueError(f"cannot read the image {path}")
                images.append(np.ascontiguousarray(bgr[:, :, ::-1]))
            frames = grab(photo_source(images), detector, len(images), 0.0)
    except (RuntimeError, ValueError, OSError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        if camera is not None:
            camera.close()
    rep = summarise(frames, expect, a.min_frames, need_depth=a.camera)
    print(format_summary(rep, need_depth=a.camera))
    return 0 if all(rep["passed"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
