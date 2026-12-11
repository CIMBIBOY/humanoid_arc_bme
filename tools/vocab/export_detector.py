#!/usr/bin/env python3
"""Export an open-vocabulary segmentation detector with the lab classes baked in: a fixed-class ONNX, no text encoder on the robot.

    python3 tools/vocab/export_detector.py --out_dir DIR [--vocabulary config/vocabulary.yaml | --classes cup,bottle,can]
        [--weights yoloe-11s-seg.pt] [--opset 17] [--check-image PHOTO.jpg] [--workdir ~/.cache/humanoid_arc/ultralytics]

Adding a lab object means editing one list: config/vocabulary.yaml (one entry per object; see its header). The detector
classes are, in file order and without repeats, each object's `detector_classes`, or the object's label when that list is
empty (an object the stock COCO detector cannot see). The names are free text for the open-vocabulary model ("red mug"
works, "mug" is shorter): whatever is listed here is exactly what the exported model can report. An object that relied on
its label gets a warning with the line to add, because the runtime maps a detector class to an object through
`detector_classes`. `--classes` replaces the file for a quick try (comma separated).

Pipeline: load a YOLOE segmentation checkpoint -> set_classes(names, text embeddings of the names) -> export ONNX at 640
(the loader's input size), static batch 1 -> validate the graph (export_yolo_onnx.validate_yolo_seg_onnx) -> load it with the robot's own loader
(humanoid_arc_bme.onboard.perception.yolo_seg.YoloSegDetector) and run it, so a model the loader cannot decode never leaves
this script. Writes DIR/model.onnx (class names stored in its ONNX metadata, where the loader finds them) and DIR/model.json
(names, sha256, versions, licence note; the same record as scripts/export/export_yolo_onnx.py).

YOLO-World is NOT usable here: it is detection-only (boxes, no mask prototypes), and the robot's pick pipeline needs the mask
(yolo_seg.py decodes output0 = boxes + classes + 32 mask coefficients and output1 = mask prototypes). Use a YOLOE `-seg`
checkpoint; a detection checkpoint is refused by the export ("needs a segmentation model").

Run it on a PC, never on the Jetson: the text encoder (MobileCLIP, about 600 MB, downloaded by ultralytics on the first
run into --workdir) is needed only here. The weights come from the official Ultralytics release URLs on the first run.

LICENCE: VERIFY. Ultralytics code and the YOLOE weights are AGPL-3.0, the same as the yolo11n-seg we run today, unless an
enterprise licence is held; the exported file inherits that (also written to model.json). The team checks licences through
Aether/tools/web_scraper; this script states what the project believes and decides nothing.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "export"))
sys.path.insert(0, str(ROOT))

import export_yolo_onnx as eyo  # noqa: E402

from humanoid_arc_bme.onboard.perception.yolo_seg import YoloSegConfig, YoloSegDetector  # noqa: E402
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame, Intrinsics, Pose  # noqa: E402

DEFAULT_VOCABULARY = ROOT / "config" / "vocabulary.yaml"
DEFAULT_WEIGHTS = "yoloe-11s-seg.pt"
IMGSZ = 640                      # YoloSegConfig.input_size: the robot loader runs 640 only
DEFAULT_WORKDIR = Path.home() / ".cache" / "humanoid_arc" / "ultralytics"


def classes_from_vocabulary(path: str | Path) -> tuple[list[str], list[str]]:
    """(detector classes, labels that fell back to their own name) from a vocabulary file; see the module docstring."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    objects = data.get("objects") if isinstance(data, dict) else None
    if not isinstance(objects, dict) or not objects:
        raise ValueError(f"{path}: expected a non-empty `objects:` mapping")
    names: list[str] = []
    fallback: list[str] = []
    for label, entry in objects.items():
        wanted = (entry or {}).get("detector_classes") or []
        if not wanted:
            fallback.append(str(label))
            wanted = [label]
        names += [str(n).strip() for n in wanted if str(n).strip() not in names]
    return names, fallback


def parse_classes(text: str) -> list[str]:
    """'cup, bottle,can' -> ['cup', 'bottle', 'can'] (no repeats, no blanks)."""
    out: list[str] = []
    for n in (p.strip() for p in text.split(",")):
        if n and n not in out:
            out.append(n)
    return out


@contextlib.contextmanager
def working_dir(path: Path) -> Iterator[None]:
    """ultralytics downloads weights and the text encoder into the current directory; keep them out of the repo."""
    path.mkdir(parents=True, exist_ok=True)
    before = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(before)


def export_open_vocabulary(weights: str, names: Sequence[str], out_dir: Path, imgsz: int, opset: int, workdir: Path) -> dict[str, Any]:
    """Bake `names` into a YOLOE segmentation model and export it; returns export_yolo_onnx's record (model.json)."""
    ultralytics = eyo._import_ultralytics()
    if not hasattr(ultralytics, "YOLOE"):
        raise RuntimeError("this ultralytics has no YOLOE class; upgrade it where you export (pip install -U ultralytics)")
    with working_dir(workdir):
        model = ultralytics.YOLOE(weights)
        model.set_classes(list(names), model.get_text_pe(list(names)))
        source = Path(weights) if Path(weights).is_absolute() else Path.cwd() / weights
        return eyo.export_loaded(model, source, out_dir.resolve(), imgsz, opset)


def invalid_depth(height: int, width: int) -> DepthFrame:
    """A depth frame of the image size with no valid pixel: the detector only needs its resolution for the masks."""
    intr = Intrinsics(fx=600.0, fy=600.0, cx=(width - 1) / 2, cy=(height - 1) / 2, width=width, height=height)
    return DepthFrame(0.0, np.full((height, width), np.nan, np.float32), intr, Pose((0.0, 0.0, 0.0)))


def verify_with_loader(model_path: Path, names: Sequence[str], image: np.ndarray | None = None, imgsz: int = IMGSZ) -> list[tuple[str, float, tuple[int, int, int, int]]]:
    """Open `model_path` with the robot's YoloSegDetector (default config, CPU) and run it; raises if it does not work.

    Checks that the detector found the class names in the file, that a blank frame decodes without error and, when an RGB
    `image` is given, returns its detections as (label, confidence, box)."""
    det = YoloSegDetector(str(model_path), YoloSegConfig(conf=0.25, input_size=imgsz), providers=["CPUExecutionProvider"])
    if det.cfg.class_names != tuple(names):
        raise ValueError(f"loader read class names {det.cfg.class_names}, expected {tuple(names)}")
    rgb = np.full((480, 640, 3), 114, np.uint8) if image is None else image
    dets = det.detect(rgb, invalid_depth(*rgb.shape[:2]))
    if det.last_error is not None:
        raise ValueError(f"the loader could not run the model: {det.last_error}")
    return [(d.label, d.confidence, d.box) for d in dets]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--vocabulary", default=str(DEFAULT_VOCABULARY), help="vocabulary file (default config/vocabulary.yaml)")
    src.add_argument("--classes", help="comma separated class names instead of the vocabulary file")
    ap.add_argument("--out_dir", required=True, help="writes model.onnx and model.json here")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS, help="a YOLOE -seg checkpoint: a file or an official name (downloaded)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--check-image", help="also run the loader on this photo and print the detections")
    ap.add_argument("--workdir", default=str(DEFAULT_WORKDIR), help="where ultralytics keeps downloads")
    a = ap.parse_args(argv)
    try:
        names, fallback = (parse_classes(a.classes), []) if a.classes else classes_from_vocabulary(a.vocabulary)
        if not names:
            raise ValueError("no classes to export")
        for label in fallback:
            print(f"warning: object {label!r} has no detector_classes; exporting the class {label!r}. "
                  f"Add `detector_classes: [{label}]` to its vocabulary entry so the runtime maps the class to the object.")
        print(f"exporting {len(names)} classes: {', '.join(names)}")
        out_dir = Path(a.out_dir)
        info = export_open_vocabulary(a.weights, names, out_dir, IMGSZ, a.opset, Path(a.workdir).expanduser())
        image = None
        if a.check_image:
            import cv2

            bgr = cv2.imread(a.check_image)
            if bgr is None:
                raise ValueError(f"cannot read the image {a.check_image}")
            image = np.ascontiguousarray(bgr[:, :, ::-1])
        dets = verify_with_loader(out_dir / "model.onnx", names, image)
    except (RuntimeError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"wrote {out_dir / 'model.onnx'}: nc {info['nc']}, imgsz {info['imgsz']}, sha256 {info['sha256'][:16]}...; model.json written")
    print("loader check: YoloSegDetector opened the model, read its class names and decoded a frame without error")
    for label, conf, box in dets:
        print(f"  detected {label} {conf:.2f} box {box}")
    print(f"licence: {eyo.LICENCE_NOTE} VERIFY through the team's licence check before release.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
