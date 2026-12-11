"""export_detector: the class list from the vocabulary file, the export flow against a stub YOLOE, the loader check."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import backends
import export_detector as ed

HAS_ULTRALYTICS = importlib.util.find_spec("ultralytics") is not None
VOCABULARY = """
colors: [red, blue]
objects:
  cup:    {aliases: [cup, mug], detector_classes: [cup, mug], shape: cylinder, radius_m: 0.04, height_m: 0.10}
  bottle: {aliases: [bottle], detector_classes: [bottle], shape: cylinder, radius_m: 0.033, height_m: 0.20}
  can:    {aliases: [can], detector_classes: [], shape: cylinder, radius_m: 0.033, height_m: 0.12}
  tin:    {aliases: [tin], detector_classes: [cup], shape: cylinder, radius_m: 0.033, height_m: 0.12}
"""


def write_vocabulary(tmp_path, text=VOCABULARY) -> Path:
    path = tmp_path / "vocabulary.yaml"
    path.write_text(text)
    return path


def test_classes_come_from_detector_classes_in_file_order_without_repeats(tmp_path):
    names, fallback = ed.classes_from_vocabulary(write_vocabulary(tmp_path))
    assert names == ["cup", "mug", "bottle", "can"]
    assert fallback == ["can"]


@pytest.mark.parametrize("text", ["", "objects: {}", "colors: [red]", "- just\n- a list"])
def test_a_vocabulary_without_objects_is_refused(tmp_path, text):
    with pytest.raises(ValueError, match="objects"):
        ed.classes_from_vocabulary(write_vocabulary(tmp_path, text))


def test_parse_classes():
    assert ed.parse_classes("cup, bottle,,cup , red mug") == ["cup", "bottle", "red mug"]


def make_stub_ultralytics(monkeypatch, yolo_onnx, calls, task="segment"):
    """A stand-in `ultralytics` with YOLOE: set_classes renames the classes, export writes a YOLO-seg-shaped ONNX that
    carries them as ONNX metadata, as the real export does."""

    class FakeYOLOE:
        def __init__(self, weights):
            self.task, self.names = task, {0: "person"}
            calls["weights"] = weights

        def get_text_pe(self, names):
            calls["text_pe"] = list(names)
            return "embeddings"

        def set_classes(self, names, embeddings):
            calls["set_classes"] = (list(names), embeddings)
            self.names = dict(enumerate(names))

        def export(self, format, imgsz, opset, simplify, dynamic, half):
            import onnx

            path = yolo_onnx(Path.cwd() / "export.onnx", imgsz=imgsz, nc=len(self.names))
            model = onnx.load(str(path))
            entry = model.metadata_props.add()
            entry.key, entry.value = "names", str(self.names)
            onnx.save(model, str(path))
            return str(path)

    stub = types.ModuleType("ultralytics")
    stub.YOLOE, stub.__version__ = FakeYOLOE, "0.0-stub"
    monkeypatch.setitem(sys.modules, "ultralytics", stub)


def test_export_bakes_the_classes_in_and_the_loader_reads_them_back(tmp_path, monkeypatch, yolo_onnx):
    calls: dict = {}
    make_stub_ultralytics(monkeypatch, yolo_onnx, calls)
    names = ["cup", "can", "red mug"]
    work, out = tmp_path / "work", tmp_path / "out"
    (work).mkdir()
    (work / "yoloe-11s-seg.pt").write_bytes(b"stub weights")
    cwd = Path.cwd()
    info = ed.export_open_vocabulary("yoloe-11s-seg.pt", names, out, 64, 17, work)
    assert Path.cwd() == cwd                                   # the working directory is restored
    assert calls["set_classes"] == (names, "embeddings") and calls["text_pe"] == names
    assert info["names"] == names and info["nc"] == 3 and info["imgsz"] == 64
    meta = json.loads((out / "model.json").read_text())
    assert meta["sha256"] == backends.sha256(out / "model.onnx") and "AGPL-3.0" in meta["licence_note"]
    assert meta["source_weights_sha256"] == backends.sha256(work / "yoloe-11s-seg.pt")
    assert ed.verify_with_loader(out / "model.onnx", names, imgsz=64) == []   # the grey frame shows nothing, and decodes without error


def test_a_detection_only_model_such_as_yolo_world_is_refused(tmp_path, monkeypatch, yolo_onnx):
    make_stub_ultralytics(monkeypatch, yolo_onnx, {}, task="detect")
    work = tmp_path / "work"
    work.mkdir()
    (work / "yolov8s-world.pt").write_bytes(b"stub weights")
    with pytest.raises(ValueError, match="segmentation"):
        ed.export_open_vocabulary("yolov8s-world.pt", ["cup"], tmp_path / "out", 64, 17, work)


def test_the_loader_check_refuses_other_class_names(tmp_path, monkeypatch, yolo_onnx):
    make_stub_ultralytics(monkeypatch, yolo_onnx, {})
    work = tmp_path / "work"
    work.mkdir()
    (work / "w.pt").write_bytes(b"stub weights")
    ed.export_open_vocabulary("w.pt", ["cup", "can"], tmp_path / "out", 64, 17, work)
    with pytest.raises(ValueError, match="class names"):
        ed.verify_with_loader(tmp_path / "out" / "model.onnx", ["cup", "box"], imgsz=64)


def test_the_loader_check_reports_detections_on_an_image(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    from tests.onboard.test_perception_yolo_seg import write_stub_model  # noqa: PLC0415 - the 3-class stub that detects 'b' at the centre

    model = write_stub_model(tmp_path, "{0: 'a', 1: 'b', 2: 'c'}")
    got = ed.verify_with_loader(model, ["a", "b", "c"], np.zeros((480, 640, 3), np.uint8))
    assert [g[0] for g in got] == ["b"] and got[0][1] == pytest.approx(0.9, abs=1e-6)


@pytest.mark.skipif(HAS_ULTRALYTICS, reason="ultralytics is installed in this Python")
def test_cli_without_ultralytics_exits_with_a_clear_message(tmp_path):
    proc = subprocess.run([sys.executable, str(Path(ed.__file__)), "--classes", "cup,can", "--out_dir", str(tmp_path / "out"),
                           "--workdir", str(tmp_path / "work")], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 2 and "ultralytics is not installed" in proc.stderr
