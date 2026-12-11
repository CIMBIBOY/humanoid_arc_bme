"""check_detector: the 3-of-5 rule on synthetic detections, the frame loop with a fake detector, and the CLI on photos."""

from __future__ import annotations

import types

import numpy as np
import pytest

import check_detector as cd
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame, Intrinsics, Pose


def frame(*dets):
    return list(dets)


def test_seen_in_three_of_five_frames_passes():
    frames = [frame(("cup", 0.8, 0.6)), frame(), frame(("cup", 0.5, None), ("can", 0.4, 0.7)), frame(("cup", 0.9, 0.62)), frame()]
    rep = cd.summarise(frames, ["cup", "can", "box"], min_frames=3, need_depth=False)
    assert rep["frames"] == 5 and rep["labels"]["cup"] == {"frames": 3, "frames_with_depth": 2, "best_conf": 0.9, "median_depth_m": 0.61}
    assert rep["passed"] == {"cup": True, "can": False, "box": False}


def test_with_the_camera_the_depth_must_be_valid_in_enough_frames():
    frames = [frame(("cup", 0.8, 0.6)), frame(("cup", 0.7, None)), frame(("cup", 0.9, 0.62)), frame(("cup", 0.9, None)), frame()]
    assert cd.summarise(frames, ["cup"], 3, need_depth=False)["passed"] == {"cup": True}
    assert cd.summarise(frames, ["cup"], 3, need_depth=True)["passed"] == {"cup": False}


def test_two_detections_of_one_class_in_a_frame_count_as_one_frame():
    rep = cd.summarise([frame(("cup", 0.8, 0.6), ("cup", 0.6, 0.9))], ["cup"], 1, need_depth=True)
    assert rep["labels"]["cup"]["frames"] == 1 and rep["labels"]["cup"]["best_conf"] == 0.8


def depth_frame(h=4, w=4, value=0.5):
    return DepthFrame(0.0, np.full((h, w), value, np.float32), Intrinsics(10.0, 10.0, 1.5, 1.5, w, h), Pose((0.0, 0.0, 0.0)))


def test_median_depth_ignores_invalid_pixels():
    depth = depth_frame()
    depth.depth[0, :] = np.nan
    mask = np.zeros((4, 4), bool)
    mask[:2, :] = True
    assert cd.median_mask_depth(depth, mask) == pytest.approx(0.5)
    assert cd.median_mask_depth(depth, np.zeros((4, 4), bool)) is None


def test_grab_counts_a_missing_frame_as_empty_and_sleeps_between_frames():
    mask = np.ones((4, 4), bool)
    det = types.SimpleNamespace(detect=lambda rgb, depth: [types.SimpleNamespace(label="cup", confidence=0.8, mask=mask)])
    sources = iter([(np.zeros((4, 4, 3), np.uint8), depth_frame()), (None, None), (np.zeros((4, 4, 3), np.uint8), depth_frame(value=0.7))])
    naps = []
    frames = cd.grab(lambda: next(sources), det, 3, 0.5, sleep=naps.append)
    assert frames == [[("cup", 0.8, 0.5)], [], [("cup", 0.8, pytest.approx(0.7))]] and naps == [0.5, 0.5]


def test_cli_on_photos_with_a_stub_model(tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    cv2 = pytest.importorskip("cv2")
    from tests.onboard.test_perception_yolo_seg import write_stub_model

    model = write_stub_model(tmp_path, "{0: 'a', 1: 'b', 2: 'c'}")   # always sees 'b' at the centre with 0.9
    photo = tmp_path / "p.png"
    cv2.imwrite(str(photo), np.zeros((480, 640, 3), np.uint8))
    assert cd.main(["--model", str(model), "--expect", "b", "--images", *[str(photo)] * 3]) == 0
    assert "PASS: b" in capsys.readouterr().out
    assert cd.main(["--model", str(model), "--expect", "b", "--images", str(photo), str(photo)]) == 1   # 2 of 2 < 3
    assert "FAIL: b" in capsys.readouterr().out
    assert cd.main(["--model", str(model), "--expect", "zzz", "--images", str(photo)]) == 2
    assert "not among the model's classes" in capsys.readouterr().err
