"""onnx_bench: statistics, synthetic inputs, the background load, and the whole flow on tiny graphs (CPU provider only)."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import sys

import pytest

import onnx_bench as ob


def fake_input(name, type_, shape):
    return SimpleNamespace(name=name, type=type_, shape=shape)


def test_latency_stats_percentiles():
    s = ob.latency_stats(list(range(1, 101)))
    assert s == {"n": 100, "p50_ms": 50.5, "p90_ms": 90.1, "p99_ms": 99.01, "max_ms": 100.0, "mean_ms": 50.5}


@pytest.mark.parametrize(("spec", "name"), [
    ("/m/yolo11n-seg.onnx", "yolo11n-seg"), ("/g1_models/minilm/model.onnx", "minilm"), ("x=/a/b.onnx", "x"),
])
def test_model_name(spec, name):
    assert ob.model_name(spec)[0] == name


def test_make_feed_image_and_tokens():
    feed = ob.make_feed([fake_input("images", "tensor(float)", [1, 3, 640, 640])], tokens=24)
    x = feed["images"]
    assert x.shape == (1, 3, 640, 640) and x.dtype == np.float32 and 0.0 <= x.min() and x.max() < 1.0
    text = [fake_input("input_ids", "tensor(int64)", ["batch", "seq"]), fake_input("attention_mask", "tensor(int64)", ["batch", "seq"]),
            fake_input("token_type_ids", "tensor(int64)", [1, "seq"])]
    feed = ob.make_feed(text, tokens=24)
    assert feed["input_ids"].shape == (1, 24) and feed["input_ids"].dtype == np.int64
    assert feed["input_ids"][0, 0] == ob.CLS_ID and feed["input_ids"][0, -1] == ob.SEP_ID
    assert feed["attention_mask"].min() == 1 and feed["token_type_ids"].max() == 0


def test_make_feed_refuses_an_unknown_input():
    with pytest.raises(ValueError, match="no synthetic input"):
        ob.make_feed([fake_input("x", "tensor(string)", [1])], tokens=8)


def test_memory_readers_are_positive_numbers_or_none():
    for v in (ob.rss_mb(), ob.mem_available_mb()):
        assert v is None or v > 0


def test_background_load_is_rate_capped_and_skips_overrunning_slots():
    class Slow:
        def run(self, _outputs, _feed):
            time.sleep(0.05)

    with ob.BackgroundLoad(Slow(), {}, hz=100.0) as fast_slots:  # 10 ms slots, 50 ms calls: every call overruns
        time.sleep(0.4)
    rep = fast_slots.report()
    assert 4 <= rep["n"] <= 9 and rep["skipped_slots"] >= rep["n"] - 1 and rep["p50_ms"] >= 50.0
    with ob.BackgroundLoad(Slow(), {}, hz=5.0) as capped:  # 200 ms slots: no overrun
        time.sleep(0.5)
    assert 2 <= capped.report()["n"] <= 4 and capped.report()["skipped_slots"] == 0


def run_main(args, capsys):
    code = ob.main([*args, "--warmup", "2", "--runs", "8", "--providers", "cpu"])
    return code, capsys.readouterr().out


def test_bench_alone_and_with_background(image_model, text_model, tmp_path, capsys):
    out = tmp_path / "bench.json"
    code, text = run_main([str(image_model), f"text={text_model}", "--background", str(image_model), "--background-hz", "20",
                           "--rate-hz", "50", "--out", str(out)], capsys)
    assert code == 0
    rep = json.loads(out.read_text())
    assert rep["providers"]["cpu"] is True and set(rep["providers"]) == {"tensorrt", "cuda", "cpu"}
    rows = {(r["model"], r["mode"].split(" at")[0]): r for r in rep["results"]}
    assert set(rows) == {("image", "alone"), ("text", "alone"), ("text", "with image")}
    for r in rows.values():
        assert r["n"] == 8 and 0 <= r["p50_ms"] <= r["p90_ms"] <= r["p99_ms"] <= r["max_ms"]
        assert r["provider"] == "cpu" and r["threads"] == 2 and r["open_s"] >= 0 and r["first_run_s"] >= 0
    assert rows[("text", "with image")]["background"]["n"] >= 1
    assert "background:" in text and "p99" in text and rep["host"]["platform"]


def test_absent_providers_and_models_are_reported_not_fatal(image_model, tmp_path, capsys):
    missing = tmp_path / "nope.onnx"
    code = ob.main([str(image_model), str(missing), "--warmup", "1", "--runs", "3", "--providers", "tensorrt,cpu"])
    out = capsys.readouterr().out
    assert code == 0
    assert "nope" in out and "not found" in out
    if not ob.available_providers()["tensorrt"]:
        assert "provider tensorrt: not in this onnxruntime build" in out


def test_exit_1_when_nothing_could_be_measured(tmp_path, capsys):
    pytest.importorskip("onnxruntime")                    # without it the bench stops before any model (exit 2, next test)
    assert ob.main([str(tmp_path / "nope.onnx"), "--providers", "cpu"]) == 1
    assert "not found" in capsys.readouterr().out


def test_exit_2_without_onnxruntime(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)   # import onnxruntime -> ImportError
    assert ob.main([str(tmp_path / "nope.onnx"), "--providers", "cpu"]) == 2
    assert "onnxruntime is not installed" in capsys.readouterr().err


def test_bad_arguments_exit_2(image_model):
    with pytest.raises(SystemExit) as e:
        ob.main([str(image_model), "--background", "nothing"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        ob.main([str(image_model), "--providers", "npu"])
    assert e.value.code == 2
