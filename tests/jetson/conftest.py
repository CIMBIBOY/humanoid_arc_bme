"""Fixtures for the Jetson tool tests: tiny ONNX graphs with the input signatures of the real models.

Nothing here needs a robot, a GPU or ultralytics. Files are written only under pytest's tmp_path.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for sub in ("scripts/jetson", "deploy/scripts"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))


def _save(graph_nodes, inputs, outputs, path: Path) -> Path:
    from onnx import checker, helper, save

    model = helper.make_model(helper.make_graph(graph_nodes, "g", inputs, outputs),
                              opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    checker.check_model(model)
    save(model, str(path))
    return path


@pytest.fixture
def image_model(tmp_path):
    """A float [1, 3, 640, 640] -> [1, 3] graph (the YOLO input shape, mean over the pixels)."""
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    node = helper.make_node("ReduceMean", ["images"], ["out"], axes=[2, 3], keepdims=0)
    return _save([node], [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
                 [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3])], tmp_path / "image.onnx")


@pytest.fixture
def text_model(tmp_path):
    """int64 input_ids and attention_mask [1, seq] -> [1, 1] (a sentence-embedder signature, sum of the masked ids)."""
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    nodes = [helper.make_node("Mul", ["input_ids", "attention_mask"], ["m"]),
             helper.make_node("Cast", ["m"], ["f"], to=TensorProto.FLOAT),
             helper.make_node("ReduceSum", ["f"], ["out"], keepdims=1)]
    ins = [helper.make_tensor_value_info(n, TensorProto.INT64, [1, "seq"]) for n in ("input_ids", "attention_mask")]
    return _save(nodes, ins, [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1])], tmp_path / "model.onnx")
