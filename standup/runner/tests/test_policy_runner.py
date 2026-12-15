"""policy_runner.py: the restored ONNX controller path (the shipped getup_runner.py stays policy-free). No robot, no simulator."""
import json

import pytest
import yaml

import getup_runner as g
import policy_runner as pr
from getup_helpers import LAYOUT_FILE


def _dict(**extra):
    d = yaml.safe_load(open(LAYOUT_FILE))
    d.update(extra)
    return d


def test_shipped_loader_still_refuses_policy_keys():
    with pytest.raises(g.LayoutError):
        g.layout_from_dict(_dict(policy="p.onnx"))


def test_policy_layout_keys(tmp_path):
    lay = pr.layout_from_dict(_dict(policy="p.onnx", onnx_input="obs", policy_sha256="AB" * 32), tmp_path)
    assert lay.policy_path == tmp_path / "p.onnx" and lay.onnx_input == "obs" and lay.policy_sha256 == ("ab" * 32)
    assert lay.control_hz == g.layout_from_dict(_dict()).control_hz


def test_policy_refusal_needs_clearance_and_pin(tmp_path):
    onnx = tmp_path / "p.onnx"
    onnx.write_bytes(b"not a real model")
    lay = pr.layout_from_dict(_dict(policy="p.onnx"), tmp_path)
    assert "not cleared" in pr.policy_refusal(lay)                       # no meta file: provisional
    (tmp_path / "p_meta.json").write_text(json.dumps({"status": "cleared"}))
    assert "policy_sha256" in pr.policy_refusal(lay)                      # no pin in the layout
    lay.policy_sha256 = "0" * 64
    assert "not the one the layout pins" in pr.policy_refusal(lay)
    lay.policy_sha256 = pr.policy_clearance(onnx)["sha256"]
    assert pr.policy_refusal(lay) is None


def test_main_restores_the_shipped_loader():
    saved = g.load_layout
    with pytest.raises(SystemExit):
        pr.main(["--help"])
    assert g.load_layout is saved
