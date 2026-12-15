"""Test-suite wide collection rules.

tests/export checks the ONNX export tools, which validate every file with onnxruntime (an optional dependency, docs/onboard.md).
Where onnxruntime is not installed the folder is not collected (instead of six import errors) and the run's header says so.
"""

from __future__ import annotations

import importlib.util

HAS_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None
collect_ignore = [] if HAS_ONNXRUNTIME else ["export"]


def pytest_report_header(config):
    if not HAS_ONNXRUNTIME:
        return "tests/export not collected: onnxruntime is not installed (optional; the export tools need it)"
    return None
