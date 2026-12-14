"""pytest fixtures of the get-up engine tests; the helpers live in getup_helpers.py."""
import pytest

import getup_helpers as H  # noqa: F401  (puts standup/runner on sys.path)
import getup_runner as g


@pytest.fixture
def lay():
    return g.load_layout(H.LAYOUT_FILE)


@pytest.fixture(autouse=True)
def _scripted_runner_without_reposition(monkeypatch):
    """The older scripted-runner tests start the plan straight after the ramp (the plan clock they assume). The REPOSITION phase has
    its own tests (test_reposition.py), which pass reposition="on" explicitly."""
    try:
        import getup_scripted as gs
    except Exception:  # noqa: BLE001
        return
    monkeypatch.setattr(gs.ScriptedRunner, "reposition_default", "off")
