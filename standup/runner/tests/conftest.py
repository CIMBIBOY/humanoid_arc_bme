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


@pytest.fixture(autouse=True)
def _only_this_tests_deploys(monkeypatch):
    """A test sees only the deploy processes it started itself (its children), never a real SONIC deploy that happens to run on this
    host (an Isaac session, the robot's own deploy): sonic_start.deploy_pids() on the live /proc is narrowed to this process's
    descendants. Scans of a fake proc folder (the scan's own tests) are untouched."""
    import os

    import sonic_start as ss
    real = ss.deploy_pids

    def own_children_only(proc="/proc"):
        pids = real(proc)
        if proc != "/proc":
            return pids
        me = os.getpid()
        return [p for p in pids if me in ss._ancestors(p, proc)]

    monkeypatch.setattr(ss, "deploy_pids", own_children_only)
