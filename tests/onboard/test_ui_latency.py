"""Keyboard responsiveness of the operator web UI: static checks of app.js (no browser) + the request->planner latency on a fake stack."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "humanoid_arc_bme" / "ui" / "static"            # the shared operator page
sys.path.insert(0, str(Path(__file__).parent))

JS = (STATIC / "app.js").read_text()
HTML = (STATIC / "index.html").read_text()


def const_ms(name):
    m = re.search(rf"\b{name}\s*=\s*(\d+)", JS)
    assert m, name
    return int(m.group(1))


@pytest.mark.skip(reason="static checks of the glass UI (app.js of branch fetch-ui-glass); the shipped UI is the robot team's friday-demo page")
def test_drive_and_heartbeat_are_separate_timers_at_the_right_rates():
    assert re.search(r"setInterval\(\s*heartbeatTick\s*,\s*HB_MS\s*\)", JS)
    assert re.search(r"\},\s*DRIVE_MS\s*\)", JS)                     # drive timer closes with DRIVE_MS
    assert const_ms("HB_MS") == 100                                  # heartbeat 10 Hz
    assert 33 <= const_ms("DRIVE_MS") <= 50                          # 20-30 Hz drive timer
    assert "heartbeatTick" in JS and "beat(\"hb\"" in JS and "beat(\"drive\"" in JS


@pytest.mark.skip(reason="static checks of the glass UI (app.js of branch fetch-ui-glass); the shipped UI is the robot team's friday-demo page")
def test_heartbeat_never_waits_for_the_drive_path():
    # one request-in-flight slot per path; a tick finding its own slot busy drops, it never awaits the other path
    assert re.search(r"slots\s*=\s*\{\s*drive:.*hb:", JS, re.S)
    body = JS[JS.index("async function beat("):JS.index("function kick()")]
    assert "slots[kind]" in body and "lat.dropped++" in body and ".abort()" in body
    assert "await slots" not in JS and "await beat(" not in JS
    assert "keepalive: true" in body                                  # drive/heartbeat posts use fetch keepalive
    assert "keepalive" in JS[JS.index("async function api("):JS.index("backend detection")]


@pytest.mark.skip(reason="static checks of the glass UI (app.js of branch fetch-ui-glass); the shipped UI is the robot team's friday-demo page")
def test_key_state_comes_from_keydown_keyup_and_ignores_os_repeat():
    kd = JS[JS.index('document.addEventListener("keydown"'):JS.index('document.addEventListener("keyup"')]
    assert "e.repeat" in kd and "keys.add(" in kd and "kick()" in kd
    assert re.search(r'document\.addEventListener\("keyup",.*keys\.delete\(.*kick\(\)', JS)   # release sends a zero at once
    assert "ArrowUp".lower() in JS and "arrowup" in JS


@pytest.mark.skip(reason="static checks of the glass UI (app.js of branch fetch-ui-glass); the shipped UI is the robot team's friday-demo page")
def test_release_and_focus_loss_stop_the_robot():
    assert re.search(r'window\.addEventListener\("blur",\s*dropInputs\)', JS)
    assert re.search(r'document\.addEventListener\("visibilitychange",\s*dropInputs\)', JS)
    assert re.search(r'window\.addEventListener\("pagehide",\s*dropInputs\)', JS)
    assert 'document.addEventListener("focusin"' in JS                 # focus moving into a text box drops held keys
    drop = JS[JS.index("const dropInputs"):JS.index('window.addEventListener("blur"')]
    assert "keys.clear()" in drop and "kick()" in drop
    kick = JS[JS.index("function kick()"):JS.index("setInterval(() => {\n    const held")]
    assert 'beat("drive", true)' in kick and "tail = 2" in kick       # urgent send + follow-up zero frames
    assert "e.metaKey" in JS                                           # Cmd+key swallows keyup: treated as release


@pytest.mark.skip(reason="static checks of the glass UI (app.js of branch fetch-ui-glass); the shipped UI is the robot team's friday-demo page")
def test_latency_is_shown_in_the_ui():
    for i in ("rttTxt", "cmdAgeTxt"):
        assert f'id="{i}"' in HTML and f'"{i}"' in JS
    assert "lat.rtt" in JS and "lat.accepted" in JS


@pytest.mark.skip(reason="static checks of the glass UI (app.js of branch fetch-ui-glass); the shipped UI is the robot team's friday-demo page")
def test_request_rate_stays_under_the_server_rate_limit():
    # server RATE_PER_S = 40 req/s per IP: drive + status polling + camera + logs must fit with margin
    from humanoid_arc_bme.onboard.runtime.web.server import RATE_PER_S
    drive_hz = 1000 / const_ms("DRIVE_MS")
    other = 4 + 2 + 0.2           # /api/status 250 ms, camera 500 ms, logs 5 s
    assert drive_hz + other <= RATE_PER_S * 0.85


@pytest.fixture(scope="module")
def measured():
    pytest.importorskip("zmq")
    pytest.importorskip("yaml")
    pytest.importorskip("fastapi")
    import ui_latency_probe as p
    return p, p.measure(trials=4)


def test_server_chain_latency_on_fake_stack(measured):
    p, res = measured
    assert res["http_roundtrip_ms"]["median"] < 20                    # loopback HTTP is not the bottleneck
    s, r = res["request_to_first_moving_msg_ms"], res["release_request_to_first_idle_msg_ms"]
    assert s["n"] >= 3 and r["n"] >= 3
    # accel ramp to move_eps + control tick + 20 Hz sender: bounded by the model's worst case plus scheduling slack
    m = p.model_ramp(res["accel_vx"], res["stop_factor"], res["vx_cmd"])
    assert s["max"] <= m["start_max_ms"] + 60, (s, m)
    assert r["max"] <= m["stop_max_ms"] + 60, (r, m)


def test_model_shows_what_the_requested_server_changes_buy():
    pytest.importorskip("yaml")
    import ui_latency_probe as p
    cur = p.model_ramp(0.5, 3.0, 0.2)
    fast = p.model_ramp(1.5, 3.0, 0.2, brake_on_release=True)
    assert fast["start_mean_ms"] < cur["start_mean_ms"] and fast["stop_mean_ms"] < cur["stop_mean_ms"]
    assert fast["ramp_down_ms"] == 0.0
