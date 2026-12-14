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


def body_of(src, head, until):
    i = src.index(head)
    return src[i:src.index(until, i + len(head))]


MAP = (STATIC / "map2d.js").read_text()


def test_robot_heartbeat_is_10hz_visible_only_and_never_waits_for_one_slow_answer():
    start = body_of(JS, "async function startRobot()", "\n}\n")
    assert "setInterval(beatRobot, 100)" in start                       # 10 Hz deadman
    beat = body_of(JS, "async function beatRobot()", "\n}\n")
    assert "hbInFlight >= 3" in beat                                    # up to 3 in flight: one slow request leaves no gap
    assert 'document.visibilityState !== "visible"' in beat             # a hidden tab stops beating (the robot disarms by itself)
    assert re.search(r'api\("/api/heartbeat", body, (\d+)\)', beat) and int(re.search(r'body, (\d+)\)', beat).group(1)) <= 600
    assert "body.seq = ++hbSeq" in beat                                 # the server drops a reordered older frame


def test_sim_heartbeat_is_clocked_by_a_worker_at_10hz():
    assert "setInterval(() => postMessage(0), 100)" in (STATIC / "hbworker.js").read_text()
    start = body_of(JS, "function startSim()", "\n}\n")
    assert 'new Worker("hbworker.js")' in start and "setInterval(beatSim, 100)" in start      # fallback when no worker
    assert "busy >= 2" in body_of(JS, "async function beatSim()", "\n}\n")


def test_stop_keys_work_except_in_a_text_box_and_drive_keys_come_from_keydown_keyup():
    kd = body_of(JS, 'document.addEventListener("keydown"', "\n});")
    assert 'e.key === "Escape" || (!typing && (e.code === "Space" || e.key === "r" || e.key === "R"))' in kd and "stop()" in kd
    typing = body_of(JS, "const isTyping", "\n};")
    assert '"SELECT"' not in typing and '"TEXTAREA"' in typing           # a focused select is not typing: Space / R still stop
    assert re.search(r'document\.addEventListener\("change", \(e\) => \{ if \(e\.target\.tagName === "SELECT"\) e\.target\.blur\(\)', JS)
    assert "keys.add(k)" in kd
    assert 'document.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()))' in JS


def test_release_and_focus_loss_drop_every_held_input():
    for ev in ('window.addEventListener("blur", releaseAll)', 'window.addEventListener("pagehide", releaseAll)'):
        assert ev in JS
    assert 'document.addEventListener("visibilitychange", () => { if (document.hidden) releaseAll(); })' in JS
    rel = body_of(JS, "function releaseAll()", "\n}\n")
    for held in ("keys.clear()", "pad = null", "padKey = null", "holdBtn = false"):
        assert held in rel


def test_robot_page_request_rate_stays_under_the_server_rate_limit():
    from humanoid_arc_bme.onboard.runtime.web.server import RATE_PER_S
    src = body_of(JS, "async function startRobot()", "\n}\n") + body_of(JS, "async function boot()", "\n}\n") + MAP
    timers = re.findall(r"setInterval\((?:single\()?(\w+)\)?, (\d+)\)", src)
    assert {"beatRobot", "pollStatus", "pullCameras", "pollBehaviour", "pollMap"} <= {n for n, _ in timers}
    cameras = 4                                                         # pullCameras: the PiP + every robot camera on the See tab
    hz = sum(1000 / int(ms) * (cameras if name == "pullCameras" else 1) for name, ms in timers if name != "updateWarn")
    assert hz <= RATE_PER_S * 0.85, hz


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
