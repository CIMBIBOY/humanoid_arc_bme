"""Lidar guard in a separate process (robot session decision 2026-11-27): the control process reads only a summary, fail closed."""
from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from humanoid_arc_bme.onboard.nav.guard_process import VERSION, Corridor, GuardClient, GuardPublisher, corridor_distances
from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage
from humanoid_arc_bme.onboard.pipeline.perception.lidar import LidarFrame


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Src:
    def __init__(self, clock, pts):
        self.clock, self.pts, self.f = clock, pts, None

    def latest(self):
        if self.f is None or self.clock() - self.f.stamp > 0.05:
            self.f = LidarFrame(self.clock(), self.pts)
        return self.f


@pytest.fixture
def chan(tmp_path):
    path = str(tmp_path / "g.sock")
    clk = Clock()
    cli = GuardClient(path=path, clock=clk)
    yield path, clk, cli
    cli.close()


FLOOR = np.array([[x, y, 0.0] for x in np.linspace(-3, 3, 31) for y in np.linspace(-3, 3, 31) if 0.8 <= np.hypot(x, y) <= 3.0])


def _wall(x):
    w = np.array([[x, y, z] for y in (-0.1, 0.0, 0.1) for z in (0.5, 0.8)])
    return np.vstack([FLOOR, w])                                             # a plausible scan: the floor is always seen at 0.8-3 m


def test_corridor_distances_match_the_inline_rule():
    rear = np.array([[-2.0, y, z] for y in (-0.1, 0.0, 0.1) for z in (0.5, 0.8)])
    d = corridor_distances(np.vstack([_wall(1.2), rear, [[0.3, 0, 0.5]] * 5]))
    assert d[(1, 0)] == pytest.approx(1.2) and d[(-1, 0)] == pytest.approx(2.0)   # own body (< 0.4 m) and the floor are excluded
    assert corridor_distances(np.zeros((0, 3))) is None                           # HIGH-3: empty = no reading, never clear
    assert corridor_distances(np.array([[1.0, 0.0, 0.5]] * 500)) is None          # no floor seen (covered / tilted): no reading


def test_summary_reaches_the_stage_and_it_caps_as_inline(chan):
    path, clk, cli = chan
    pub = GuardPublisher(Src(clk, _wall(0.8)), path, clock=clk)
    pub.step()
    st = ObstacleStage(distance=cli, a_stop=0.3, d_margin=0.5)
    r = st.apply((0.5, 0.0, 0.0))
    assert r.reason == "capped" and r.cmd[0] == pytest.approx(math.sqrt(2 * 0.3 * 0.3), abs=1e-3)
    assert cli.status()["ok"] and cli.status()["seq"] == 1


def test_fail_closed_missing_stale_garbage_restart_and_stuck(chan):
    path, clk, cli = chan
    st = ObstacleStage(distance=cli)
    assert st.apply((0.2, 0.0, 0.3)).cmd == (0.0, 0.0, 0.0)               # no publisher at all: zero, the turn too
    pub = GuardPublisher(Src(clk, _wall(2.0)), path, clock=clk)
    pub.step()
    assert st.apply((0.2, 0.0, 0.0)).cmd[0] == pytest.approx(0.2)
    clk.t += 0.5                                                            # publisher silent for 0.5 s: stale
    assert st.apply((0.2, 0.0, 0.3)).cmd == (0.0, 0.0, 0.0) and "stale" in cli.status()["why"]
    s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    s.sendto(b"{not json", path)                                           # garbage
    pub.step()
    s.sendto(json.dumps({"v": VERSION, "seq": 99, "stamp": clk.t, "scan_stamp": clk.t, "pid": os.getpid(), "ok": True,
                         "fwd": {"0": -1.0}, "rear": None}).encode(), path)
    assert cli(1) is None and cli.garbage >= 2
    pub.step()                                                              # a good message again (seq 3 > 2 seen? new pid check)
    pub2 = GuardPublisher(Src(clk, _wall(2.0)), path, clock=clk)            # a restarted publisher: seq starts again at 1
    pub2.seq = 0
    pub2.step()
    assert cli(1) is None and "restarted" in cli.status()["why"]
    clk.t += 1.1
    pub2.step()
    assert cli(1) == pytest.approx(2.0)                                    # after the hold: accepted
    # stuck publisher: the same seq again does not refresh the age
    good = pub2.step()
    raw = json.dumps(good).encode()
    clk.t += 0.35
    s.sendto(raw, path)
    assert cli(1) is None
    pub_noscan = GuardPublisher(type("N", (), {"latest": lambda self: None})(), path, clock=clk)
    pub_noscan.seq = pub2.seq + 5
    pub_noscan.step()
    assert cli(1) is None and "no fresh plausible lidar" in cli.status()["why"]
    assert any(e["event"] == "guard_restart" for e in cli.events) and any(e["event"] == "guard_state" for e in cli.events)


def test_separate_process_end_to_end_and_cpu(tmp_path):
    """The real entry point as a subprocess (fake 20k-point scans at 10 Hz, 20 Hz summaries); the client reads it with the real clock.
    Prints the guard process's CPU share for the report."""
    path = str(tmp_path / "g.sock")
    cli = GuardClient(path=path)
    root = Path(__file__).resolve().parents[2]
    p = subprocess.Popen([sys.executable, "-m", "humanoid_arc_bme.onboard.nav.guard_process", "--path", path, "--fake", "--seconds", "4"],
                         cwd=root, env={**os.environ, "PYTHONPATH": str(root)})
    try:
        t_end = time.monotonic() + 20.0
        while time.monotonic() < t_end and cli(1) is None:
            time.sleep(0.05)
        assert cli(1) is not None, cli.status()

        def cpu():
            with open(f"/proc/{p.pid}/stat") as fh:
                f = fh.read().split()
            return (int(f[13]) + int(f[14])) / os.sysconf("SC_CLK_TCK")
        c0, t0 = cpu(), time.monotonic()
        time.sleep(2.0)
        share = (cpu() - c0) / (time.monotonic() - t0)
        assert cli.status()["ok"]
        print(f"guard process steady CPU {100 * share:.0f} % of one core (fake 20k-point scans incl. their generation)")
    finally:
        p.wait(timeout=20)
        cli.close()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.5:
        time.sleep(0.05)
    assert cli.last is not None


def test_empty_scan_from_a_live_publisher_is_no_reading(chan):
    path, clk, cli = chan
    pub = GuardPublisher(Src(clk, np.zeros((0, 3))), path, clock=clk)
    m = pub.step()
    assert m["ok"] is False and cli(1) is None and ObstacleStage(distance=cli).apply((0.3, 0.0, 0.0)).cmd == (0.0, 0.0, 0.0)


def test_diagonal_travel_uses_the_turned_corridor(chan):
    path, clk, cli = chan
    side = np.array([[0.45, 0.45, z] for z in (0.4, 0.6, 0.8)] * 2)       # obstacle at 45 deg left, outside the straight corridor
    pub = GuardPublisher(Src(clk, np.vstack([FLOOR, side])), path, clock=clk)
    pub.step()
    assert cli(1, 0.0) == math.inf and cli(1, math.radians(45)) == pytest.approx(math.hypot(0.45, 0.45), abs=0.01)
    st = ObstacleStage(distance=cli, a_stop=0.3, d_margin=0.5, memory_s=0.0)
    assert st.apply((0.3, 0.0, 0.0)).cmd[0] == pytest.approx(0.3)            # straight: clear
    r = st.apply((0.25, 0.25, 0.0))                                           # diagonal toward it: capped
    assert r.reason == "capped" and math.hypot(r.cmd[0], r.cmd[1]) < math.hypot(0.25, 0.25)


def test_old_scan_in_a_fresh_message_fails_closed(chan):
    path, clk, cli = chan
    pub = GuardPublisher(Src(clk, _wall(2.0)), path, clock=clk, scan_max_age_s=10.0)
    pub.step()
    clk.t += 0.4                                                              # the publisher keeps sending, the scan is 0.4 s old
    pub.lidar.f = pub.lidar.f                                                 # (same frame object: not recomputed)
    pub.lidar.latest = lambda f=pub.lidar.f: f
    pub.step()
    assert cli(1) is None and "scan too old" in cli.status()["why"]


def test_socket_is_private(chan):
    path, clk, cli = chan
    assert oct(os.stat(path).st_mode & 0o777) == "0o600"


def test_a_corridor_whose_sector_shows_no_floor_is_no_reading(chan):
    """P4 MEDIUM-C: something over the front half of the lidar: the rear floor alone made the scan plausible and the front read clear."""
    path, clk, cli = chan
    rear_floor = FLOOR[FLOOR[:, 0] < -0.3]
    pub = GuardPublisher(Src(clk, rear_floor), path, clock=clk)
    pub.step()
    assert cli(1) is None and cli(-1) == math.inf
    assert ObstacleStage(distance=cli, memory_s=0.0).apply((0.3, 0.0, 0.0)).cmd == (0.0, 0.0, 0.0)


def test_status_shows_the_nearest_reading_its_point_and_side_for_a_self_hit(chan):
    """Monday step 1: 'guard clear with nothing ahead'. A hand return beside the path must be visible as such in the status."""
    path, clk, cli = chan
    hand = np.array([[0.45, -0.22, z] for z in (0.65, 0.7, 0.75, 0.8)])           # right hand, just beyond min_range
    pub = GuardPublisher(Src(clk, np.vstack([FLOOR, hand])), path=path, clock=clk)
    pub.step()
    assert cli(1) == pytest.approx(0.45)
    st = cli.peek()
    assert st["nearest"]["distance"] == pytest.approx(0.45) and st["near_side"] == "right" and st["near_point"][2] == pytest.approx(0.7, abs=0.06)
    from humanoid_arc_bme.onboard.nav.self_bands import HAND_BANDS
    pub2 = GuardPublisher(Src(clk, np.vstack([FLOOR, hand])), path=path, corridor=Corridor(self_bands=HAND_BANDS), clock=clk)
    pub2.seq = pub.seq
    pub2.step()
    assert cli(1) == math.inf and cli.peek()["self_masked"] == 4                 # with the (opt-in) hand band: masked, and counted
