"""Review P6 (2026-11-28): HIGH-1 id-less facing file, HIGH-3 two deploys, MEDIUM-1 clear_memory while moving, MEDIUM-3 young deploy after
--deploy-restarted, MEDIUM-4 self box in approach mode, LOW-3 identity off, LOW-1 stopdist table, LOW-5 seq-dropped in status;
plus the runtime feeding the stage the MEASURED yaw (HIGH-2)."""
from __future__ import annotations

import json
import math
import os

import pytest

from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage, configure
from humanoid_arc_bme.onboard.runtime import groot_controller as G
from tests.onboard.test_facing_reference import _ctl, _state
from tests.onboard.test_operator_runtime import arm, make, release_once, run

DEP = (4242, 99)


# ------------------------------------------------------------------------------------------------------------------- HIGH-1
@pytest.mark.parametrize("content", [{"yaw0": 0.3}, {"yaw0": 0.3, "deploy": None}])
def test_high1_a_facing_file_without_a_deploy_identity_is_an_unknown_reference(tmp_path, content):
    p = tmp_path / "f.json"
    p.write_text(json.dumps(content))
    c = _ctl(G.FakeTransport(), facing_state_path=str(p), deploy_identity=lambda: DEP)
    ok, why = c.ready()
    assert not ok and "restart the SONIC deploy" in why and "deploy identity" in why
    with pytest.raises(RuntimeError):
        c.on_arm(0.0, _state(0.0))
    c2 = _ctl(G.FakeTransport(), facing_state_path=str(p), deploy_identity=None)   # identity off (bench): the old behaviour
    assert c2.ready()[0]


def test_high1_flag_with_the_same_deploy_and_no_identity_on_record_is_refused_by_the_age_check(tmp_path):
    p = tmp_path / "f.json"
    p.write_text(json.dumps({"yaw0": 0.3, "deploy": None, "wall": 1000.0}))
    c = _ctl(G.FakeTransport(), facing_state_path=str(p), deploy_identity=lambda: DEP,
             deploy_age=lambda ident: (3600.0, 500.0))                     # the SAME deploy, running for an hour, started before the file
    c.confirm_deploy_restarted()
    with pytest.raises(RuntimeError, match="not restarted"):
        c.on_arm(0.0, _state(0.0))


# ------------------------------------------------------------------------------------------------------------------- HIGH-3
def _mkproc(root, pid, argv, start):
    d = root / str(pid)
    d.mkdir(parents=True)
    (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    (d / "stat").write_text(f"{pid} (x) S " + " ".join(["0"] * 18) + f" {start} 0 0\n")


def test_high3_two_deploys_refuse_arm_naming_the_pids(tmp_path):
    root = tmp_path / "proc"
    _mkproc(root, 900, ["./target/release/g1_deploy_onnx_ref", "real"], 5000)     # the new deploy
    _mkproc(root, 300, ["g1_deploy_onnx_ref"], 200)                               # the old one, hung after O
    _mkproc(root, 120, ["/usr/bin/gdb", "--args", "./g1_deploy_onnx_ref"], 100)   # wrappers never match
    assert [p for p, _ in G.find_deploys(proc=str(root))] == [300, 900]
    with pytest.raises(G.MultipleDeploys) as e:
        G.find_deploy(proc=str(root))
    assert e.value.pids == (300, 900)
    p = tmp_path / "f.json"
    p.write_text(json.dumps({"yaw0": 0.3, "deploy": [300, 200]}))                 # the file belongs to the OLD (hung) deploy
    c = _ctl(G.FakeTransport(), facing_state_path=str(p), deploy_identity=lambda: G.find_deploy(proc=str(root)))
    assert c.ready()[0]
    with pytest.raises(RuntimeError, match=r"2 SONIC deploys are running \(pids 300, 900\)"):
        c.on_arm(0.0, _state(0.3))
    (root / "300" / "cmdline").write_bytes(b"")                                   # the old one finally exits (zombie: no cmdline)
    assert G.find_deploy(proc=str(root)) == (900, 5000)


# ------------------------------------------------------------------------------------------------------------------- MEDIUM-3
def _proc_with_uptime(root, up, btime=1.0e9):
    root.mkdir(parents=True, exist_ok=True)
    (root / "uptime").write_text(f"{up} 0.0\n")
    (root / "stat").write_text(f"cpu 0 0 0\nbtime {int(btime)}\n")


def test_medium3_deploy_start_and_the_young_deploy_rule(tmp_path):
    root = tmp_path / "proc"
    _mkproc(root, 900, ["g1_deploy_onnx_ref"], 100 * 1000)                        # started 1000 s after boot
    _proc_with_uptime(root, 1100.0)
    tck = os.sysconf("SC_CLK_TCK")
    age, wall = G.deploy_start((900, 100 * 1000), proc=str(root))
    assert age == pytest.approx(1100.0 - 100 * 1000 / tck) and wall == pytest.approx(1.0e9 + 100 * 1000 / tck)
    assert G.deploy_start((900, 1), proc=str(root)) is None                       # the pid now has another start: not that deploy
    p = tmp_path / "f.json"
    p.write_text(json.dumps({"yaw0": 0.3, "deploy": [800, 50], "wall": 2000.0}))
    for info, ok in (((60.0, 2100.0), True), ((900.0, 2100.0), False), ((60.0, 1900.0), False), (None, False)):
        c = _ctl(G.FakeTransport(), facing_state_path=str(p), deploy_identity=lambda: (900, 1), deploy_age=lambda ident, i=info: i)
        c.confirm_deploy_restarted()
        if ok:
            c.on_arm(0.0, _state(0.1))
            assert json.load(open(p))["deploy"] == [900, 1]
            p.write_text(json.dumps({"yaw0": 0.3, "deploy": [800, 50], "wall": 2000.0}))
        else:
            with pytest.raises(RuntimeError):
                c.on_arm(0.0, _state(0.1))


# ------------------------------------------------------------------------------------------------------------------- LOW-3
def test_low3_identity_off_is_loud():
    c = _ctl(G.FakeTransport(), identity_off=True)
    ok, why = c.ready()
    assert ok and "DEPLOY IDENTITY CHECK OFF" in why and c.status()["deploy_identity"] == "off"


# ------------------------------------------------------------------------------------------------------------------- MEDIUM-1
def test_medium1_clear_memory_refused_while_moving_or_held(tmp_path):
    rt, clock, _ = make(tmp_path)
    rt.obstacle = ObstacleStage(lambda d: 0.9, clock=lambda: clock.t)
    run(rt, clock, 1.2)
    assert arm(rt)[0]
    release_once(rt, clock)
    run(rt, clock, 0.5, hb=(0.2, 0.0, 0.0), held=True)                            # W held
    with pytest.raises(PermissionError):
        rt.clear_obstacle_memory("CLEAR MEMORY")
    run(rt, clock, 1.0)                                                           # released, standing
    r = rt.clear_obstacle_memory("CLEAR MEMORY")
    assert r["cleared"] and rt.sup.status(clock.t)["need_neutral"]              # a released heartbeat first, like after STOP
    rt.disarm("operator")
    assert rt.clear_obstacle_memory("CLEAR MEMORY")["cleared"]
    rt.close()


def test_medium1_server_maps_the_refusal_to_409(tmp_path):
    from humanoid_arc_bme.onboard.runtime.web.server import WebApp
    rt, clock, _ = make(tmp_path)
    run(rt, clock, 1.2)
    assert arm(rt)[0]
    release_once(rt, clock)
    run(rt, clock, 0.5, hb=(0.2, 0.0, 0.0), held=True)
    app = WebApp(rt, "tok-0123456789abcdef", host="127.0.0.1", port=0)
    code, _, body = app.handle("POST", "/api/obstacle/clear_memory", {}, {"Authorization": "Bearer tok-0123456789abcdef", "X-Token": "tok-0123456789abcdef"},
                               json.dumps({"confirm": "CLEAR MEMORY"}).encode(), "127.0.0.1")
    assert code == 409 and b"standing" in body
    rt.close()


# ------------------------------------------------------------------------------------------------------------------- HIGH-2 wiring
def test_runtime_feeds_the_measured_yaw_to_the_stage(tmp_path):
    rt, clock, _ = make(tmp_path)
    rt.obstacle = ObstacleStage(lambda d: math.inf, clock=lambda: clock.t)
    run(rt, clock, 1.2)
    assert arm(rt)[0]
    release_once(rt, clock)
    run(rt, clock, 0.2)
    assert rt.obstacle.measured_yaw is not None and math.isfinite(rt.obstacle.measured_yaw)
    rt.state = None
    assert rt._measured_yaw() is None                                             # no state: unknown (no turn release)
    rt.close()


# ------------------------------------------------------------------------------------------------------------------- LOW-1
def test_low1_stopdist_needs_an_explicit_table():
    with pytest.raises(ValueError, match="stop_table"):
        configure(ObstacleStage(lambda d: 1.0), {"mode": "stopdist"})
    st = configure(ObstacleStage(lambda d: 1.0), {"mode": "stopdist", "stop_table": [[0.3, 0.162], [0.5, 0.337]]})
    assert st.d_stop(0.7) > st.d_stop(0.5) + 0.08                                 # extrapolated above the table


# ------------------------------------------------------------------------------------------------------------------- MEDIUM-4
def test_medium4_own_body_does_not_hide_the_table_edge_in_approach_mode():
    from humanoid_arc_bme.onboard.sensors.own_body import OwnBody
    from tests.onboard.test_r22_nav import Box, _cells, _run, _sonic_hanging
    tr = OwnBody().tracker()
    tr.update(_sonic_hanging(), 0.78, 0.0)
    body = tr.update(_sonic_hanging(), 0.78, 0.1)
    edge = [Box(0.30, 0.42, -0.30, 0.30, 0.75, z0=0.70)]                         # a table edge 0.7-0.75 m high, 0.30 m ahead, across both hands' height
    o, r = _run(edge, costmap_min_obstacle_z_m=0.12, self_body=body)
    assert _cells(r) is not None                                                  # walking: the edge between the hands is still an obstacle
    import dataclasses
    from tests.onboard.test_r22_nav import DK, DM, DOWN, noisy, render
    from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame
    from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner
    from humanoid_arc_bme.onboard.stack import default_runner_config
    from tests.onboard.test_pipeline_runner import tick_in
    rr = PipelineRunner(dataclasses.replace(default_runner_config(), costmap_corridor="footprint", costmap_floor_relative=True,
                                            near_body_min_z_m=0.12, near_fresh_radius_m=0.6, costmap_min_obstacle_z_m=0.12))
    rr.set_approach(True)
    o = None
    for i in range(12):
        t = i * 0.1
        fd = DepthFrame(t, noisy(render(DOWN, edge), i), DK, DM)
        o = rr.tick(dataclasses.replace(tick_in(t, None, cmd=(0.05, 0.0, 0.0), down=fd), self_body=body))
    d = o.clearance.distance_positive
    assert math.isfinite(d) and d < 0.45, d                                       # docking: the edge is SEEN by the approach stop


# ------------------------------------------------------------------------------------------------------------------- LOW-5
def test_low5_seq_dropped_clients_are_in_the_status(tmp_path):
    rt, clock, _ = make(tmp_path)
    rt.heartbeat({"mode": "teleop", "held": False, "seq": 1}, client="ui")
    rt.heartbeat({"mode": "teleop", "held": False}, client="ui")
    assert rt.status()["heartbeat_seq_dropped"] == ["ui"]
    rt.close()
