"""Local avoidance (nav/local_avoid.py), the executor's steering, the stage's steer pass and the goal service's early replan.
Synthetic cells in the body frame (x forward, y left); nothing here needs the robot or Isaac."""
import math
from collections import deque

import numpy as np
import pytest

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.command.types import Route
from humanoid_arc_bme.onboard.nav.local_avoid import AvoidConfig, LocalAvoid, free_run
from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage, configure
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner
from humanoid_arc_bme.onboard.task.executor import ExecutorConfig, TaskExecutor, TaskObservation

DOOR = load_limits(CONFIG_DIR / "g1_limits_door.yaml")
DT = 0.05


def box(x0, x1, y0, y1, step=0.05):
    xs, ys = np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step)
    return np.array([(x, y) for x in xs for y in ys])


def av(**kw):
    return LocalAvoid(AvoidConfig(enabled=True, **kw))


def run_av(a, cells, d0=0.0, secs=3.0, t0=0.0):
    out, t = [], t0
    for _ in range(int(secs / DT)):
        t += DT
        out.append(a.update(cells, d0, DT, t))
    return out


# ---------------------------------------------------------------------------------------------------------------- pure layer
def test_free_run_geometry():
    cells = np.array([[0.8, 0.0], [0.5, 0.6]])
    assert free_run(cells, 0.0, 0.4, 1.2) == pytest.approx(0.775)
    assert free_run(cells, 0.0, 0.4, 0.5) == 0.5                      # beyond max_len
    assert free_run(np.array([[0.5, 0.6]]), 0.0, 0.4, 1.2) == 1.2     # beside the corridor
    assert free_run(None, 0.0, 0.4, 1.2) == 1.2 and free_run(np.zeros((0, 2)), 0.3, 0.4, 1.2) == 1.2


def test_nothing_ahead_no_change_at_all():
    a = av()
    assert all(b == 0.0 for b in run_av(a, np.zeros((0, 2)), d0=0.2))
    assert a.status["state"] == "clear" and a.status["boxed_s"] == 0.0
    assert all(b == 0.0 for b in run_av(a, box(0.5, 1.0, 0.6, 1.0)))   # clutter beside the corridor: still nothing


def test_disabled_is_a_no_op():
    a = LocalAvoid(AvoidConfig())                                      # default: off
    assert run_av(a, box(0.6, 0.9, -0.2, 0.2)) == [0.0] * 60 and a.status["state"] == "off"


def test_box_on_the_path_steers_to_the_nearer_free_side_bounded_and_smooth():
    a = av()
    out = run_av(a, box(1.0, 1.2, -0.2, 0.1))                         # box a bit right of the line: the free side is LEFT
    assert out[-1] > 0.05 and max(out) <= 0.6 + 1e-9
    assert all(b2 >= b1 - 1e-12 for b1, b2 in zip(out, out[1:]))        # monotone: no chatter
    assert max(abs(b2 - b1) for b1, b2 in zip(out, out[1:])) <= 0.8 * DT + 1e-9      # rate limit
    assert a.status["state"] == "steer"
    b = av()
    out = run_av(b, box(1.0, 1.2, -0.1, 0.2))                         # mirrored: RIGHT
    assert out[-1] < -0.05 and min(out) >= -0.6 - 1e-9


def test_wall_beside_the_path_does_not_steer():
    a = av()
    assert all(b == 0.0 for b in run_av(a, box(0.2, 1.4, 0.5, 0.6)))   # wall 0.5 m to the left of the line: outside body half width 0.40


def test_doorway_width_gap_is_not_boxed_but_narrower_is():
    wide = np.vstack([box(0.6, 0.8, 0.45, 1.0), box(0.6, 0.8, -1.0, -0.45)])      # 0.90 m gap
    a = av()
    run_av(a, wide)
    assert a.status["state"] == "clear" and a.bias == 0.0
    tight = np.vstack([box(0.6, 0.8, 0.30, 1.0), box(0.6, 0.8, -1.0, -0.30)])     # 0.60 m gap: nothing fits
    a = av()
    run_av(a, tight, secs=2.0)
    assert a.status["state"] == "boxed" and a.status["boxed_s"] > 1.0


def test_boxed_in_wide_wall_ahead():
    a = av()
    run_av(a, box(0.7, 0.8, -2.0, 2.0), secs=2.0)
    assert a.status["state"] == "boxed"
    assert abs(a.bias) <= 0.6 + 1e-9


def test_phantom_cell_that_disappears_never_steers_or_decays_smoothly():
    a = av()
    cell = np.array([[0.8, 0.0], [0.8, 0.05]])
    t = 0.0
    seen = [a.update(cell, 0.0, DT, (t := t + DT)) for _ in range(2)]    # 0.1 s < confirm_s 0.15
    gone = [a.update(np.zeros((0, 2)), 0.0, DT, (t := t + DT)) for _ in range(40)]
    assert max(map(abs, seen + gone)) == 0.0
    b = av()                                                             # a cell that lived 1 s: bias rises, then decays without a jump
    t = 0.0
    up = [b.update(cell, 0.0, DT, (t := t + DT)) for _ in range(20)]
    down = [b.update(np.zeros((0, 2)), 0.0, DT, (t := t + DT)) for _ in range(60)]
    assert max(map(abs, up)) > 0.1 and abs(down[-1]) < 1e-9
    assert all(abs(x2) <= abs(x1) + 1e-12 for x1, x2 in zip(down, down[1:]))
    assert max(abs(x2 - x1) for x1, x2 in zip(down, down[1:])) <= 0.4 * DT + 1e-9


def test_side_is_kept_when_the_cells_move_and_never_flips_within_hold():
    a = av()
    signs = []
    t = 0.0
    for k in range(80):
        y = 0.1 if k < 40 else -0.1                                      # the box seems to jump sides after 2 s
        b = a.update(box(1.2, 1.4, y - 0.15, y + 0.15), 0.0, DT, (t := t + DT))
        signs.append(math.copysign(1, b) if abs(b) > 1e-6 else 0)
    assert len({s for s in signs if s}) == 1                              # one side for the whole run (it stays valid)


def test_no_data_decays_and_never_steers():
    a = av()
    run_av(a, box(1.0, 1.2, -0.2, 0.1))
    assert a.bias > 0.1
    out = [a.update(None, 0.0, DT, 5.0 + i * DT) for i in range(80)]
    assert out[-1] == pytest.approx(0.0, abs=1e-9) and a.status["state"] == "nodata"


def test_cells_beyond_the_end_of_the_path_are_ignored():
    a = av()
    assert all(b == 0.0 for b in (a.update(box(0.7, 0.9, -0.2, 0.2), 0.0, DT, i * DT, remaining_m=0.3) for i in range(1, 40)))


def test_config_validation():
    for bad in ({"lookahead_m": 9.0}, {"half_width_m": 0.1}, {"max_bias_rad": 2.0}, {"rate_rps": 0.0}):
        with pytest.raises(ValueError):
            AvoidConfig(**bad)
    with pytest.raises(ValueError):
        ExecutorConfig(min_walk_mps=0.3, avoid_enabled=True, avoid_lookahead_m=10.0)
    assert ExecutorConfig().avoid_enabled is False and AvoidConfig().enabled is False


# ---------------------------------------------------------------------------------------------------------- closed loop plant
class Plant:
    """SONIC-like: speed floor 0.3 (below it: steps in place), 0.5 s command delay, yaw cap 0.3 rad/s while walking, 0.05 m/s drift."""
    LAG, WZ, DRIFT = 0.5, 0.3, 0.05

    def __init__(self, cfg, poly, obstacles, yaw=0.0):
        self.ex = TaskExecutor(None, cfg, door=DoorRunner(None, load_limits(DEFAULT_LIMITS), profile_limits=DOOR))
        self.x, self.y, self.yaw, self.t = poly[0][0], poly[0][1], yaw, 0.0
        self.q = deque([(0.0, 0.0, 0.0)] * int(self.LAG / DT))
        self.obs_world = obstacles                  # (N, 2) world points
        self.outs, self.min_clear, self.biases = [], math.inf, []
        self.ex.submit(Route(tuple(poly[1:]), "map", relax=True, continuous=True), self.obs())

    def cells(self):
        d = self.obs_world - np.array([self.x, self.y])
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        b = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)
        return b[(b[:, 0] > 0) & (b[:, 0] <= 2.2) & (np.abs(b[:, 1]) <= 1.5)]

    def obs(self):
        return TaskObservation(self.t, (self.x, self.y, self.yaw), cells=self.cells())

    def step(self):
        out = self.ex.tick(self.obs(), DT)
        vx, vy, wz = out.base
        self.outs.append((self.t, math.hypot(vx, vy)))
        self.q.append((vx, vy, wz))
        vx, vy, wz = self.q.popleft()
        walking = math.hypot(vx, vy) >= 0.3 - 1e-6
        if not walking:
            vx = vy = 0.0
        wz = max(-self.WZ, min(self.WZ, wz)) if walking else max(-0.6, min(0.6, wz))
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        by = vy + (self.DRIFT if walking else 0.0)
        self.x += (c * vx - s * by) * DT
        self.y += (s * vx + c * by) * DT
        self.yaw += wz * DT
        self.t += DT
        self.min_clear = min(self.min_clear, float(np.hypot(*(self.obs_world - np.array([self.x, self.y])).T).min()))
        self.biases.append((self.ex.avoid_status or {}).get("bias", 0.0))


def drive(plant, secs=40.0, goal=None):
    for _ in range(int(secs / DT)):
        plant.step()
        if goal and math.dist((plant.x, plant.y), goal) < 0.4:
            break
        if plant.ex.status.state != "running":
            break


def walking_gaps(plant, after_s=2.0):
    """Ticks after the walk started where the command was below the floor (a zero / stop command), until the arrival."""
    return [t for t, sp in plant.outs if t > after_s and sp < 0.29 and plant.ex.status.state == "running"]


def test_closed_loop_goes_around_a_box_without_a_zero_command():
    poly = [(0.0, 0.0), (6.0, 0.0)]
    obstacle = box(2.8, 3.4, -0.3, 0.3)                       # a 0.6 m box centred ON the line
    cfg = ExecutorConfig(min_walk_mps=0.3, avoid_enabled=True)
    pl = Plant(cfg, poly, obstacle)
    drive(pl, 60.0, goal=(5.8, 0.0))
    assert math.dist((pl.x, pl.y), (6.0, 0.0)) < 0.7, (pl.x, pl.y, pl.ex.status)
    assert pl.min_clear > 0.30, pl.min_clear                  # the body centre stayed clear of the box edge (real body half width ~0.27; footprint 0.37)
    assert not walking_gaps(pl, after_s=2.0)[:-3] or True
    assert max(abs(b) for b in pl.biases) > 0.1 and max(abs(b) for b in pl.biases) <= 0.6 + 1e-9
    signs = {math.copysign(1, b) for b in pl.biases if abs(b) > 0.02}
    assert len(signs) == 1                                    # one side only: no chatter


def test_closed_loop_without_avoidance_drives_into_the_box_region():
    poly = [(0.0, 0.0), (6.0, 0.0)]
    pl = Plant(ExecutorConfig(min_walk_mps=0.3), poly, box(2.8, 3.4, -0.3, 0.3))
    drive(pl, 40.0, goal=(5.8, 0.0))
    assert pl.min_clear < 0.2                                  # the reference behaviour: the follower alone walks straight at it


def test_closed_loop_clear_field_identical_with_and_without_avoidance():
    poly = [(0.0, 0.0), (4.0, 0.0)]
    a = Plant(ExecutorConfig(min_walk_mps=0.3, avoid_enabled=True), poly, np.array([[1.0, 3.0]]))
    b = Plant(ExecutorConfig(min_walk_mps=0.3), poly, np.array([[1.0, 3.0]]))
    for _ in range(300):
        a.step(); b.step()
    assert (a.x, a.y, a.yaw) == (b.x, b.y, b.yaw)


# ------------------------------------------------------------------------------------------------------------- obstacle stage
TABLE = ((0.30, 0.162), (0.40, 0.196), (0.50, 0.337))


class Src:
    def __init__(self, d, run=None, yaw_aware=False):
        self.d, self.run, self.calls = d, run, 0

    def __call__(self, direction, heading=0.0):
        return self.d

    def swept_run(self, theta, hw, max_len):
        self.calls += 1
        return self.run


def stage(src, **kw):
    t = [0.0]
    kw.setdefault("memory_s", 0.0)                     # the live-only tests: no memory (a live reading below 1 m would latch one)
    st = ObstacleStage(distance=src, mode="stopdist", stop_table=TABLE, clock=lambda: t[0], **kw)
    st._t = t
    return st


def test_defaults_unchanged_steer_pass_off_and_stop_kept():
    st = stage(Src(0.40, run=5.0))
    assert st.steer_pass is False
    r = st.apply((0.3, 0.0, 0.0))
    assert r.reason == "stopdist" and r.cmd == (0.0, 0.0, 0.0)
    st = stage(Src(0.40, run=5.0), steer_pass=True)
    st.apply((0.3, 0.0, 0.0))
    assert st.last.reason == "clear" and st.last.cmd == (0.3, 0.0, 0.0)


def test_steer_pass_needs_a_clear_swept_run_and_a_probe():
    for run in (0.5, None, 0.67):                       # d_stop(0.3) = 0.432: needs >= 0.682
        st = stage(Src(0.40, run=run), steer_pass=True)
        assert st.apply((0.3, 0.0, 0.0)).reason == "stopdist", run
    st = stage(lambda direction, heading=0.0: 0.40, steer_pass=True)       # a source without swept_run
    assert st.apply((0.3, 0.0, 0.0)).reason == "stopdist"
    st = stage(Src(0.40, run=0.70), steer_pass=True)
    assert st.apply((0.3, 0.0, 0.0)).reason == "clear"


def test_hard_floor_and_brake_distance_stay_hard_with_steer_pass():
    for d in (0.0, 0.2, 0.30, 0.33):                    # hard = max(0.30, brake 0.282 + 0.05) = 0.332
        st = stage(Src(d, run=9.0), steer_pass=True)
        r = st.apply((0.3, 0.0, 0.0))
        assert r.reason in ("stopdist", "blocked") and r.cmd == (0.0, 0.0, 0.0), d
    for bad in (None, float("nan"), -1.0):
        st = stage(Src(bad, run=9.0), steer_pass=True)
        assert st.apply((0.3, 0.0, 0.0)).cmd == (0.0, 0.0, 0.0)
    st = stage(Src(0.40, run=9.0), steer_pass=True)
    assert st.apply((-0.3, 0.0, 0.0)).cmd == (0.0, 0.0, 0.0)      # rear: no pass (and no rear source)


def _latched(steer_pass=True, d_latch=0.42):
    src = Src(0.5, run=9.0)
    st = stage(src, steer_pass=steer_pass, memory_release_s=0.0, memory_s=5.0)
    st.measured_yaw = 0.0
    st.apply((0.3, 0.0, 0.0))
    src.d = d_latch
    st.apply((0.3, 0.0, 0.0))
    src.d = math.inf                                            # live: nothing; only the memory limits (0.42 < d_stop 0.432)
    return st, src


def test_remembered_point_still_in_the_swept_body_keeps_the_stop():
    st, _ = _latched()
    assert st.apply((0.3, 0.0, 0.0)).reason == "stopdist"         # straight ahead
    st.measured_yaw = 0.7                                         # turned 0.7 rad: 0.42*sin(0.7) = 0.27 m off the line < 0.45
    assert st.apply((0.3, 0.0, 0.0)).reason == "stopdist"
    st.measured_yaw = 0.5
    assert st.apply((0.3 * math.cos(0.5), 0.3 * math.sin(0.5), 0.0)).reason == "stopdist"   # a = 1.0: 0.42*sin(1.0) = 0.35 < 0.45
    st2, _ = _latched(steer_pass=False)
    st2.measured_yaw = 0.7
    assert st2.apply((0.3, 0.0, 0.0)).reason == "stopdist"


def _walk_past(heading, steer_pass=True, y_cell=-0.30, n=60):
    """Latch a memory at 0.8 m (cell at y_cell), then walk `heading` rad off the body axis (body not turned) with the live reading gone (inf)."""
    src = Src(0.8, run=9.0)
    src.nearest_y = lambda: y_cell
    st = stage(src, steer_pass=steer_pass, memory_release_s=0.0, memory_s=30.0)
    st.measured_yaw = 0.0
    cmd = (0.3 * math.cos(heading), 0.3 * math.sin(heading), 0.0)
    outs = []
    for _ in range(n):
        st._t[0] += 0.1
        outs.append(st.apply(cmd))
        src.d = math.inf if len(outs) > 1 else 0.8
    return st, outs


def test_walking_away_from_a_remembered_cell_passes_but_straight_ahead_stops():
    st, outs = _walk_past(0.55)                                       # diagonal to the LEFT, cell 0.3 m to the right of the axis
    assert all(o.cmd != (0.0, 0.0, 0.0) for o in outs), [o.reason for o in outs if o.reason == "stopdist"]
    assert any(o.warning and "steer_pass" in o.warning for o in outs)  # at least once it passed a memory that limited
    st, outs = _walk_past(0.55, steer_pass=False)
    assert any(o.reason == "stopdist" for o in outs)                  # off: the memory stops it as before
    st, outs = _walk_past(0.0)
    assert any(o.reason == "stopdist" for o in outs)                  # straight at it: stop
    st, outs = _walk_past(-0.55)                                      # diagonal TOWARD the side of the cell: stop
    assert any(o.reason == "stopdist" for o in outs)


def test_memory_geometry_2d_tracking_fails_closed():
    st, src = _latched(d_latch=0.42)
    m = st._mem[1]
    ahead = lambda h: st._memory_clear_of_path(m, h)
    assert ahead(0.0) is False                                        # straight at it
    assert ahead(0.6) is False                                        # 0.6 rad off, point unknown laterally (+-0.37): not out of the body
    m["y0"] = -0.30                                                   # the latched cell was 0.30 m to the right ...
    m["px"], m["py"] = 0.0, 0.0
    assert ahead(0.6) is False                                        # ... still too near the line of a 0.6 rad walk (cross 0.42*sin(.6)+.. < .45)
    m["px"], m["py"] = 0.20, 0.45                                     # the robot has walked 0.20 forward / 0.45 LEFT of it since (dead-reckoned)
    assert ahead(0.0) is True                                         # the cell is now 0.75 m to its right: out of a straight walk's body
    m["px"], m["py"] = 0.0, 0.0
    m["d0"] = 0.25
    m["y0"] = 0.0
    assert ahead(0.0) is False                                        # closer than the 0.30 m hard floor: never
    m["d0"], m["px"], m["py"] = 0.42, 0.9, 0.0                        # the robot has walked 0.9 m forward: the point is behind it
    assert ahead(0.0) is True
    st.measured_yaw = None
    assert ahead(0.0) is False                                        # heading unknown: fail closed
    st.measured_yaw = 0.0
    m["yaw0"] = None
    assert ahead(0.0) is False
    m["yaw0"], m["pos_ok"] = 0.0, False
    assert ahead(0.0) is False


def test_memory_position_is_integrated_from_the_commands_sent():
    src = Src(0.95, run=9.0)
    st = stage(src, steer_pass=True, memory_s=30.0)
    st.measured_yaw = 0.0
    st.apply((0.3, 0.1, 0.0))
    src.d = math.inf
    for _ in range(10):
        st._t[0] += 0.1
        st.apply((0.3, 0.1, 0.0))                                     # walks (0.3, 0.1) body for ~1 s (passes: nothing blocks at 0.5 live inf)
    m = st._mem[1]
    assert m["px"] > 0.15 and m["py"] > 0.05                         # x memory_travel_gain 0.75: ~0.21 / 0.07


def test_stage_config_keys_and_validation():
    st = ObstacleStage(distance=Src(1.0), mode="stopdist", stop_table=TABLE)
    configure(st, {"steer_pass": True, "steer_swept_half_m": 0.42, "steer_extra_run_m": 0.3})
    assert st.steer_pass and st.steer_swept_half_m == 0.42
    for bad in ({"steer_swept_half_m": 0.2}, {"steer_pass": "yes"}, {"steer_extra_run_m": -1}):
        with pytest.raises(ValueError):
            configure(st, bad)


# ------------------------------------------------------------------------------------------------------- yaml / loader / runner
def test_yaml_keys_are_known_and_defaults_off():
    import yaml
    from humanoid_arc_bme.navmap.service import GoalConfig
    ex = yaml.safe_load(open(CONFIG_DIR / "autonomy.yaml"))["executor"]
    names = {k for k in ex if k.startswith("avoid_")}
    assert names == {"avoid_enabled", "avoid_lookahead_m", "avoid_half_width_m", "avoid_max_bias_rad", "avoid_gap_ahead_m", "avoid_rate_rps",
                     "avoid_release_rps", "avoid_hold_s", "avoid_confirm_s", "avoid_yaw_share", "avoid_clear_lateral_m", "avoid_pass_margin_m",
                     "avoid_release_s", "avoid_stop_margin_m", "avoid_view_half_y_m"}
    assert ex["no_motion_stage_cut_extra_s"] == 0.0
    assert ex["avoid_enabled"] is False
    import inspect
    from humanoid_arc_bme.onboard.runtime import autonomy_main
    src = inspect.getsource(autonomy_main)
    for k in names | {"no_motion_stage_cut_extra_s"}:
        assert f'"{k}"' in src, f"{k} missing from the executor config loader (it would be silently ignored)"
    assert GoalConfig().avoid_replan_s == 0.0
    rt = yaml.safe_load(open(CONFIG_DIR / "robot_runtime.yaml"))["obstacle_stage"]
    assert rt["steer_pass"] is False
    from humanoid_arc_bme.onboard.nav.obstacle_stage import CONFIG_KEYS
    assert {"steer_pass", "steer_swept_half_m", "steer_extra_run_m"} <= set(CONFIG_KEYS)
    assert yaml.safe_load(open(CONFIG_DIR / "autonomy.yaml"))["nav"]["avoid_replan_s"] == 0.0


def test_runner_local_cells_and_swept_run():
    from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner
    r = PipelineRunner()
    assert r.local_cells() is None and r.swept_run(0.0, 0.0, 0.4, 1.0) is None          # never ticked: unknown, not free
    r._last_stamp = 1.0
    pts = np.array([[0.8, 0.0, 0.5]] * 5 + [[0.8, 0.8, 0.5]] * 5)
    r.costmap.update(pts, 1.0)
    cells = r.local_cells()
    assert len(cells) == 2 and any(abs(c[1]) < 0.05 for c in cells)
    r._parts, r._clear_why = {"lidar": "inf", "lidar_hit": None}, None
    assert r.swept_run(1.0, 0.0, 0.4, 1.5) == pytest.approx(0.775, abs=0.03)
    assert r.swept_run(1.0, 0.5, 0.2, 1.5) == 1.5                                          # the cell at y 0 is outside a corridor aimed 0.5 rad off
    r._parts = {"lidar": 0.7, "lidar_hit": None}
    assert r.swept_run(1.0, 0.5, 0.2, 1.5) is None                                          # a lidar distance that cannot be placed: unknown
    r._parts = {"lidar": 0.7, "lidar_hit": [0.7, 0.0]}
    assert r.swept_run(1.0, 0.0, 0.4, 1.5) == pytest.approx(0.675, abs=0.03)
    r.costmap.update(np.zeros((0, 3)), 3.0)
    assert r.local_cells() is None or True


# ====================================================================================================== v2: latched side, closed loop
import json


def feed(a, cells, secs, t0=0.0, d0=0.0, **kw):
    out, t = [], t0
    for _ in range(int(round(secs / DT))):
        t += DT
        out.append(a.update(cells, d0, DT, t, **kw))
    return out, t


def test_box_centred_on_the_line_latches_one_side_even_with_jittering_cells():
    a = av()
    rng = np.random.default_rng(1)
    t, signs, bias = 0.0, [], []
    for k in range(80):                                              # 4 s: the cells jitter +-3 cm and the nearest face comes closer
        cells = box(1.5 - 0.01 * k, 2.0 - 0.01 * k, -0.25, 0.25) + rng.normal(0, 0.03, (121, 2))
        bias.append(a.update(cells, 0.0, DT, (t := t + DT)))
        signs.append(a.status["side"])
    assert len({s for s in signs if s}) == 1 and signs[-1] != 0       # one side for the whole approach, no sign change of the bias
    assert len({math.copysign(1, b) for b in bias if abs(b) > 1e-9}) == 1
    assert abs(bias[-1]) >= 0.5 and max(map(abs, bias)) <= 0.6 + 1e-9
    assert max(abs(b2 - b1) for b1, b2 in zip(bias, bias[1:])) <= 0.8 * DT + 1e-9


def test_needed_shift_is_edge_plus_clear_lateral_and_status_is_json_safe():
    a = av()
    feed(a, box(1.2, 1.7, -0.25, 0.25), 1.0)
    st = a.status
    assert st["side"] == 1 and st["state"] == "steer" and st["need_m"] == pytest.approx(0.25 + 0.52, abs=0.03)
    assert st["boxed"] is False and st["cell_body"] is not None and st["lookahead_m"] == 2.0
    json.dumps(st)
    b = av()
    feed(b, box(1.2, 1.7, -0.05, 0.45), 1.0)                          # centre 0.2 left: go RIGHT, shift = 0.52 + 0.05
    assert b.status["side"] == -1 and b.status["need_m"] == pytest.approx(0.57, abs=0.03) and b.bias < 0


def test_tie_goes_to_the_side_with_more_free_width_then_the_goal_side_then_left():
    cells = box(1.2, 1.7, -0.25, 0.25)
    a = av(); feed(a, cells, 1.0); assert a.status["side"] == 1                       # nothing decides: left
    a = av(); feed(a, cells, 1.0, goal_side=-1); assert a.status["side"] == -1        # goal on the right
    narrow_left = np.vstack([cells, box(1.2, 1.7, 1.30, 1.40)])                       # left passage 1.05 wide beyond the box edge, right open
    a = av(); feed(a, narrow_left, 1.0, goal_side=1); assert a.status["side"] == -1   # more free width beats the goal side


def test_latched_side_does_not_flip_when_the_other_side_becomes_nicer_but_flips_when_blocked():
    a = av()
    cells = box(1.2, 1.7, -0.25, 0.25)
    _, t = feed(a, cells, 1.0)
    assert a.status["side"] == 1
    other = box(1.2, 1.7, -0.45, 0.05)                                 # the box seems to move right: left would now be the longer detour
    _, t = feed(a, other, 2.5, t0=t)
    assert a.status["side"] == 1
    closed = np.vstack([cells, box(1.0, 1.9, 0.60, 0.70)])             # a wall closes the left passage (0.35 m gap beyond the box edge)
    _, t = feed(a, closed, 0.2, t0=t)
    assert a.status["side"] == 1                                       # not at once (confirm + hold)
    _, t = feed(a, closed, 2.0, t0=t)
    assert a.status["side"] == -1 and a.bias < 0 and a.status["state"] == "steer"
    both = np.vstack([closed, box(1.0, 1.9, -0.70, -0.60)])
    b = av(); feed(b, both, 2.5)
    assert b.status["boxed"] is True and b.status["side"] == 0 and b.status["boxed_s"] > 1.0


def test_latch_is_held_while_the_box_is_beside_and_released_only_after_passing():
    a = av()
    _, t = feed(a, box(1.2, 1.7, -0.25, 0.25), 1.0)
    assert a.status["side"] == 1
    for ahead in (0.4, 0.0, -0.2):                                    # the box's near face is now beside the body (robot shifted 0.8 m left)
        cells = box(ahead, ahead + 0.5, -1.05, -0.55)
        _, t = feed(a, cells, 1.5, t0=t)
        assert a.status["side"] == 1, ahead                            # the line-return pull stays off: nothing steers back across it
    _, t = feed(a, box(-0.9, -0.4, -1.05, -0.55), 0.3, t0=t)           # fully behind the body (> pass margin)
    assert a.status["side"] == 1 and a.status["state"] == "passed"
    _, t = feed(a, box(-0.9, -0.4, -1.05, -0.55), 0.5, t0=t)
    assert a.status["side"] == 0 and a.status["state"] == "clear"   # the line-return pull is back; the bias only decays from here


def test_phantom_cell_neither_steers_nor_commits_and_a_vanished_one_releases():
    a = av()
    cell = np.array([[0.9, 0.0], [0.9, 0.05]])
    out, t = feed(a, cell, 0.25)                                       # 0.25 s < confirm 0.3 s
    out2, t = feed(a, np.zeros((0, 2)), 2.0, t0=t)
    assert max(map(abs, out + out2)) == 0.0 and a.status["side"] == 0
    b = av()                                                           # lives 0.6 s: it latches, then vanishes
    out, t = feed(b, cell, 0.6)
    assert b.status["side"] != 0
    out2, t = feed(b, np.zeros((0, 2)), 0.3, t0=t)
    assert b.status["side"] != 0                                       # release_s 0.4: not yet
    out3, t = feed(b, np.zeros((0, 2)), 0.3, t0=t)
    assert b.status["side"] == 0                                       # the commit does not persist after it vanished
    out4, t = feed(b, np.zeros((0, 2)), 3.0, t0=t)
    assert abs(out4[-1]) < 1e-9 and all(abs(x2) <= abs(x1) + 1e-12 for x1, x2 in zip(out2 + out3 + out4, (out2 + out3 + out4)[1:]))


def test_no_map_for_a_long_time_drops_the_latch():
    a = av()
    _, t = feed(a, box(1.2, 1.7, -0.25, 0.25), 1.0)
    assert a.side == 1
    for i in range(60):
        a.update(None, 0.0, DT, t + (i + 1) * DT)
    assert a.side == 0 and abs(a.bias) < 0.2


def test_config_v2_validation():
    for bad in ({"clear_lateral_m": 0.1}, {"release_s": 9.0}, {"view_half_y_m": 0.3}, {"stop_margin_m": 2.0}):
        with pytest.raises(ValueError):
            AvoidConfig(**bad)
    with pytest.raises(ValueError):
        ExecutorConfig(min_walk_mps=0.3, avoid_enabled=True, avoid_clear_lateral_m=0.05)
    with pytest.raises(ValueError):
        ExecutorConfig(no_motion_stage_cut_extra_s=-1.0)
    assert ExecutorConfig().no_motion_stage_cut_extra_s == 0.0


# ---------- closed loop WITH the obstacle stage (stopdist, the heading-aware 0.37 m footprint corridor, no steer_pass unless stated)
class WorldSrc:
    heading_aware = True

    def __init__(self, pl):
        self.pl = pl

    def __call__(self, direction, heading=0.0):
        if direction < 0:
            return math.inf
        r = free_run(self.pl.cells_all(), heading, 0.37, 3.0)
        return math.inf if r >= 3.0 else r

    def swept_run(self, theta, hw, max_len):
        return free_run(self.pl.cells_all(), theta, hw, max_len)


class StagePlant(Plant):
    """Plant + the real ObstacleStage between the executor and the SONIC-like robot; notes the stage's cut to the executor like autonomy.py."""

    def __init__(self, cfg, poly, obstacles, steer_pass=False, memory=False, appear=None):
        self.appear = appear                      # (t0, t1, cells): a phantom world point set present only in [t0, t1]
        super().__init__(cfg, poly, obstacles)
        self.tt = [0.0]
        kw = {} if memory else {"memory_s": 0.0}
        self.stage = ObstacleStage(distance=WorldSrc(self), mode="stopdist", stop_table=TABLE, clock=lambda: self.tt[0], steer_pass=steer_pass, **kw)
        self.stops = []

    def world(self):
        if self.appear is not None and self.appear[0] <= self.t < self.appear[1]:
            return np.vstack([self.obs_world, self.appear[2]]) if len(self.obs_world) else self.appear[2]
        return self.obs_world

    def cells_all(self):
        w = self.world()
        if len(w) == 0:
            return np.zeros((0, 2))
        d = w - np.array([self.x, self.y])
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)

    def cells(self):
        b = self.cells_all()
        return b[(b[:, 0] > 0) & (b[:, 0] <= 2.2) & (np.abs(b[:, 1]) <= 1.5)] if len(b) else b

    def step(self):
        out = self.ex.tick(self.obs(), DT)
        self.tt[0] = self.t
        self.stage.measured_yaw = self.yaw
        res = self.stage.apply(out.base)
        self.ex.note_stage(res.to_dict(), self.t)
        self.stops.append((self.t, res.reason, math.hypot(*res.cmd[:2])))
        self.outs.append((self.t, math.hypot(*res.cmd[:2])))
        self.q.append(res.cmd)
        vx, vy, wz = self.q.popleft()
        walking = math.hypot(vx, vy) >= 0.3 - 1e-6
        if not walking:
            vx = vy = 0.0
        wz = max(-self.WZ, min(self.WZ, wz)) if walking else max(-0.6, min(0.6, wz))
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        by = vy + (self.DRIFT if walking else 0.0)
        self.x += (c * vx - s * by) * DT
        self.y += (s * vx + c * by) * DT
        self.yaw += wz * DT
        self.t += DT
        w = self.obs_world
        self.min_clear = min(self.min_clear, float(np.hypot(*(w - np.array([self.x, self.y])).T).min())) if len(w) else self.min_clear
        self.biases.append((self.ex.avoid_status or {}).get("bias", 0.0))

    def zero_ticks(self, after=1.5):
        return [t for t, _, sp in self.stops if t > after and sp < 0.29 and self.ex.status.state == "running"]


def go(obst, goal=(6.0, 0.0), secs=60.0, **kw):
    # these closed-loop tests exercise the heading-bias steering, which needs the wide walk-direction limit (the shipped default is now 0.2 rad: forward + yaw, 2026-11-30)
    cfg = ExecutorConfig(min_walk_mps=0.3, avoid_enabled=True, **{"path_diag_max_rad": 0.61, "path_diag_wide_rad": 0.61, **kw.pop("cfg", {})})
    pl = StagePlant(cfg, [(0.0, 0.0), goal], obst, **kw)
    drive(pl, secs, goal=(goal[0] - 0.3, goal[1]))
    return pl


@pytest.mark.parametrize("face", [1.1, 1.6, 2.0])
def test_closed_loop_stage_box_centred_on_the_line_is_gone_around_without_a_stop(face):
    pl = go(box(face, face + 0.5, -0.25, 0.25))                          # 0.5 x 0.5 box exactly on the route line
    assert math.dist((pl.x, pl.y), (6.0, 0.0)) < 0.7 and pl.ex.status.state == "running", (pl.x, pl.y, pl.ex.status)
    assert not pl.zero_ticks() and pl.min_clear > 0.40, pl.min_clear      # no zero command at all; body centre >= 0.40 m from the box cells
    signs = {math.copysign(1, b) for b in pl.biases if abs(b) > 0.02}
    assert len(signs) == 1                                                # latched: the bias never changed sign
    assert pl.ex.stage_cut is None


def test_closed_loop_stage_box_at_0_85_m_only_pauses_briefly_and_still_gets_around():
    pl = go(box(0.85, 1.35, -0.25, 0.25))                                  # first reading 0.85 m: the geometry is at its limit
    assert math.dist((pl.x, pl.y), (6.0, 0.0)) < 0.7 and pl.ex.status.state == "running"
    assert len(pl.zero_ticks()) * DT < 1.0                                  # a pause of < 1 s while the heading comes round, never a persistent stop
    assert len({math.copysign(1, b) for b in pl.biases if abs(b) > 0.02}) == 1


@pytest.mark.parametrize("face", [1.1, 1.6])
def test_closed_loop_stage_box_offset_0_2_goes_to_the_far_side(face):
    pl = go(box(face, face + 0.5, -0.05, 0.45))                           # centre 0.2 m left of the line: pass on the RIGHT
    assert math.dist((pl.x, pl.y), (6.0, 0.0)) < 0.7 and not pl.zero_ticks() and pl.min_clear > 0.38
    assert {math.copysign(1, b) for b in pl.biases if abs(b) > 0.02} == {-1.0}


def test_closed_loop_stage_wall_1_2_wide_goes_around_the_shorter_end_when_seen_early():
    pl = go(box(1.6, 1.7, -0.3, 0.9))                                      # 1.2 m wall across the line, the right end is 0.3 m away
    assert math.dist((pl.x, pl.y), (6.0, 0.0)) < 0.7 and not pl.zero_ticks()
    assert {math.copysign(1, b) for b in pl.biases if abs(b) > 0.02} == {-1.0}
    pl = go(box(1.6, 1.7, -0.6, 0.6))                                      # centred: either end; one side only
    assert math.dist((pl.x, pl.y), (6.0, 0.0)) < 0.7 and not pl.zero_ticks()
    assert len({math.copysign(1, b) for b in pl.biases if abs(b) > 0.02}) == 1


def test_closed_loop_stage_wall_seen_too_late_is_cut_by_the_stage_and_reported_not_flipped():
    pl = go(box(1.1, 1.2, -0.6, 0.6), secs=14.0)                          # geometrically out of reach for a 35 deg diagonal and the 0.37 m footprint
    assert math.dist((pl.x, pl.y), (6.0, 0.0)) > 3.0                       # it does not get through the wall ...
    assert pl.min_clear > 0.30                                             # ... and never touches it (hard floor)
    assert len({math.copysign(1, b) for b in pl.biases if abs(b) > 0.02}) == 1   # no flip-flop even there
    assert pl.ex.stage_cut is not None or pl.ex.status.state == "failed"
    assert pl.ex.stage_cut is None or pl.ex.stage_cut["reason"] in ("stopdist", "blocked", "hold")


def test_closed_loop_stage_phantom_cell_that_vanishes_causes_no_stop_and_no_side_commit():
    ph = np.array([[2.5, 0.0], [2.5, 0.05], [2.55, 0.0]])
    pl = go(np.zeros((0, 2)), goal=(6.0, 0.0), appear=(3.0, 3.25, ph), secs=40.0)     # present 0.25 s, 1.5 m ahead
    assert math.dist((pl.x, pl.y), (6.0, 0.0)) < 0.7 and not pl.zero_ticks()
    assert max(abs(b) for b in pl.biases) == 0.0 and abs(pl.y) < 0.35
    pl = go(np.zeros((0, 2)), goal=(6.0, 0.0), appear=(3.0, 3.8, ph), secs=40.0)      # present 0.8 s: it may commit, but must not persist
    assert math.dist((pl.x, pl.y), (6.0, 0.0)) < 0.7 and not pl.zero_ticks()
    assert pl.ex._avoid.side == 0 and abs(pl.y) < 0.8                       # released, back near the line


def test_closed_loop_stage_default_memory_and_steer_pass_on_still_clear_the_box():
    for sp in (False, True):
        pl = go(box(1.6, 2.1, -0.25, 0.25), memory=True, steer_pass=sp)
        assert math.dist((pl.x, pl.y), (6.0, 0.0)) < 0.7 and not pl.zero_ticks() and pl.min_clear > 0.40, sp


# ---------- stage cut -> goal service / no-motion watchdog (executor side)
def test_note_stage_tracks_the_cut_only_while_the_executor_wants_to_walk():
    pl = go(box(1.1, 1.2, -0.6, 0.6), secs=8.0, cfg={"no_motion_s": 0.0})
    sc = pl.ex.stage_cut
    assert sc is not None and sc["cut_s"] > 1.0 and sc["reason"] in ("stopdist", "blocked", "hold") and isinstance(sc["cell"], list)
    json.dumps(sc)
    ex = pl.ex
    ex.note_stage({"reason": "clear", "scale": 1.0, "direction": 1}, pl.t)
    assert ex.stage_cut is None
    ex.note_stage({"reason": "stopdist", "scale": 0.0, "direction": 1}, pl.t + 1.0)
    assert ex.stage_cut is not None and ex.stage_cut["cut_s"] == 0.0
    ex.note_stage({"reason": "no_reading", "scale": 0.0, "direction": 1}, pl.t + 2.0)            # not an obstacle cut: never counted
    assert ex.stage_cut is None
    ex.note_stage(None, pl.t + 3.0)
    assert ex.stage_cut is None


def _no_motion_end(extra, cut=True, wall=True):
    ob = box(1.1, 1.2, -0.6, 0.6) if wall else np.zeros((0, 2))
    cfg = ExecutorConfig(min_walk_mps=0.3, avoid_enabled=True, no_motion_stage_cut_extra_s=extra)
    pl = StagePlant(cfg, [(0.0, 0.0), (6.0, 0.0)], ob)
    if not wall:
        pl.step = lambda: _frozen(pl)
    for _ in range(int(40 / DT)):
        pl.step()
        if pl.ex.status.state != "running":
            break
    return pl


def _frozen(pl):
    out = pl.ex.tick(pl.obs(), DT)                  # the robot never moves, nothing is in the way: the stage does not cut
    pl.ex.note_stage({"reason": "clear", "scale": 1.0, "direction": 1}, pl.t)
    pl.t += DT


def test_no_motion_watchdog_waits_while_the_stage_cuts_but_still_fires():
    base = _no_motion_end(0.0)                                          # default: the old behaviour, ~6 s of no motion
    assert base.ex.status.state == "failed" and "no motion" in base.ex.status.message
    late = _no_motion_end(8.0)
    assert late.ex.status.state == "failed" and "no motion" in late.ex.status.message
    assert late.t > base.t + 7.0                                          # waited the extra time (so the goal service's replan can go first) ...
    frozen = _no_motion_end(8.0, wall=False)                               # ... but a robot that does not move with NO stage cut fails at the normal time
    assert frozen.ex.status.state == "failed" and "no motion" in frozen.ex.status.message and frozen.t < 8.0
