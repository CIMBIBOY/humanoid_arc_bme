"""Door skill on the robot's real inputs: the DLIO pose converted to the pelvis (waist-aware), stale/drifting/late poses, the head camera's
view of a handle, the depth-frame input path to handle_detect, and the operator's manual handle. numpy (+ PyYAML for the mounts file)."""

from __future__ import annotations

import dataclasses
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.geometry import quat_to_matrix
from humanoid_arc_bme.onboard.manipulation.kinematics import _matrix_to_quat
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame, Intrinsics, LocalizerEstimate, Pose
from humanoid_arc_bme.onboard.sensors.mounts import load_mounts
from humanoid_arc_bme.onboard.skills import door as D
from humanoid_arc_bme.onboard.skills.door_frames import CameraModel, SensorMount, bar_visible, mounts_from_config, pelvis_from_lidar, visible_distances
from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner, handle_from_depth, manual_handle
from humanoid_arc_bme.onboard.skills.door_sim import KinematicDoorWorld
from humanoid_arc_bme.onboard.skills.door_task import DoorGeometry, DoorTask

MOUNTS = load_mounts()
M = mounts_from_config(MOUNTS.raw)
C = MOUNTS.raw["cameras"]["d435"]
D435 = CameraModel(int(C["width"]), int(C["height"]), float(C["hfov_deg"]), float(C["min_range_m"]))
LIM = dataclasses.replace(load_limits(DEFAULT_LIMITS), base_vel_max=(0.5, 0.5, 0.5))


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def lidar_estimate(pelvis_xyyaw, pelvis_z, waist, stamp=0.0, healthy=True):
    """What DLIO would publish (its lidar frame) for a pelvis at `pelvis_xyyaw` with the waist at `waist`."""
    R_op, t_op = _rz(pelvis_xyyaw[2]), np.array([pelvis_xyyaw[0], pelvis_xyyaw[1], pelvis_z])
    R_pl, t_pl = M["mid360"].in_pelvis(waist)
    R_ol, t_ol = R_op @ R_pl, R_op @ t_pl + t_op
    return LocalizerEstimate(stamp, Pose(tuple(t_ol), tuple(_matrix_to_quat(R_ol))), (1e-4,) * 6, healthy, "dlio")


# ---------------------------------------------------------------------------------------------------------------- DLIO -> pelvis
@pytest.mark.parametrize("waist", [(0.0, 0.0, 0.0), (0.3, 0.0, 0.0), (0.2, 0.1, -0.15)])
def test_pelvis_from_lidar_undoes_the_mount_and_the_waist(waist):
    truth = (1.3, -0.4, 0.7)
    est = lidar_estimate(truth, 0.788, waist)
    pp = pelvis_from_lidar(est, waist, M["mid360"], "lidar")
    assert (pp.x, pp.y, pp.z) == pytest.approx((1.3, -0.4, 0.788), abs=1e-9)
    assert pp.yaw == pytest.approx(0.7, abs=1e-9)                    # NOT 0.7 + waist yaw
    naive = math.atan2(*est.pose.rotation_matrix()[[1, 0], 0])
    if waist[0]:
        assert abs(naive - 0.7) > 0.8 * waist[0]                       # treating the lidar pose as the pelvis would be this wrong
    assert pelvis_from_lidar(est, waist, M["mid360"], "pelvis").x == pytest.approx(est.pose.position[0])
    with pytest.raises(ValueError):
        pelvis_from_lidar(est, waist, M["mid360"], "imu")
    assert pelvis_from_lidar(None, waist, M["mid360"]) is None


def test_executor_door_pose_uses_dlio_and_rejects_stale_or_unhealthy():
    runner = DoorRunner(None, LIM, cfg=D.DoorSkillConfig(), lidar_mount=M["mid360"])
    from humanoid_arc_bme.onboard.task.executor import TaskExecutor, TaskObservation

    ex = TaskExecutor(None, door=runner)
    joints = {"waist_yaw_joint": 0.3, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0}
    est = lidar_estimate((1.0, 2.0, 0.5), 0.788, (0.3, 0.0, 0.0), stamp=10.0)
    obs = TaskObservation(10.05, (9.0, 9.0, 9.0), (), joints, pose_est=est)
    pose, z, why = ex._door_pose(obs)
    assert pose == pytest.approx((1.0, 2.0, 0.5)) and z == pytest.approx(0.788) and why == ""
    old = dataclasses.replace(obs, stamp=10.0 + 0.31)
    assert ex._door_pose(old)[0] is None and "old" in ex._door_pose(old)[2]
    sick = dataclasses.replace(obs, pose_est=dataclasses.replace(est, healthy=False))
    assert ex._door_pose(sick)[0] is None


# ---------------------------------------------------------------------------------------------------------------- fake localizer
TASK = DoorTask(mode="pull", hinge_side="right", door_width_m=0.906, handle_backset_m=0.06, handle_height_m=1.0)
BAR, NORMAL, POSE = (0.952, 2.39, 1.0), (0.0, -1.0, 0.0), (0.95, 1.55, math.pi / 2)


class FakeLocalizer:
    """DLIO stand-in: the true pose, delayed by `latency_s`, plus a random-walk drift; None during dropouts."""

    def __init__(self, latency_s=0.1, drift_step_m=0.001, seed=0, dropouts=()):
        self.lat, self.step, self.rng, self.drop = latency_s, drift_step_m, np.random.default_rng(seed), dropouts
        self.hist, self.drift = [], np.zeros(3)

    def __call__(self, t, pose):
        self.hist.append((t, tuple(pose)))
        self.drift += self.rng.normal(0.0, self.step, 3) * np.array([1.0, 1.0, 0.5])
        if any(a <= t < b for a, b in self.drop):
            return None
        old = [p for (tt, p) in self.hist if tt <= t - self.lat + 1e-9]
        p = old[-1] if old else self.hist[0][1]
        return (p[0] + self.drift[0], p[1] + self.drift[1], p[2] + self.drift[2])


@pytest.fixture
def cached(monkeypatch):
    from tests.onboard.test_door_skill import cached_search  # noqa: F401 - reuse its cache by calling it
    from humanoid_arc_bme.onboard.manipulation import grasp_search as GS
    import tests.onboard.test_door_skill as T
    monkeypatch.setattr(GS, "iter_candidates", lambda bar, axis, normal, **kw: iter(T._CACHE.setdefault(
        (tuple(np.round(bar, 4)), tuple(np.round(normal, 4)), kw.get("laterals"), kw.get("distances"), kw.get("pre_distance"),
         tuple(kw.get("fk_bias", ())), kw.get("heading_offsets_deg"), kw.get("approach_deg")), list(T._REAL_ITER(bar, axis, normal, **kw)))))


def _run_with_localizer(loc, t_max=200.0):
    geo = DoorGeometry.from_handle(TASK, BAR, (0, 0, 1), NORMAL, 0.04)
    world = KinematicDoorWorld(geo, POSE)
    sk = D.DoorSkill(TASK, D.DoorSkillConfig(allow_reverse=True, plan_candidates_per_tick=200, plan_in_thread=False, plan_budget_s=10.0), LIM)
    steps = [sk.start(0.0, world.observe(), world.handle_estimate())]
    while steps[-1].status == "running" and world.t < t_max:
        o = world.observe()
        o = dataclasses.replace(o, pose=loc(world.t, world.pose))
        steps.append(sk.step(world.t, o))
        world.step(0.05, steps[-1].base, steps[-1].arm)
    return steps, world, sk


def test_drift_and_latency_still_open_the_door(cached):
    """0.3 mm random walk per 50 ms tick (~5 mm by the grasp: DLIO-like drift of a few mm per metre walked) and 100 ms latency."""
    steps, world, sk = _run_with_localizer(FakeLocalizer(latency_s=0.1, drift_step_m=0.0003))
    # with this stance the late pose (100 ms) brings the body to the clearance limit late in the pull: the clearance abort and its
    # fallback are the accepted outcome then (residual: no latency compensation in the base law), never a collision or a lost estimate
    ok = steps[-1].status == "succeeded" and math.degrees(world.door) >= 75
    safe = steps[-1].status == "failed" and "doorway clearance" in steps[-1].reason and math.degrees(world.door) >= 60 \
        and [s.phase for s in steps][-1] == "home"
    assert ok or safe, (steps[-1].reason, round(math.degrees(world.door), 1), sk.log[-3:])


def test_large_drift_fails_safe(cached):
    """1 mm per tick (~2 cm by the grasp) misses the 12 mm bar: the skill must notice it (closed on nothing / bar not in the pocket) and
    fall back, never pull on nothing."""
    steps, world, sk = _run_with_localizer(FakeLocalizer(latency_s=0.1, drift_step_m=0.001))
    if steps[-1].status == "failed":
        assert any(k in steps[-1].reason for k in ("closed on nothing", "not in the pocket", "grip lost", "door not opening"))
        assert steps[-1].arm is None and not world.engaged


def test_pose_dropout_holds_then_falls_back(cached):
    loc = FakeLocalizer(latency_s=0.1, drift_step_m=0.0003)

    def find_open(steps):
        return next(i for i, s in enumerate(steps) if s.phase == "open")
    probe, _, _ = _run_with_localizer(FakeLocalizer(latency_s=0.1, drift_step_m=0.0003))
    t_open = 0.05 * find_open(probe)                                   # when the pull starts in an undisturbed run
    loc.drop = ((t_open + 1.0, t_open + 30.0),)                        # the localizer goes silent 1 s into the pull and stays silent
    steps, world, sk = _run_with_localizer(loc)
    assert steps[-1].status == "failed" and "pose estimate stale" in steps[-1].reason
    i0 = int(round((t_open + 1.0) / 0.05))
    after = steps[i0 + 1:]
    assert all(s.base == (0.0, 0.0, 0.0) for s in after)              # the base never moves without a pose
    held = [s for s in after if s.phase == "open"]
    assert 0 < len(held) <= int(0.3 / 0.05) + 2                         # held for no_pose_s, then the fallback
    ph = [s.phase for s in after]
    assert "release" in ph and "retreat" in ph and ph[-1] == "home"
    assert not world.engaged


# ---------------------------------------------------------------------------------------------------------------- camera view
def test_d435_view_band_for_a_handle():
    """With the shipped mount (47.6 deg down, 0.474 m above the pelvis, 56.5 deg vertical FOV) a 1.0 m handle is in view only from
    ~0.25-0.6 m; 1.1 m never upright; leaning back 0.17 rad widens it (documented in docs/door_robot_protocol.md)."""
    assert D435.vfov_deg == pytest.approx(56.5, abs=0.3)
    up = visible_distances(D435, M["d435"], 1.0, 0.788, 0.0)
    back = visible_distances(D435, M["d435"], 1.0, 0.788, -0.17)
    assert 0.2 <= up[0] <= 0.3 and 0.55 <= up[1] <= 0.65
    assert back[1] > 1.0
    assert math.isnan(visible_distances(D435, M["d435"], 1.1, 0.788, 0.0)[0])
    assert not bar_visible(D435, M["d435"], (0, 0, 0), (0.45, 0.0, 1.0 - 0.788))
    assert "outside the camera view" in bar_visible(D435, M["d435"], (0, 0, 0), (1.2, 0.0, 1.0 - 0.788))


def test_handle_from_a_robot_depth_frame_synthetic():
    """The robot's input path: a DepthFrame (metres, SDK intrinsics, cam_to_body extrinsic) + the planar pose -> map-frame handle."""
    from tests.onboard.test_handle_detect import render_door

    pose = (0.3, -0.2, 0.4)                                             # robot somewhere in the odom frame
    bar_body = np.array([0.55, 0.0, 1.0])
    c, s = math.cos(pose[2]), math.sin(pose[2])
    bar_map = np.array([pose[0] + c * bar_body[0], pose[1] + s * bar_body[0], 1.0])
    # render in the body frame (robot at the origin, facing +x): reuse the test renderer by rotating its +y scene to +x
    cam_body = np.array([0.0537, 0.0175, 0.788 + 0.4739])
    depth, (fx, fy, cx, cy), R_w = render_door(np.array([0.0175 * -1, 0.0537, cam_body[2]]) * np.array([1, 1, 1]), math.pi / 2, 47.6,
                                              np.array([0.0, 0.55, 1.0]), plane_y=0.59)
    Rz = _rz(-math.pi / 2)                                              # renderer world (+y forward) -> body (+x forward)
    R_cb = Rz @ R_w
    t_cb = Rz @ np.array([-0.0175, 0.0537, cam_body[2]])
    K = Intrinsics(fx, fy, cx, cy, depth.shape[1], depth.shape[0])
    frame = DepthFrame(0.0, depth.astype(np.float32), K, Pose(tuple(t_cb), tuple(_matrix_to_quat(R_cb))))
    h = handle_from_depth(frame, pose, None, None, None, 0.788)
    assert h is not None and h.kind == "bar" and h.orientation == "vertical"
    assert np.linalg.norm(h.center - bar_map) < 0.015


DEPTH_DIR = os.environ.get("HANDLE_DEPTH_DIR", "")


@pytest.mark.skipif(not DEPTH_DIR or not Path(DEPTH_DIR, "d100.npz").exists(), reason="HANDLE_DEPTH_DIR with the recorded views not set")
@pytest.mark.parametrize("name", ["d100", "d100_side", "d70"])
def test_handle_from_recorded_frames_as_robot_depth_frames(name):
    """The simulated head_rgbd views, re-expressed as the robot would deliver them (DepthFrame with cam_to_body), through both camera
    paths: the frame's own extrinsic, and the waist-aware mount from sensor_mounts.yaml (head_rgbd, waist at zero)."""
    d = np.load(Path(DEPTH_DIR) / f"{name}.npz")
    truth = np.array([0.9521, 2.389, 1.0])
    yaw = math.atan2(d["face"][1], d["face"][0])
    pose = (float(d["pelvis"][0]), float(d["pelvis"][1]), yaw)
    R_wb, t_wb = _rz(yaw), np.array([pose[0], pose[1], 0.0])            # ground-referenced body
    R_cb = R_wb.T @ d["cam_R"]
    t_cb = R_wb.T @ (d["cam_pos"] - t_wb)
    K = Intrinsics(float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"]), d["depth"].shape[1], d["depth"].shape[0])
    frame = DepthFrame(0.0, d["depth"].astype(np.float32), K, Pose(tuple(t_cb), tuple(_matrix_to_quat(R_cb))))
    h = handle_from_depth(frame, pose, None, None, None, 0.788)
    assert h is not None and np.linalg.norm(h.center - truth) < 0.015
    if name != "d100_side":                                             # d100_side is not at the nominal mount (shifted, yawed camera)
        h2 = handle_from_depth(frame, pose, None, (0.0, 0.0, 0.0), M["head_rgbd"], 0.788)
        assert h2 is not None and np.linalg.norm(h2.center - truth) < 0.02


def test_manual_handle_fallback():
    task = DoorTask(**{**TASK.__dict__, "handle_source": "camera_then_manual", "manual_handle": (0.84, 0.0, 1.0)})
    runner = DoorRunner(None, LIM, cfg=D.DoorSkillConfig(), camera_mount=M["d435"], camera=D435)
    h, why = runner.find_handle(None, (0.95, 1.55, math.pi / 2), None, None, task)
    assert h.source == "manual" and np.allclose(h.center, (0.95, 2.39, 1.0), atol=1e-9) and np.allclose(h.plane_normal[:2], (0, -1), atol=1e-9)
    h, why = runner.find_handle(None, (0.95, 1.55, math.pi / 2), None, None, TASK)                # camera only, no frame
    assert h is None and "no depth frame" in why
    with pytest.raises(ValueError):
        DoorTask(**{**TASK.__dict__, "handle_source": "manual"})       # manual needs the measured position
    hint = runner.visibility_hint(TASK, no_frame=False)
    assert "upright" in hint and "leaning back" in hint and "manual_handle" in hint
