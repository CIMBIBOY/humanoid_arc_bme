"""The real Mid-360 is mounted INVERTED (user report 2026-11-26): full mount rotation, consumers, a synthetic scan of the inverted lidar
(floor + boxes), the extrinsic round trip, the arm self-mask, the waist correction and the standing-scan floor check. numpy only."""
from __future__ import annotations

import math

import numpy as np
import pytest
import yaml

from humanoid_arc_bme.onboard.g1_layout import LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS, WAIST_JOINTS
from humanoid_arc_bme.onboard.manipulation import grasp_search as GS
from humanoid_arc_bme.onboard.paths import CONFIG_DIR
from humanoid_arc_bme.onboard.pipeline.interfaces import LocalizerEstimate, Pose
from humanoid_arc_bme.onboard.pipeline.perception.lidar import lidar_clearance
from humanoid_arc_bme.onboard.sensors import mounts as M
from humanoid_arc_bme.onboard.sensors.lidar_mount_check import MountGate, check_mount, floor_start_m
from humanoid_arc_bme.onboard.sensors.livox import LivoxSource, lidar_to_body
from humanoid_arc_bme.onboard.sensors.own_body import OwnBody
from humanoid_arc_bme.onboard.sensors.self_model import waist_correct
from humanoid_arc_bme.onboard.skills.door_frames import SensorMount, mounts_from_config, pelvis_from_lidar, torso_in_pelvis

H = 0.78                                   # pelvis height used for the robot (autonomy.yaml)
MOUNTS = M.load_mounts()
VFOV = MOUNTS.lidar_vfov_deg()


def _robot_pose(pitch=None, roll=None):
    f = MOUNTS.frame("mid360", "robot")
    x, y, z = f["xyz_pelvis"]
    return M.lidar_pose_from_mount((x, y, z + H), f["roll_deg"] if roll is None else roll,
                                   f["pitch_down_deg"] if pitch is None else pitch, f.get("yaw_deg", 0.0))


def scan(pose: Pose, boxes=(), vfov=VFOV, d_az=1.0, d_el=1.0, max_range=40.0):
    """Ray-cast a Mid-360-like pattern (all azimuths, elevations vfov in the SENSOR frame) from the true `pose` against the floor z = 0 and
    axis-aligned boxes ((lo xyz), (hi xyz)) in the ground-referenced body frame. Returns hits in the SENSOR frame (as the driver gives)."""
    R, t = pose.rotation_matrix(), np.asarray(pose.position, float)
    el = np.radians(np.arange(vfov[0], vfov[1] + 1e-9, d_el))
    az = np.radians(np.arange(0.0, 360.0, d_az))
    E, A = np.meshgrid(el, az)
    ds = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    d = ds @ R.T
    s = np.full(len(d), np.inf)
    down = d[:, 2] < -1e-9
    s[down] = -t[2] / d[down, 2]
    for lo, hi in boxes:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - t) / d, (hi - t) / d
        tmin = np.nanmax(np.minimum(t1, t2), axis=1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=1)
        hit = (tmax >= tmin) & (tmin > 0)
        s = np.where(hit & (tmin < s), tmin, s)
    ok = np.isfinite(s) & (s <= max_range) & (s >= 0.1)
    p_body = t + d[ok] * s[ok, None]
    return (p_body - t) @ R                                   # body -> sensor frame (R^T applied to row vectors)


def box_ahead(x0, h, y=0.0, depth=0.2, width=0.3):
    return ((x0, y - width / 2, 0.0), (x0 + depth, y + width / 2, h))


# ------------------------------------------------------------------------------------------------------------------- (1) mount rotation
def test_mount_rotation_convention_and_inverted_axes():
    R = M.mount_rotation(180.0, 2.3, 0.0)
    a = math.radians(2.3)
    assert np.allclose(R[:, 0], [math.cos(a), 0.0, -math.sin(a)], atol=1e-12)     # x still forward, 2.3 deg down
    assert R[1, 1] == pytest.approx(-1.0) and R[2, 2] < -0.99                      # y right, z DOWN: upside down
    assert np.allclose(M.mount_rotation(0.0, 2.3, 0.0), M.link_rotation_for_pitch(2.3))   # pitch only = the old rotation
    Y = M.mount_rotation(0.0, 0.0, 90.0)
    assert np.allclose(Y @ [1, 0, 0], [0, 1, 0], atol=1e-12)                       # yaw left positive
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and np.linalg.det(R) == pytest.approx(1.0)


def test_frames_robot_override_and_sim_unchanged():
    sim, rob = MOUNTS.frame("mid360"), MOUNTS.frame("mid360", "robot")
    assert sim.get("roll_deg", 0.0) == 0.0 and "robot" not in sim                 # the simulator builds its (upright asset) frame from this
    assert rob["roll_deg"] == 180.0 and rob["pitch_down_deg"] == sim["pitch_down_deg"] and rob["tag"] == "USER-REPORTED"
    ps = MOUNTS.lidar_pose("sim")
    a = math.radians(2.3)
    assert np.allclose(ps.quat, (math.cos(a / 2), 0.0, math.sin(a / 2), 0.0), atol=1e-12)   # backward compatible (old formula)
    pr = MOUNTS.lidar_pose("robot")
    assert np.allclose(pr.rotation_matrix(), M.mount_rotation(180.0, 2.3, 0.0), atol=1e-9)
    over = MOUNTS.autonomy_overrides("robot")["lidar"]
    assert over["roll_deg"] == 180.0 and over["mounts_where"] == "robot"
    assert MOUNTS.autonomy_overrides("sim")["lidar"]["roll_deg"] == 0.0
    with pytest.raises(ValueError):
        MOUNTS.frame("mid360", "moon")


def test_load_mounts_validates_roll_yaw_and_override_keys(tmp_path):
    raw = yaml.safe_load((CONFIG_DIR / "sensor_mounts.yaml").read_text())
    for patch, msg in (({"roll_deg": 270.0}, "roll_deg"), ({"robot": {"rol_deg": 180.0}}, "unknown robot override"),
                       ({"robot": {"yaw_deg": float("nan")}}, "yaw_deg")):
        r = yaml.safe_load(yaml.safe_dump(raw))
        r["frames"]["mid360"].update(patch)
        p = tmp_path / "m.yaml"
        p.write_text(yaml.safe_dump(r))
        with pytest.raises(ValueError, match=msg):
            M.load_mounts(p)


def test_autonomy_lidar_pose_uses_the_mount_file_with_the_roll():
    from humanoid_arc_bme.onboard.runtime.autonomy_main import lidar_pose, lidar_section_pose, load_config

    cfg = load_config(CONFIG_DIR / "autonomy.yaml")
    p = lidar_section_pose(cfg["lidar"], float(cfg["pelvis_height_m"]))
    assert np.allclose(p.rotation_matrix(), M.mount_rotation(180.0, 2.3, 0.0), atol=1e-9)
    assert p.position[2] == pytest.approx(0.4602 + float(cfg["pelvis_height_m"]))
    q = lidar_section_pose({"mount_xyz": [0, 0, 1.2], "pitch_down_deg": 10.0, "roll_deg": 180.0}, 0.78)
    assert np.allclose(q.rotation_matrix(), M.mount_rotation(180.0, 10.0, 0.0))
    assert np.allclose(lidar_pose((0, 0, 1), 10.0).rotation_matrix(), M.mount_rotation(0.0, 10.0, 0.0))   # old call unchanged
    with pytest.raises(ValueError):
        lidar_section_pose({"mount": "somewhere"}, 0.78)


def test_optical_pose_with_zero_roll_equals_the_old_camera_pose():
    from humanoid_arc_bme.onboard.pipeline.perception.sensing import camera_pose_from_mount

    a = camera_pose_from_mount((0.05, 0.0, 1.2), math.radians(47.6))
    b = M.optical_pose_from_mount((0.05, 0.0, 1.2), 0.0, 47.6, 0.0)
    assert np.allclose(a.rotation_matrix(), b.rotation_matrix(), atol=1e-9)


# ------------------------------------------------------------------------------------------------------------------- (3) round trips
def test_extrinsic_round_trip_body_lidar_body():
    pose = _robot_pose()
    rng = np.random.default_rng(0)
    body = rng.uniform(-3, 3, (500, 3))
    R, t = pose.rotation_matrix(), np.asarray(pose.position)
    sensor = (body - t) @ R
    assert np.allclose(lidar_to_body(sensor, pose), body, atol=1e-5)
    # a point straight above the sensor in its own frame is BELOW it in the body (upside down)
    up = lidar_to_body(np.array([[0.0, 0.0, 1.0]]), pose)[0]
    assert up[2] < t[2] - 0.99


def test_door_frames_lidar_mount_carries_the_roll_and_pelvis_from_lidar_round_trips():
    raw = yaml.safe_load((CONFIG_DIR / "sensor_mounts.yaml").read_text())
    m_rob, m_sim = mounts_from_config(raw), mounts_from_config(raw, "sim")
    assert m_rob["mid360"].roll_deg == 180.0 and m_sim["mid360"].roll_deg == 0.0
    R0, _ = m_rob["mid360"].in_pelvis((0.0, 0.0, 0.0))
    assert np.allclose(R0, M.mount_rotation(180.0, 2.3, 0.0), atol=1e-9)
    # DLIO publishes the (rolled) lidar frame: recover the pelvis with the waist turned
    waist = (0.2, 0.05, -0.15)
    R_pl, t_pl = m_rob["mid360"].in_pelvis(waist)
    yaw = 0.7
    R_op = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.0]])
    t_op = np.array([1.0, 2.0, 0.78])
    R_ol, t_ol = R_op @ R_pl, R_op @ t_pl + t_op
    est = LocalizerEstimate(1.0, Pose(tuple(t_ol), tuple(M.matrix_to_quat(R_ol))), (1e-4,) * 6, True)
    pp = pelvis_from_lidar(est, waist, m_rob["mid360"])
    assert (pp.x, pp.y, pp.z) == pytest.approx((1.0, 2.0, 0.78), abs=1e-6) and pp.yaw == pytest.approx(yaw, abs=1e-6)
    roll, pitch = pp.roll_pitch()
    assert abs(roll) < 1e-6 and abs(pitch) < 1e-6
    # the same estimate read with the UPRIGHT mount: the pelvis would come out upside down (why the roll must be configured)
    bad = pelvis_from_lidar(est, waist, SensorMount(m_rob["mid360"].xyz_pelvis, 2.3))
    assert abs(abs(bad.roll_pitch()[0]) - math.pi) < 0.1


def test_door_runner_default_lidar_mount_is_inverted():
    from humanoid_arc_bme.onboard.skills import door_runner as DR

    src = open(DR.__file__).read()
    assert "SensorMount((-0.0037, 0.0, 0.4602), 2.3, 180.0)" in src


# ------------------------------------------------------------------------------------------------------------------- (3) synthetic scan
def test_inverted_lidar_sees_the_floor_and_low_boxes_upright_does_not():
    pose = _robot_pose()
    boxes = [box_ahead(1.20, 0.30), box_ahead(1.20, 0.10, y=-1.2)]                  # 0.3 m in the corridor, 0.1 m off to the right
    body = lidar_to_body(scan(pose, boxes), pose).astype(float)
    res = lidar_clearance(body, None, near_x=(0.95, 1.65), h_min=0.05)
    assert res.ok and res.near_observed and res.near_coverage >= 0.8                   # floor in front observed from ~0.95 m
    assert res.distance == pytest.approx(1.20, abs=0.03)                               # the 0.3 m box
    small = body[(np.abs(body[:, 1] + 1.2) < 0.15) & (body[:, 0] > 1.15) & (body[:, 0] < 1.45)]
    assert (small[:, 2] > 0.05).sum() >= 3                                             # the 0.1 m box is hit too (above 5 cm)
    # floor visible at range all around (front, side, back)
    floor = body[np.abs(body[:, 2]) < 0.02]
    for ang in (0.0, 90.0, 180.0, -90.0):
        sel = np.abs((np.degrees(np.arctan2(floor[:, 1], floor[:, 0])) - ang + 180) % 360 - 180) < 5
        assert sel.sum() > 20 and np.hypot(floor[sel, 0], floor[sel, 1]).min() < 1.2
    # the old upright mount: no near-field floor, and the 0.3 m box at 1.2 m is not seen
    up = M.lidar_pose_from_mount(pose.position, 0.0, 2.3, 0.0)
    bu = lidar_to_body(scan(up, boxes), up).astype(float)
    ru = lidar_clearance(bu, None, near_x=(0.95, 1.65), h_min=0.05)
    assert not ru.near_observed and math.isinf(ru.distance)


def test_old_near_band_can_never_be_observed_with_the_inverted_mount():
    pose = _robot_pose()
    body = lidar_to_body(scan(pose), pose).astype(float)
    assert not lidar_clearance(body, None, near_x=(0.3, 1.2)).near_observed           # the old default band: always "unobserved"
    assert lidar_clearance(body, None, near_x=(0.95, 1.65)).near_observed


def test_floor_start_geometry_and_the_configured_band():
    inv = floor_start_m(_robot_pose(), VFOV)
    assert 0.8 < inv < 0.95
    assert floor_start_m(_robot_pose(roll=0.0), VFOV) > 5.0                            # upright: "almost no floor"
    cfg = yaml.safe_load((CONFIG_DIR / "autonomy.yaml").read_text())
    nx = cfg["runner"]["lidar_near_x"]
    assert nx[0] >= inv and nx[1] - nx[0] >= 0.5                                       # the shipped band starts where the floor is seen


def test_overhead_is_the_new_blind_zone():
    pose = _robot_pose()
    beam = ((1.0, -1.0, 1.90), (1.2, 1.0, 2.0))                                        # a door frame top 1.9 m up, 1 m ahead
    body = lidar_to_body(scan(pose, [beam]), pose).astype(float)
    assert not ((body[:, 2] > 1.85) & (body[:, 0] < 1.3)).any()                        # not seen by the inverted mount
    up = M.lidar_pose_from_mount(pose.position, 0.0, 2.3, 0.0)
    bu = lidar_to_body(scan(up, [beam]), up).astype(float)
    assert ((bu[:, 2] > 1.85) & (bu[:, 0] < 1.3)).sum() > 3                            # the upright one did


# ------------------------------------------------------------------------------------------------------------------- self mask + waist
def _joints(reach=True):
    j = {n: 0.0 for n in WAIST_JOINTS + LEFT_ARM_JOINTS}
    for n, v in zip(RIGHT_ARM_JOINTS, GS.SONIC_ARM_DEFAULT):
        j[n] = v
    for n, v in zip(LEFT_ARM_JOINTS, (0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0)):
        j[n] = v
    if reach:
        j["right_shoulder_pitch_joint"], j["right_elbow_joint"] = -1.0, 0.3              # right arm forward
    return j


def test_inverted_lidar_sees_the_hand_and_the_arm_mask_removes_only_the_arm():
    body = OwnBody()
    tr = body.tracker()
    tr.update(_joints(), H, 0.0)
    shapes = tr.update(_joints(), H, 0.1)
    ends = np.vstack([shapes.a, shapes.b])
    tip = ends[np.argmax(ends[:, 0] - 100.0 * (ends[:, 2] < 0.3))]                      # the capsule end that reaches farthest forward (not a foot)
    assert tip[0] > 0.3                                                                # the hand reaches forward
    pose = _robot_pose()
    hand_box = (tuple(tip - 0.04), tuple(tip + 0.04))
    cloud = lidar_to_body(scan(pose, [hand_box, box_ahead(1.2, 0.3)], d_az=0.5, d_el=0.5), pose).astype(float)
    near_hand = np.linalg.norm(cloud - tip, axis=1) < 0.07
    assert near_hand.sum() > 3                                                         # the inverted lidar does see the hand
    keep = ~shapes.mask(cloud)
    assert not (keep & near_hand).any()
    box = (cloud[:, 0] > 1.15) & (cloud[:, 2] > 0.1)
    assert box.sum() > 3 and keep[box].all()                                           # the obstacle stays


def test_waist_correction_restores_the_floor():
    waist = (0.0, 0.0, 0.17)                                                           # leaning forward 0.17 rad (door "look" leans back)
    Rq, tq = torso_in_pelvis(waist)
    R0, t0 = torso_in_pelvis((0.0, 0.0, 0.0))
    nominal = _robot_pose()
    Rn, tn = nominal.rotation_matrix(), np.asarray(nominal.position)
    h = np.array([0.0, 0.0, H])
    R_true = Rq @ R0.T @ Rn                                                            # the lidar really turned with the torso
    t_true = Rq @ R0.T @ (tn - h - t0) + tq + h
    true_pose = Pose(tuple(t_true), tuple(M.matrix_to_quat(R_true)))
    sensor = scan(true_pose)
    naive = lidar_to_body(sensor, nominal).astype(float)                               # LivoxSource: waist-at-zero extrinsic
    fixed = waist_correct(naive, waist, H)
    far = np.hypot(fixed[:, 0], fixed[:, 1]) > 1.5
    assert np.abs(fixed[far, 2]).max() < 0.02                                          # the floor is flat again
    assert np.abs(naive[far, 2]).max() > 0.2                                           # uncorrected: floor lifted into the obstacle band
    assert np.allclose(waist_correct(naive, (0, 0, 0), H), naive)


def test_runner_config_and_the_robot_yaml_load():
    from humanoid_arc_bme.onboard.pipeline.runner_config import RunnerConfig, _validate_cfg

    _validate_cfg(RunnerConfig(lidar_near_x=(0.95, 1.65), lidar_waist_correct=True))
    for bad in (dict(lidar_near_x=(1.0, 0.5)), dict(lidar_self_radius_m=-0.1), dict(lidar_waist_correct=1)):
        with pytest.raises(ValueError):
            _validate_cfg(RunnerConfig(**bad))
    from humanoid_arc_bme.onboard.runtime.autonomy_main import build_stack, load_config

    cfg = load_config(CONFIG_DIR / "autonomy.yaml")
    from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics

    cfg.pop("door", None)
    st = build_stack(cfg, semantics=NullSemantics())
    rc = st.runner.cfg
    assert tuple(rc.lidar_near_x) == (0.95, 1.65) and rc.lidar_waist_correct is True


# ------------------------------------------------------------------------------------------------------------------- (4) floor check
def test_mount_check_passes_with_the_true_extrinsic_and_reports_errors():
    cfg = _robot_pose()
    assert check_mount(scan(cfg), cfg).ok
    # The unit really points 3.5 deg further down than configured (2.3 deg, sensor_mounts.yaml since af916be). It was 5.3 = exactly the 3.0 deg
    # tolerance: whether that is "ok" (|err| <= tol) depended on the last bit of the float, so the test failed without any code change.
    r = check_mount(scan(_robot_pose(pitch=5.8)), cfg)
    assert not r.ok and r.pitch_down_err_deg == pytest.approx(3.5, abs=0.3) and "pitch" in r.why
    r = check_mount(scan(_robot_pose(roll=180.0 - 4.0)), cfg)                          # rolled 4 deg
    assert not r.ok and abs(r.roll_err_deg) == pytest.approx(4.0, abs=0.4) and "roll" in r.why
    r = check_mount(scan(_robot_pose(roll=178.5)), cfg)                                # 1.5 deg: within the 3 deg tolerance
    assert r.ok and abs(r.roll_err_deg) == pytest.approx(1.5, abs=0.3)


def test_mount_check_catches_an_inverted_upright_mix_up_and_a_wrong_height():
    upright_cfg = _robot_pose(roll=0.0)
    r = check_mount(scan(_robot_pose()), upright_cfg)                                  # configured upright, really inverted
    assert not r.ok and "no floor below" in r.why and r.flip_fits
    lo = _robot_pose()
    wrong_h = Pose((lo.position[0], lo.position[1], lo.position[2] + 0.15), lo.quat)
    r = check_mount(scan(lo), wrong_h)
    assert not r.ok and r.height_err_m == pytest.approx(0.15, abs=0.02)


def test_livox_source_withholds_scans_until_the_floor_check_passes():
    from test_sensors import FakeNode, cloud_from_xyz

    pose = _robot_pose()
    good, bad = scan(pose).astype(np.float32), scan(_robot_pose(pitch=8.0)).astype(np.float32)
    node = FakeNode()
    gate = MountGate(pose, passes_needed=2)
    src = LivoxSource(pose, node=node, clock=lambda: 1.0, mount_gate=gate)
    cb = node.subs[0][2]
    cb(cloud_from_xyz(bad))
    assert src.latest() is None and not gate.passed and "pitch" in gate.last.why
    cb(cloud_from_xyz(good))
    assert src.latest() is None                                                        # one pass is not enough
    cb(cloud_from_xyz(good))
    assert gate.passed and src.latest() is not None
    cb(cloud_from_xyz(bad))
    assert src.latest() is not None                                                    # a start-up check: stays open once passed


def test_build_autonomy_puts_a_mount_gate_on_the_real_livox(monkeypatch):
    from humanoid_arc_bme.onboard.runtime import autonomy_main as AM
    from humanoid_arc_bme.onboard.sensors import livox

    made = {}

    class Spy:
        def __init__(self, pose, topic="/livox/lidar", mount_gate=None, **kw):
            made.update(pose=pose, gate=mount_gate)

    monkeypatch.setattr(livox, "LivoxSource", Spy)
    cfg = AM.load_config(CONFIG_DIR / "autonomy.yaml")
    cfg["lidar"]["enabled"] = True
    try:
        AM.build_autonomy(None, cfg, camera=object(), localizer=object())                # may fail later (no runtime): the lidar is built first
    except Exception:  # noqa: BLE001
        pass
    assert isinstance(made.get("gate"), MountGate)
    assert np.allclose(made["pose"].rotation_matrix(), M.mount_rotation(180.0, 2.3, 0.0), atol=1e-9)
