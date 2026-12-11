"""sensors/own_body: the one own-body model of every guard. Geometry from the link meshes, pose from the measured joints, growth with hand
speed x latency, the held object; and the property that matters: the robot's own arms in pick poses and a held mug read CLEAR on the
footprint guard (depth + lidar), while a real box 0.3 m ahead of the forward arm is still seen."""
from __future__ import annotations

import json
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, MOTOR_JOINTS, RIGHT_HAND_JOINTS
from humanoid_arc_bme.onboard.manipulation.kinematics import DEFAULT_TOOL_OFFSET, G1ArmKinematics
from humanoid_arc_bme.onboard.nav.footprint_guard import FootprintConfig, FootprintGuard
from humanoid_arc_bme.onboard.sensors.own_body import GEOMETRY, UNMEASURED_FINGER_M, BodyShapes, OwnBody, OwnBodyConfig, link_poses
from tests.onboard._body_cloud import ARMS_DOWN, PELVIS_H, PICK, TABLE, body, cylinder_surface, pose, shapes, surface_points

MUG = (0.04, 0.10)                                  # radius, height of a mug


# ------------------------------------------------------------------------------------------------------------------- geometry and pose
def test_geometry_table_comes_from_the_meshes_and_has_sane_radii():
    d = json.load(open(GEOMETRY))
    rows = d["capsules"]
    links = {r["link"] for r in rows}
    for need in ("pelvis", "torso_link", "left_knee_link", "right_ankle_roll_link", "left_elbow_link", "right_wrist_yaw_link",
                 "left_hand_index_1_link", "right_hand_thumb_2_link"):
        assert need in links, need
    r = np.array([x["r"] for x in rows])
    assert 0.01 <= r.min() and r.max() <= 0.13, (r.min(), r.max())
    assert 80 <= len(rows) <= 140


def test_forward_kinematics_matches_the_g1_usd_at_the_default_pose():
    """Link positions read from Unitree's USD (pelvis at the origin) with all joints 0."""
    P = link_poses(ARMS_DOWN)
    for link, want in (("torso_link", (-0.0040, 0.0, 0.0440)), ("left_wrist_yaw_link", (0.1998, 0.1487, 0.0952)),
                       ("left_ankle_roll_link", (0.0, 0.1185, -0.7569)), ("right_elbow_link", (0.0158, -0.1468, 0.1052))):
        assert np.allclose(P[link][1], want, atol=2e-4), link


def test_tool_point_agrees_with_the_arm_kinematics_up_to_the_urdf_root_offset():
    """G1ArmKinematics measures from the URDF root (the file's imu_joint puts the pelvis 0.044 m above it); the own-body frame is the pelvis
    link of Unitree's USD, so the two differ by exactly that constant."""
    b = body()
    j = pose(waist_yaw_joint=0.2, right_shoulder_pitch_joint=-1.2, right_elbow_joint=1.0, right_wrist_yaw_joint=0.3)
    tool = b.capsules(j, 0.0)[4]["right"]
    k = G1ArmKinematics("right", use_waist=True, margin_rad=0.0)
    names = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") + tuple(n for n in MOTOR_JOINTS if n.startswith("right_") and "_hand_" not in n and "hip" not in n and "knee" not in n and "ankle" not in n)
    ik_tool = k._chain(np.array([j[n] for n in names]))[1]
    assert np.allclose(ik_tool - tool, (-0.0039635, 0.0, 0.044), atol=1e-4)
    assert tuple(DEFAULT_TOOL_OFFSET) == (0.10, 0.0, 0.0)


def test_links_with_a_missing_joint_are_left_out_not_guessed_and_missing_fingers_widen_the_fingers():
    b = body()
    full = b.tracker().update(ARMS_DOWN, PELVIS_H, 0.0)
    j = dict(ARMS_DOWN)
    del j["left_elbow_joint"]
    part = b.tracker().update(j, PELVIS_H, 0.0)
    assert part is not None and 0 < len(full.r) - len(part.r) < len(full.r) / 2                  # the left forearm and hand are not masked
    assert len(b.tracker().update({}, PELVIS_H, 0.0).r) == 4                                     # no joints: the pelvis alone, which needs none
    assert b.tracker().update({n: 0.0 for n in MOTOR_JOINTS if "left_" in n or "waist" in n}, PELVIS_H, 0.0) is not None
    assert b.capsules(dict(ARMS_DOWN, left_knee_joint=float("nan")), PELVIS_H)[3].sum() < len(full.r)      # a NaN joint counts as missing
    with_fingers = dict(ARMS_DOWN, **{n: 0.0 for n in LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS})
    wide, tight = b.capsules(ARMS_DOWN, PELVIS_H)[2], b.capsules(with_fingers, PELVIS_H)[2]
    assert np.isclose((wide - tight).max(), UNMEASURED_FINGER_M) and np.isclose((wide - tight).min(), 0.0)


# ------------------------------------------------------------------------------------------------------------------- growth with speed
def test_shapes_grow_with_speed_times_latency_and_not_without_a_speed():
    cfg = OwnBodyConfig(margin_m=0.02, latency_s=0.1, max_dilation_m=0.2, max_dt_s=0.5)
    b = body(cfg)
    still = shapes(PICK, cfg)[1]
    t = b.tracker()
    first = t.update(PICK, PELVIS_H, 0.0)
    assert np.allclose(first.r, still.r)                                         # no previous state: no growth (and the margin is in)
    moved = dict(PICK, right_shoulder_pitch_joint=-0.9 + 0.5)                    # the right arm swings 0.5 rad in 0.2 s
    fast = t.update(moved, PELVIS_H, 0.2)
    grew = fast.r - b.capsules(moved, PELVIS_H)[2]
    assert grew.max() > 0.02 + 0.05 and grew.max() <= 0.02 + 0.2 + 1e-9          # hand-speed x latency, under the cap
    assert np.isclose(grew.min(), 0.02)                                          # a link that did not move only has the margin
    gap = t.update(moved, PELVIS_H, 5.0)                                         # a 4.8 s gap: speed unknown, no growth
    assert np.allclose(gap.r - b.capsules(moved, PELVIS_H)[2], 0.02)
    same = t.update(moved, PELVIS_H, 5.0)                                        # the same instant twice does not divide by zero
    assert np.allclose(same.r, gap.r)


def test_a_fast_hand_is_still_masked_where_it_was_when_the_frame_was_taken():
    """The frame is taken 0.1 s before the joint state it is paired with: the hand was 0.1 s x 1.5 m/s = 0.15 m back."""
    cfg = OwnBodyConfig(margin_m=0.02, latency_s=0.1, max_dilation_m=0.2, max_dt_s=0.5)
    b = body(cfg)
    j0, j1 = pose(right_shoulder_pitch_joint=-1.0, right_elbow_joint=0.8), pose(right_shoulder_pitch_joint=-1.45, right_elbow_joint=0.8)
    t = b.tracker()
    t.update(j0, PELVIS_H, 0.0)
    sh = t.update(j1, PELVIS_H, 0.1)
    tool_then, tool_now = b.capsules(j0, PELVIS_H)[4]["right"], b.capsules(j1, PELVIS_H)[4]["right"]
    speed = np.linalg.norm(tool_now - tool_then) / 0.1
    assert 1.5 < speed < 3.0
    assert sh.mask(tool_then[None])[0]                                           # where the hand was: inside the grown shapes
    plain = b.tracker()
    plain.update(j1, PELVIS_H, 0.0)
    assert not plain.update(j1, PELVIS_H, 0.1).mask(tool_then[None])[0]         # a model that does not know the speed has lost it


# ------------------------------------------------------------------------------------------------------------------- held object
def only_held(sh) -> BodyShapes:
    """The same shapes with the robot's links moved far away: what is masked is the held object alone."""
    far = np.array([[9.0, 9.0, 9.0]])
    return BodyShapes(far, far, np.array([0.01]), sh.held)


def test_held_cylinder_follows_the_hand_and_clear_removes_it():
    b, sh0 = shapes(PICK)
    tool = b.capsules(PICK, PELVIS_H)[4]["right"]
    mug = cylinder_surface(tool + [0.0, 0.0, 0.12], MUG[0], MUG[1])              # held upright: its body stands above the hand
    assert sh0.mask(mug).mean() < 0.95                                           # without the object the mug's upper part is not the body
    b.set_held_object("cylinder", MUG, "right", (0.0, 0.0, 0.12))
    t = b.tracker()
    t.update(PICK, PELVIS_H, 0.0)
    sh = t.update(PICK, PELVIS_H, 0.1)
    assert sh.mask(mug).all() and only_held(sh).mask(mug).all()
    far = mug + [0.0, 0.0, 0.25]                                                 # a second mug 25 cm above is not held
    assert not only_held(sh).mask(far).any()
    b.clear_held_object()
    after = t.update(PICK, PELVIS_H, 0.2)
    assert after.held is None and after.mask(mug).mean() < 0.95


def test_held_box_two_hands_and_offset_and_validation():
    b = body()
    b.set_held_object("box", (0.20, 0.30, 0.10), "both", (0.05, 0.0, 0.0))
    t = b.tracker()
    t.update(PICK, PELVIS_H, 0.0)
    sh = t.update(PICK, PELVIS_H, 0.1)
    tools = b.capsules(PICK, PELVIS_H)[4]
    centre = (tools["left"] + tools["right"]) / 2 + [0.05, 0.0, 0.0]
    inside = centre + np.array([[0.09, 0.14, 0.04], [-0.09, -0.14, -0.04]])
    outside = centre + np.array([[0.20, 0.0, 0.0], [0.0, 0.0, 0.14], [0.20, 0.0, 0.10]])
    assert only_held(sh).mask(inside).all() and not only_held(sh).mask(outside).any()
    for bad in (("sphere", (0.1, 0.1), "right"), ("cylinder", (0.04,), "right"), ("cylinder", (0.04, -0.1), "right"),
                ("box", (0.1, 0.1, 0.1), "middle"), ("box", (0.1, 0.1, float("nan")), "left")):
        with pytest.raises(ValueError):
            b.set_held_object(*bad)
    with pytest.raises(ValueError):
        b.set_held_object("box", (0.1, 0.1, 0.1), "left", (0.0, 1.0))
    assert b.held_object.shape == "box"                                          # a refused call leaves the old object


def test_the_stack_forwards_the_held_object_to_the_shared_body():
    from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics
    from humanoid_arc_bme.onboard.sensors.own_body import shared
    from humanoid_arc_bme.onboard.stack import RobotStack

    st = RobotStack(semantics=NullSemantics())
    try:
        st.set_held_object("cylinder", MUG, "left")
        assert shared().held_object.hand == "left" and st.body is shared()
    finally:
        st.clear_held_object()
    assert shared().held_object is None


# ------------------------------------------------------------------------------------------------------------------- the guard reads clear, and still sees a box
class _Src:
    def __init__(self, points, stamp=100.0):
        self.points, self.stamp = np.asarray(points, float).reshape(-1, 3), stamp

    def latest(self):
        return self


def _floor(n=20000, seed=3):
    r = np.random.default_rng(seed)
    return np.c_[r.uniform(-2, 2, n), r.uniform(-2, 2, n), r.normal(0.0, 0.005, n)]


def _box(x, y=0.0, size=(0.2, 0.3, 0.2), n=1500, seed=0):
    r = np.random.default_rng(seed)
    return r.uniform([x, y - size[1] / 2, 0.0], [x + size[0], y + size[1] / 2, size[2]], (n, 3))


def _guard(joints, lidar_pts, depth_pts, held=None):
    b = body()
    if held is not None:
        b.set_held_object(*held)
    g = FootprintGuard(_Src(lidar_pts), depth=_Src(depth_pts), joints_fn=lambda: joints, attitude_fn=lambda: (0.0, 0.0),
                       cfg=FootprintConfig(memory=False), clock=lambda: 100.0, body=b)
    g.update()                                                                   # the first state: no speed yet
    g._key = None
    return g


@pytest.mark.parametrize("joints", [PICK, TABLE, ARMS_DOWN], ids=["pick", "table", "arms_down"])
def test_own_arms_in_pick_poses_and_a_held_mug_read_clear_but_a_box_ahead_is_seen(joints):
    b, sh = shapes(joints)
    own = surface_points(sh, 6000, seed=1)
    own = own[own[:, 2] > 0.07]                                                  # (feet on the floor are the floor's business)
    tool = b.capsules(joints, PELVIS_H)[4]["right"]
    held = ("cylinder", MUG, "right", (0.0, 0.0, 0.12))
    mug = cylinder_surface(tool + [0.0, 0.0, 0.12], *MUG, n=600)
    lidar, depth = np.vstack([_floor(seed=3), own, mug]), np.vstack([_floor(seed=4), own[::2], mug])
    g = _guard(joints, lidar, depth, held)
    assert g(1) == math.inf and g(-1) == math.inf                                # nothing but the robot and its mug
    assert g.info["own_returns"] > 0.9 * (len(own) + len(mug)) * 1.4             # lidar + depth: both clouds were masked
    ahead = _box(0.30)
    g2 = _guard(joints, np.vstack([lidar, ahead]), np.vstack([depth, ahead]), held)
    assert 0.25 <= g2(1) <= 0.36                                                 # a real box 0.3 m ahead is still the reading


def test_without_the_own_body_model_the_same_cloud_blocks_the_guard():
    """The phantom itself: the held mug and the forward arm in front of the sensors stop a guard that does not know them."""
    b, sh = shapes(PICK)
    own = surface_points(sh, 6000, seed=2)
    own = own[(own[:, 2] > 0.07) & (own[:, 0] > 0.15) & (np.abs(own[:, 1]) < 0.3)]
    assert len(own) > 100
    g = _guard(PICK, np.vstack([_floor(), own]), np.vstack([_floor(seed=4), own]))
    assert g(1) == math.inf                                                      # the model hides the arm
    g._key = None
    far = np.array([[9.0, 9.0, 9.0]])
    g._body = SimpleNamespace(update=lambda *a: BodyShapes(far, far, np.array([0.01])))      # a guard without the model
    assert g(1) < 0.7


# ------------------------------------------------------------------------------------------------------------------- cost
def test_mask_cost_per_frame():
    """One tick = the model update (forward kinematics of the whole body + speeds) + one mask over a 25 000 point cloud. Printed in ms: the
    figure for the report; the bound is loose because the CPU is shared."""
    b = body()
    t = b.tracker()
    t.update(PICK, PELVIS_H, 0.0)
    rng = np.random.default_rng(0)
    cloud = np.c_[rng.uniform(-0.3, 2.5, 25000), rng.uniform(-1.2, 1.2, 25000), rng.uniform(0.0, 1.4, 25000)]
    upd, msk = [], []
    for i in range(20):
        a = time.perf_counter()
        sh = t.update(PICK, PELVIS_H, 0.1 * (i + 1))
        m = time.perf_counter()
        sh.mask(cloud)
        upd.append(m - a)
        msk.append(time.perf_counter() - m)
    print(f"own-body update {np.median(upd) * 1e3:.2f} ms, mask of 25000 points {np.median(msk) * 1e3:.2f} ms (median of 20)")
    assert np.median(upd) + np.median(msk) < 0.05


def test_config_block_in_sensor_mounts_loads_and_unknown_keys_are_refused(tmp_path):
    c = OwnBodyConfig.load()
    assert 0.0 < c.margin_m <= 0.1 and 0.0 < c.latency_s <= 0.3 and c.max_dilation_m >= c.margin_m
    p = tmp_path / "m.yaml"
    p.write_text("own_body:\n  margin_m: 0.07\n  latncy_s: 0.1\n")
    with pytest.raises(ValueError):
        OwnBodyConfig.load(p)
    p.write_text("own_body:\n  margin_m: 0.07\n")
    assert OwnBodyConfig.load(p).margin_m == 0.07 and OwnBodyConfig.load(tmp_path / "none.yaml") == OwnBodyConfig()
