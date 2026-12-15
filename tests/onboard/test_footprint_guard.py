"""nav/footprint_guard: low objects, own limbs, horizontal distance, fail closed, memory until seen free, worker thread."""
import math
import time

import numpy as np
import pytest

from humanoid_arc_bme.onboard.g1_layout import MOTOR_JOINTS
from humanoid_arc_bme.onboard.manipulation.kinematics import G1ArmKinematics
from humanoid_arc_bme.onboard.nav.footprint_guard import DepthPoints, FootprintConfig, FootprintGuard, GuardWorker
from humanoid_arc_bme.onboard.sensors.own_body import link_poses
from humanoid_arc_bme.onboard.sensors.self_model import waist_correct
from tests.onboard._body_cloud import shapes, surface_points

STAND = {n: 0.0 for n in MOTOR_JOINTS}


class Frame:
    def __init__(self, points, stamp=100.0):
        self.points, self.stamp = np.asarray(points, float).reshape(-1, 3), stamp


class Src:
    def __init__(self, frame):
        self.f = frame

    def latest(self):
        return self.f


def box(x, y=0.0, z=0.0, size=(0.2, 0.3, 0.15), n=2000, seed=0):
    r = np.random.default_rng(seed)
    return r.uniform([x, y - size[1] / 2, z], [x + size[0], y + size[1] / 2, z + size[2]], (n, 3))


def floor(n=20000, seed=3, z=0.0, hole=None):
    r = np.random.default_rng(seed)
    p = np.c_[r.uniform(-2, 2, n), r.uniform(-2, 2, n), r.normal(z, 0.005, n)]
    return p if hole is None else p[np.hypot(p[:, 0] - hole[0], p[:, 1] - hole[1]) > hole[2]]


class Rig:
    """A guard with settable lidar points, clock, pose, joints, attitude."""

    def __init__(self, points, memory=False, joints=STAND, depth=None):
        self.t, self.pose, self.joints, self.att = 100.0, (0.0, 0.0, 0.0), joints, (0.0, 0.0)
        self.lidar = Src(Frame(points))
        self.g = FootprintGuard(self.lidar, depth=depth, joints_fn=lambda: self.joints, attitude_fn=lambda: self.att,
                                pose_fn=(lambda: self.pose) if memory else None,
                                cfg=FootprintConfig(require_depth=depth is not None, memory=memory), clock=lambda: self.t)

    def see(self, points, dt=0.1):
        self.t += dt
        self.lidar.f = Frame(points, self.t)
        return self.g(1)


def read(points, **kw):
    return Rig(points, **kw).g(1)


def test_leg_kinematics_stand_pose_and_matches_arm_chain():
    P = link_poses(STAND)
    for side, sign in (("left", 1.0), ("right", -1.0)):
        p = P[f"{side}_ankle_roll_link"][1]
        assert -0.85 < p[2] < -0.65 and sign * p[1] > 0.03 and abs(p[0]) < 0.1
        k = G1ArmKinematics(side, use_waist=True, margin_rad=0.0)
        rot, tool, _, _ = k._chain(np.zeros(10))
        wrist = P[f"{side}_wrist_yaw_link"][1]
        # the arm chain measures from the URDF root, 0.044 m below the pelvis link (imu_joint): a constant offset
        assert np.linalg.norm(tool - rot @ np.array([0.10, 0.0, 0.0]) - wrist - (-0.0039635, 0.0, 0.044)) < 1e-6
    bent = dict(STAND, left_hip_pitch_joint=-0.6)
    assert link_poses(bent)["left_ankle_roll_link"][1][0] > P["left_ankle_roll_link"][1][0] + 0.2


def test_low_box_at_the_feet_is_seen_with_horizontal_distance():
    pts = np.vstack([floor(), box(0.45)])                            # 15 cm high, 45 cm ahead: the old guard saw nothing
    g = Rig(pts).g
    assert 0.40 <= g(1) <= 0.50 and math.isinf(g(-1))
    assert abs(read(np.vstack([floor(), box(0.8, z=0.07)])) - read(np.vstack([floor(), box(0.8, z=1.1)]))) < 0.06


def test_floor_offsets_are_not_obstacles_but_a_platform_is():
    assert math.isinf(read(floor(z=0.035))) and math.isinf(read(floor(z=-0.035)))
    for h in (0.12, 0.15):                                           # a wide platform filling the near view must not become the floor
        plat = np.c_[np.random.default_rng(1).uniform(0.5, 2.0, 30000), np.random.default_rng(2).uniform(-1, 1, 30000), np.full(30000, h)]
        assert 0.45 <= read(np.vstack([floor(8000), plat])) <= 0.55


def test_own_arms_and_legs_are_masked_but_a_box_beyond_them_is_not():
    own = surface_points(shapes(STAND)[1], 6000, inside=0.9, seed=1)
    own = own[own[:, 2] > 0.07]
    assert math.isinf(read(np.vstack([floor(), own])))
    assert 0.64 <= read(np.vstack([floor(), own, box(0.7)])) <= 0.76


@pytest.mark.parametrize("joint,angle", [("waist_yaw_joint", 0.35), ("waist_pitch_joint", -0.1), ("waist_pitch_joint", 0.1)])
def test_waist_angle_is_applied(joint, angle):
    """Points as the sensors deliver them (waist assumed zero) while the torso is turned."""
    true = np.vstack([floor(), box(1.5, size=(0.2, 0.3, 0.2))])
    q = {"waist_yaw_joint": [angle, 0, 0], "waist_pitch_joint": [0, 0, angle]}[joint]
    from humanoid_arc_bme.onboard.sensors.self_model import _torso, _torso0
    (R0, t0), (Rq, tq) = _torso0(), _torso(np.array(q, float))
    R, h = Rq @ R0.T, np.array([0, 0, 0.78])
    raw = (true - h - (tq - R @ t0)) @ R + h
    assert np.allclose(waist_correct(raw, q, 0.78), true, atol=1e-6)
    d = read(raw, joints=dict(STAND, **{joint: angle}))
    assert 1.42 <= d <= 1.58


def test_pitched_robot_does_not_see_the_floor_as_a_wall():
    p, a = floor(), 0.06
    body = np.c_[p[:, 0] * math.cos(a) - p[:, 2] * math.sin(a), p[:, 1], p[:, 0] * math.sin(a) + p[:, 2] * math.cos(a)]
    r = Rig(body)
    r.att = (0.0, a)
    assert math.isinf(r.g(1))


def test_fail_closed():
    r = Rig(floor())
    r.t = 101.0
    assert r.g(1) is None                                            # stale
    assert read(np.zeros((0, 3))) is None                            # dead / covered sensor
    assert read(floor(40)) is None
    assert Rig(floor(), joints=None).g(1) is None
    r = Rig(floor())
    r.att = None
    assert r.g(1) is None
    assert Rig(floor(), depth=Src(None)).g(1) is None
    assert Rig(floor(), depth=Src(Frame(np.zeros((0, 3))))).g(1) is None
    with pytest.raises(ValueError):
        FootprintGuard(Src(None), joints_fn=dict, attitude_fn=dict, cfg=FootprintConfig(require_depth=True))
    with pytest.raises(ValueError):
        FootprintGuard(Src(None), joints_fn=dict, attitude_fn=dict, cfg=FootprintConfig(require_depth=False, memory=True))


def test_depth_points_are_fused_and_a_few_stray_points_do_not_stop():
    r = Rig(floor(), depth=Src(Frame(np.vstack([floor(), box(0.5)]))))
    assert 0.45 <= r.g(1) <= 0.55
    assert math.isinf(read(np.vstack([floor(), [[0.5, 0.0, 0.5], [0.9, 0.1, 0.8]]])))


def test_a_box_that_leaves_the_view_stays_until_the_floor_is_seen_there():
    r = Rig(np.vstack([floor(), box(0.9)]), memory=True)
    assert 0.85 <= r.g(1) <= 0.95
    for x in (0.15, 0.3, 0.4):
        r.pose = (x, 0.0, 0.0)
        r.see(floor(hole=(1.0 - x, 0.0, 0.5)))
    blind = floor(hole=(0.6, 0.0, 0.5))                              # near field not visible any more
    for _ in range(100):                                             # 10 s standing: never forgotten by time
        d = r.see(blind)
    assert 0.42 <= d <= 0.58
    for k in range(12):                                              # the floor there is visible and empty: the box was moved away
        d = r.see(floor(seed=10 + k))
    assert math.isinf(d)


def test_memory_follows_a_turn():
    r = Rig(np.vstack([floor(), box(1.0)]), memory=True)
    r.g(1)
    for k in range(1, 17):
        r.pose = (0.0, 0.0, math.pi * k / 16)
        r.see(floor(hole=(1.1 * math.cos(r.pose[2]), -1.1 * math.sin(r.pose[2]), 0.4)))
    assert math.isinf(r.g(1)) and 0.9 <= r.g(-1) <= 1.15


def test_pose_loss_stops_and_keeps_memory_and_a_jump_latches():
    r = Rig(np.vstack([floor(), box(0.9)]), memory=True)
    r.g(1)
    blind = floor(hole=(1.0, 0.0, 0.4))
    r.pose = None
    assert r.see(blind) is None
    r.pose = (0.0, 0.0, 0.0)
    assert 0.85 <= r.see(blind) <= 0.95
    r.pose = (3.0, 0.0, 0.0)
    assert r.see(blind) is None
    r.pose = (3.01, 0.0, 0.0)  # still latched
    assert r.see(blind) is None
    r.g.clear_memory()
    assert math.isinf(r.see(floor()))


def test_worker_reading_expires_and_errors_give_none():
    r = Rig(np.vstack([floor(), box(0.9)]))
    w = GuardWorker(r.g)
    assert w(1) is None
    w.step()
    assert 0.85 <= w(1) <= 0.95
    r.t += 0.35
    assert w(1) is None                                              # the worker stalled
    r.joints = None
    w.step()
    assert w(1) is None
    r.g.update = lambda: 1 / 0
    w.step()
    assert w(1) is None and "ZeroDivision" in w.error
    t = time.perf_counter()
    for _ in range(1000):
        w(1)
    assert time.perf_counter() - t < 0.05


def test_worker_thread_with_a_blocking_camera():
    class Camera:
        def latest(self):
            from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame, Intrinsics, Pose
            time.sleep(0.066)
            return DepthFrame(time.monotonic(), np.full((120, 160), 1.5, np.float32), Intrinsics(100.0, 100.0, 80.0, 60.0, 160, 120),
                              Pose((0.0, 0.0, 1.2), (0.5, -0.5, 0.5, -0.5)))

    class Lidar:
        def latest(self):
            return Frame(np.vstack([floor(), box(0.9)]), time.monotonic() - 0.02)

    depth = DepthPoints(Camera())
    g = FootprintGuard(Lidar(), depth=depth, joints_fn=lambda: STAND, attitude_fn=lambda: (0.0, 0.0),
                       cfg=FootprintConfig(memory=False))
    w = GuardWorker(g).start()
    try:
        time.sleep(0.5)
        t = time.perf_counter()
        d = w(1)
        assert time.perf_counter() - t < 0.002 and d is not None and d <= 1.55
        v = w.view3d(2000)
        assert v["scan"] and not v["stale"] and v["points"] and v["fwd"]["distance"] is not None
    finally:
        w.close()
        depth.close()


def test_cost_per_update():
    r = np.random.default_rng(5)
    lidar = r.uniform([-3, -3, 0], [3, 3, 1.5], (20000, 3))
    depth = r.uniform([0, -1, 0], [2, 1, 0.5], (19200, 3))
    rig = Rig(lidar, memory=True, depth=Src(Frame(depth)))
    rig.g(1)
    t = time.perf_counter()
    for _ in range(10):
        rig.t += 0.1
        rig.lidar.f, rig.g.depth.f = Frame(lidar, rig.t), Frame(depth, rig.t)
        rig.g(1)
    ms = (time.perf_counter() - t) * 100
    print(f"{ms:.1f} ms per update, {len(rig.g._mem)} remembered cells")
    assert ms < 80         # the guard runs at 10 Hz (100 ms): measured 52 ms on the Orin NX (the old 40 ms was a faster host), also at 240bc8d


def test_with_the_real_obstacle_stage_a_vanished_box_is_never_driven_into():
    """Approach a 15 cm box that drops out of both sensors below 0.75 m and hold the forward command for 30 s."""
    from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage

    r = Rig(np.vstack([floor(), box(1.6)]), memory=True)
    st = ObstacleStage(distance=lambda d: r.g(d))
    x, box_near, dt = 0.0, 1.6, 0.1
    for k in range(300):
        gap = box_near - x
        seen = floor(seed=k % 20, hole=(max(gap, 0.0), 0.0, 0.0))
        seen = seen[~((seen[:, 0] > 0) & (seen[:, 0] < 0.75) & (np.abs(seen[:, 1]) < 0.4))]          # blind near field
        seen = seen[~((seen[:, 0] > gap) & (seen[:, 0] < gap + 0.5) & (np.abs(seen[:, 1]) < 0.15))]  # the box and its shadow
        cloud = np.vstack([seen, box(gap)]) if gap >= 0.75 else seen
        r.t += dt
        r.lidar.f, r.pose = Frame(cloud, r.t), (x, 0.0, 0.0)
        try:
            res = st.apply((0.3, 0.0, 0.0))
        except TypeError:
            res = st.apply((0.3, 0.0, 0.0), r.t)
        x += res.cmd[0] * dt
    print(f"stopped {box_near - x:.2f} m before the box")
    assert box_near - x > 0.3


def test_stage_clear_memory_reaches_the_guard_and_gives_a_reason():
    from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage

    r = Rig(np.vstack([floor(), box(0.6)]), memory=True)
    w = GuardWorker(r.g)
    w.step()
    st = ObstacleStage(distance=w)
    assert w(1) is not None and len(r.g._mem)
    st.clear_memory()
    assert len(r.g._mem) == 0 and w(1) is None and "cleared" in w.why(1)        # the old result is void
    r.t += 0.1
    r.lidar.f = Frame(floor(), r.t)
    w.step()
    assert math.isinf(w(1)) and w.why(1) is None


def test_heading_jump_latches():
    r = Rig(np.vstack([floor(), box(0.9)]), memory=True)
    r.g(1)
    r.pose = (0.0, 0.0, 1.2)
    assert r.see(floor()) is None and "jumped" in r.g.info["reason"]
