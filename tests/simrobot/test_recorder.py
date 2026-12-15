"""The recorder's pure parts (isaac/recorder.py): the ffmpeg command, the camera orientation, the chase camera's smoothing and wall
avoidance, the heading from a quaternion. No Isaac."""

import math

import pytest

from humanoid_arc_bme.isaac import recorder as R


def _rot(q, v):
    w, x, y, z = q
    r = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    return tuple(sum(r[i][j] * v[j] for j in range(3)) for i in range(3))


def test_ffmpeg_command_pipes_rgb_to_h264_yuv420p():
    c = R.ffmpeg_command("/x/out.mp4", 1280, 720, 30)
    assert c[0] == "ffmpeg" and c[-1] == "/x/out.mp4"
    assert c[c.index("-s") + 1] == "1280x720" and c[c.index("-r") + 1] == "30"
    assert c[c.index("-i") + 1] == "-" and c[c.index("-f") + 1] == "rawvideo" and c[c.index("-pix_fmt") + 1] == "rgb24"
    assert c[c.index("-c:v") + 1] == "libx264"
    assert "yuv420p" in c[c.index("-c:v"):]


@pytest.mark.parametrize("eye,target", [((0, -3, 2), (0, 0, 1)), ((3, 0, 1), (0, 0, 1)), ((-2, 2, 2.5), (1, -1, 0.3)), ((0, 0, 3), (0, 0.01, 0))])
def test_look_at_quat_points_the_camera_minus_z_at_the_target(eye, target):
    q = R.look_at_quat(eye, target)
    assert math.isclose(sum(c * c for c in q), 1.0, abs_tol=1e-9)
    fwd = _rot(q, (0, 0, -1))
    want = R._norm(tuple(t - e for t, e in zip(target, eye)))
    assert all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(fwd, want))
    up = _rot(q, (0, 1, 0))
    assert up[2] > 0                                       # the image's up has a positive world-z component


def test_heading_of_none_when_the_robot_lies():
    assert R.heading_of((1, 0, 0, 0)) == pytest.approx((1.0, 0.0))
    s = math.sin(math.pi / 4)
    assert R.heading_of((math.cos(math.pi / 4), 0, 0, s)) == pytest.approx((0.0, 1.0))      # yaw 90
    p = -math.pi / 2                                                                         # pitched onto its back: x axis points up
    assert R.heading_of((math.cos(p / 2), 0, math.sin(p / 2), 0)) is None


def test_chase_camera_sits_behind_and_above_and_follows_smoothly():
    cfg = R.RecorderConfig()
    cam = R.ChaseCamera(cfg)
    eye, look = cam.update(1 / 30, (0.0, 0.0, 0.75), (1.0, 0.0))
    assert eye[0] < -1.5 and eye[2] == cfg.height_m > 1.8                     # behind (heading +x) and above head height
    assert math.hypot(eye[0], eye[1]) == pytest.approx(cfg.distance, abs=1e-6) and eye[1] != 0   # and to the side
    assert look == pytest.approx((0.0, 0.0, 0.75 + cfg.look_dz))
    for _ in range(300):                                                       # the robot walks away at 1 m/s for 10 s
        k = _
        e2, l2 = cam.update(1 / 30, (k / 30.0, 0.0, 0.75), (1.0, 0.0))
    assert l2[0] < 10 and l2[0] > 8.5                                         # lags by about follow_tau * speed, no jump
    assert e2[0] < l2[0] - 1.5
    cam.update(1 / 30, (0, 0, 0.1), None)                                      # lying: the azimuth is held
    e3, _l3 = cam.update(1 / 30, (10, 0, 0.1), None)
    assert e3[0] < 10 - 1.5


def test_chase_camera_azimuth_turns_slowly_through_the_wrap():
    cam = R.ChaseCamera(R.RecorderConfig())
    cam.update(1 / 30, (0, 0, 0.75), (1.0, 0.0))
    az0 = cam.az
    cam.update(1 / 30, (0, 0, 0.75), (-1.0, 0.0))                              # the robot turns round at once
    assert math.hypot(cam.az[0] - az0[0], cam.az[1] - az0[1]) < 0.1            # the camera has barely moved in one frame
    for _ in range(300):
        cam.update(1 / 30, (0, 0, 0.75), (-1.0, 0.0))
    assert cam.az[0] > 0.5                                                     # now behind a robot facing -x: on the +x side


def test_chase_camera_keeps_out_of_a_wall():
    wall_x = -2.0                                                              # a wall plane at x = -2: clearance = distance to it (inside: 0)
    clear = lambda x, y: max(0.0, x - wall_x)                                  # noqa: E731
    cfg = R.RecorderConfig()
    cam = R.ChaseCamera(cfg)
    for _ in range(5):
        eye, _look = cam.update(1 / 30, (0.0, 0.0, 0.75), (1.0, 0.0), clear)   # heading +x puts the eye 3 m behind, i.e. beyond the wall
    assert clear(eye[0], eye[1]) >= cfg.wall_margin - 1e-9
    assert math.hypot(eye[0], eye[1]) >= 0.6


# ---------------------------------------------------------------------------------------------- lighting and white balance
def test_light_dirs_are_unit_downward_and_the_key_follows_the_camera():
    k, f = R.light_dirs((0.0, -3.0, 2.0), (0.0, 0.0, 0.8))                       # camera looks along +y
    for d in (k, f):
        assert math.isclose(sum(c * c for c in d), 1.0, abs_tol=1e-9) and d[2] < -0.3
    assert k[1] > 0.5 and abs(k[0]) < 1e-9                                       # key travels the way the camera looks
    assert f[1] < k[1] and abs(f[0]) > 0.3                                       # fill comes from another side
    k2, _ = R.light_dirs((0.0, 0.0, 2.0), (0.0, 0.0, 0.0))                       # looking straight down: no horizontal heading, still valid
    assert math.isclose(sum(c * c for c in k2), 1.0, abs_tol=1e-9)


def test_gray_world_removes_a_warm_cast_and_is_smoothed():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    base = rng.uniform(30, 200, (90, 160, 1)).astype(np.float32)
    warm = np.clip(base * np.array([1.0, 0.7, 0.45], np.float32), 0, 255).astype(np.uint8)
    g = R.gray_world_gains(warm)
    assert g[1] == pytest.approx(1.0) and g[0] < 1.0 < g[2]                      # cut red, boost blue, green fixed
    out = (warm.astype(np.float32) * np.array(g, np.float32)).clip(0, 255)
    m = out.reshape(-1, 3).mean(axis=0)
    assert m.max() / m.min() < 1.08                                              # neutral to within 8 %
    half = R.gray_world_gains(warm, prev=(1.0, 1.0, 1.0), alpha=0.5)
    assert 1.0 > half[0] > g[0] and half[2] < g[2]                                # a smoothed step lies between
    assert R.gray_world_gains(np.zeros((90, 160, 3), np.uint8), prev=(0.9, 1.0, 1.1)) == (0.9, 1.0, 1.1)   # black frame: no change
    assert all(0.55 <= v <= 1.8 for v in R.gray_world_gains(np.stack([np.full((90, 160), v, np.uint8) for v in (250, 60, 3)], -1)))


def test_grade_lut_lifts_shadows_and_applies_per_channel():
    np = pytest.importorskip("numpy")
    lut = R.grade_lut((1.0, 1.0, 1.0), 1.25)
    assert lut.shape == (3, 256) and lut[0][0] == 0 and lut[0][255] == 255
    assert lut[0][40] > 40 and (np.diff(lut[0].astype(int)) >= 0).all()           # brighter in the shadows, monotonic
    assert (R.grade_lut((1.0, 1.0, 1.0), 1.0)[0] == np.arange(256)).all()         # lift 1 = identity
    lut2 = R.grade_lut((0.5, 1.0, 1.0), 1.0)
    frame = np.full((4, 4, 3), 200, np.uint8)
    out = R.apply_lut(frame, lut2)
    assert out.shape == frame.shape and out[0, 0, 0] == 100 and out[0, 0, 1] == 200


def test_config_from_args_sets_the_lighting_options():
    ap = __import__("argparse").ArgumentParser()
    R.add_args(ap)
    cfg = R.config_from_args(ap.parse_args(["--record", "x.mp4", "--record-light", "scene", "--record-key", "50", "--record-wb", "none"]))
    assert (cfg.lighting, cfg.key_intensity, cfg.white_balance) == ("scene", 50.0, "none")
    d = R.config_from_args(ap.parse_args([]))
    assert d.lighting == "neutral" and d.white_balance == "gray_world" and d.film_iso == 800.0


def test_schedule_repeats_frames_when_the_sim_steps_in_slices():
    rec = R.Recorder("unused.mp4", R.RecorderConfig(fps=30, queue_frames=100))      # no Isaac, no ffmpeg: only the schedule
    assert rec._overdue(0.0) == 1
    rec._put(b"a", rec._overdue(0.0))                                                # a step per physics step: one frame at t = 0
    assert rec.n == 1 and rec.due(0.0) is False and rec.due(1 / 30)
    rec._put(b"b", rec._overdue(0.07))                                               # a slice that passes frames 1 and 2 (at 33 and 67 ms)
    assert rec.n == 3 and rec._next == pytest.approx(3 / 30)
    assert rec._overdue(0.5) == 6                                                    # a long stall is capped, not a burst of hundreds
