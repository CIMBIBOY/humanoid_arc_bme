"""The pure parts of the sim-only raycast Mid-360 (isaac/lidar_raycast.py, Isaac Sim 5.x): scan pattern, self filter, frame conversion, panel."""
import numpy as np

from humanoid_arc_bme.isaac import lidar_raycast as LR
from humanoid_arc_bme.isaac import video_panels as V
from humanoid_arc_bme.isaac.sensors import spherical_to_xyz


def test_pattern_covers_the_fov_evenly_and_changes_every_frame():
    az, el = LR.mid360_pattern(6000, 0)
    assert az.min() >= 0 and az.max() < 360 and el.min() >= -7.0 and el.max() <= 52.0
    assert np.histogram(az, bins=12, range=(0, 360))[0].min() > 0.8 * 6000 / 12            # even in azimuth
    z = np.sin(np.radians(el))
    assert np.histogram(z, bins=6, range=(np.sin(np.radians(-7)), np.sin(np.radians(52))))[0].min() > 0.8 * 6000 / 6   # equal solid angle in elevation
    az1, el1 = LR.mid360_pattern(6000, 1)
    assert not np.allclose(az, az1) and np.array_equal(az, LR.mid360_pattern(6000, 0)[0])    # non-repetitive, deterministic


def test_directions_agree_with_the_rtx_path_convention():
    d = LR.directions(np.array([0.0, 90.0, 30.0]), np.array([0.0, 10.0, 45.0]))
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)
    assert np.allclose(d * 2.0, spherical_to_xyz([0.0, 90.0, 30.0], [0.0, 10.0, 45.0], 2.0))


def test_self_filter_names_only_the_robot_prims():
    assert LR.is_own("/World/Robot/torso_link/collisions/box", "/World/Robot") and LR.is_own("/World/Robot", "/World/Robot")
    assert not LR.is_own("/World/Robot2/x", "/World/Robot") and not LR.is_own("/World/House/wall", "/World/Robot") and not LR.is_own("", "/World/Robot")


def test_sensor_to_body_undoes_the_inverted_mount_then_applies_the_extrinsic():
    R_mount = np.diag([1.0, -1.0, -1.0])
    p = LR.sensor_to_body([[1.0, 0.5, 2.0]], R_mount, np.eye(3), [0.0, 0.0, 1.24])
    assert np.allclose(p, [[1.0, -0.5, -2.0 + 1.24]])                  # upside down: sensor up (+z) is body down
    Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(LR.sensor_to_body([[1.0, 0.0, 0.0]], np.eye(3), Rz, [1.0, 2.0, 3.0]), [[1.0, 3.0, 3.0]])


def test_costmap_panel_draws_lidar_points_by_height_under_the_cells():
    scan = np.array([[1.0, 0.0, 2], [0.0, 1.0, 3]])                    # robot at the origin heading +x: first point ahead (image up), second to the left
    img = V.costmap_image(400, [], (0.0, 0.0, 0.0), scan=scan)
    ahead = img[200 - 57 - 2:200 - 57 + 3, 200 - 2:200 + 3].reshape(-1, 3)
    assert (ahead == V.BAND_COLOURS[2]).all(axis=1).any()
    left = img[200 - 2:200 + 3, 200 - 57 - 2:200 - 57 + 3].reshape(-1, 3)
    assert (left == V.BAND_COLOURS[3]).all(axis=1).any()
    assert np.array_equal(V.costmap_image(400, [], (0, 0, 0)), V.costmap_image(400, [], (0, 0, 0), scan=None))
    assert "Livox MID-360" in V.LIDAR_TITLE
