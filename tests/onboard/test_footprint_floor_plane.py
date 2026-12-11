"""The floor as a fitted plane (FootprintConfig.floor_plane): an IMU tilt error must not turn the floor into obstacles, a real low box must stay one."""

import math

import numpy as np

from humanoid_arc_bme.onboard.nav.footprint_guard import FootprintConfig, floor_plane, obstacle_cells

RNG = np.random.default_rng(1)


def floor(tilt_x_deg=0.0, tilt_y_deg=0.0, n=4000, offset=0.0):
    xy = RNG.uniform(-2.0, 2.0, (n, 2))
    z = np.tan(math.radians(tilt_x_deg)) * xy[:, 0] + np.tan(math.radians(tilt_y_deg)) * xy[:, 1] + offset + RNG.normal(0, 0.004, n)
    return np.c_[xy, z]


def box(x0, y0, h, w=0.3, n=300):
    xy = RNG.uniform([x0, y0 - w / 2], [x0 + w, y0 + w / 2], (n, 2))
    return np.c_[xy, np.full(n, h) + RNG.normal(0, 0.003, n)]


def flagged(p, cfg):
    a, b, c = floor_plane(p, cfg)
    q = p.copy()
    q[:, 2] -= a * q[:, 0] + b * q[:, 1] + c
    return obstacle_cells(q, 0.0, cfg)


def test_tilt_error_is_not_obstacles_with_the_plane_but_is_without():
    p = floor(tilt_x_deg=2.0, tilt_y_deg=-1.5)                   # a 2 / 1.5 degree IMU error: the far floor is 7 cm high
    assert len(flagged(p, FootprintConfig(floor_plane=True))) == 0
    q = p.copy()
    assert len(obstacle_cells(q, 0.0, FootprintConfig())) > 0     # the height-only guard sees floor cells (what the simulator walk showed)


def test_low_box_still_found_on_a_tilted_floor():
    p = np.vstack([floor(tilt_x_deg=2.0), box(1.2, 0.0, 0.10 + math.tan(math.radians(2.0)) * 1.35)])
    cells = flagged(p, FootprintConfig(floor_plane=True))
    assert len(cells) > 0 and 1.1 <= cells[:, 0].min() <= 1.5


def test_box_on_flat_floor_is_not_taken_as_floor():
    p = np.vstack([floor(), box(0.8, 0.0, 0.10, w=0.6, n=800)])
    cells = flagged(p, FootprintConfig(floor_plane=True))
    assert len(cells) > 0 and cells[:, 0].min() < 1.0


def test_tilt_clamped_and_few_points_fall_back():
    a, b, c = floor_plane(floor(tilt_x_deg=8.0), FootprintConfig(floor_plane=True, floor_tilt_max_deg=3.0))
    assert abs(a) <= math.tan(math.radians(3.0)) + 1e-9
    assert floor_plane(floor(n=30), FootprintConfig(floor_plane=True))[:2] == (0.0, 0.0)
    line = np.c_[np.linspace(-2, 2, 400), np.zeros(400), np.zeros(400)]          # a line says nothing about tilt
    assert floor_plane(line, FootprintConfig(floor_plane=True))[:2] == (0.0, 0.0)
