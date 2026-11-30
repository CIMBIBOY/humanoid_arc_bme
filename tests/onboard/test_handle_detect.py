"""perception/handle_detect.py without scipy: the numpy grid helpers, a synthetic depth image rendered here, and (when the files are
available) the three simulated depth views used during development.

Set HANDLE_DEPTH_DIR to a folder with d100.npz, d100_side.npz, d70.npz (render_depth.py output) to run the recorded-view test."""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path

import numpy as np
import pytest

from humanoid_arc_bme.onboard.perception import handle_detect as H


def test_module_imports_numpy_only():
    tree = ast.parse(Path(H.__file__).read_text())
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert mods <= {"numpy", "dataclasses", "__future__"}, mods


def test_gaussian_filter_matches_its_definition():
    img = np.zeros((15, 17))
    img[7, 8] = 1.0
    out = H._gaussian_filter(img, 1.0)
    x = np.arange(-4, 5)
    k = np.exp(-0.5 * x ** 2)
    k /= k.sum()
    assert np.allclose(out[3:12, 4:13], np.outer(k, k))
    assert out.sum() == pytest.approx(1.0)
    flat = np.full((6, 5), 2.5)
    assert np.allclose(H._gaussian_filter(flat, 1.0), 2.5)          # 'reflect' edges keep a constant image constant


def test_label8_components():
    m = np.array([[1, 0, 0, 1],
                  [0, 1, 0, 1],
                  [0, 0, 0, 0],
                  [1, 1, 0, 1]], bool)
    lab, n = H._label8(m)
    assert n == 4                                                   # the diagonal pair is one component (8-connected)
    assert lab[0, 0] == lab[1, 1] == 1 and lab[0, 3] == lab[1, 3] == 2 and lab[3, 0] == lab[3, 1] == 3 and lab[3, 3] == 4
    assert (lab[~m] == 0).all()


def test_nearest_fill_is_exact():
    rng = np.random.default_rng(3)
    filled = rng.random((30, 40)) > 0.7
    vals = rng.normal(size=(30, 40))
    out = H._nearest_fill(vals, filled)
    src = np.argwhere(filled)
    for i, j in np.argwhere(~filled):
        d = ((src - (i, j)) ** 2).sum(1)
        best = d.min()
        cands = {float(vals[tuple(p)]) for p in src[d == best]}
        assert float(out[i, j]) in cands
    assert np.array_equal(out[filled], vals[filled])


def render_door(cam_pos, yaw, pitch_down_deg, bar_c, bar_len=0.12, bar_r=0.006, plane_y=None, w=424, h=240, hfov_deg=87.0):
    """Depth image (along the optical axis) of a wall y = plane_y with a vertical bar (cylinder) in front of it. Returns depth, K, R."""
    fx = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    p = math.radians(pitch_down_deg)
    z_cam = fwd * math.cos(p) + np.array([0, 0, -math.sin(p)])
    x_cam = np.cross(z_cam, [0, 0, 1.0])
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R = np.stack([x_cam, y_cam, z_cam], 1)                          # camera axes (x right, y down, z forward) in the world
    v, u = np.mgrid[0:h, 0:w]
    rays_c = np.stack([(u - cx) / fx, (v - cy) / fx, np.ones_like(u, float)], -1)
    d = rays_c @ R.T
    o = np.asarray(cam_pos, float)
    t_plane = (plane_y - o[1]) / d[..., 1]
    t = np.where(t_plane > 0, t_plane, np.inf)
    # cylinder x^2 + y^2 = r^2 about (bar_c.x, bar_c.y), z within the bar
    ox, oy = o[0] - bar_c[0], o[1] - bar_c[1]
    a = d[..., 0] ** 2 + d[..., 1] ** 2
    b = 2 * (ox * d[..., 0] + oy * d[..., 1])
    c = ox ** 2 + oy ** 2 - bar_r ** 2
    disc = b ** 2 - 4 * a * c
    tc = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.inf)
    zc = o[2] + tc * d[..., 2]
    hit = (disc > 0) & (tc > 0) & (np.abs(zc - bar_c[2]) < bar_len / 2)
    t = np.where(hit & (tc < t), tc, t)
    depth = t                                                       # rays_c has z = 1: t is the depth along the optical axis
    return np.where(np.isfinite(depth), depth, 0.0), (fx, fx, cx, cy), R


@pytest.mark.parametrize("dx,yaw_deg,dist", [(0.0, 90.0, 1.0), (-0.15, 84.0, 1.0), (0.0, 90.0, 0.7)])
@pytest.mark.parametrize("noise", [False, True])
def test_synthetic_bar_detected(dx, yaw_deg, dist, noise):
    bar = np.array([0.0, 2.40, 1.0])
    cam = np.array([dx, bar[1] - dist, 1.288])
    depth, (fx, fy, cx, cy), R = render_door(cam, math.radians(yaw_deg), 5.0, bar, plane_y=bar[1] + 0.04)
    if noise:
        depth = H.add_depth_noise(depth, np.random.default_rng(0))
    pts = H.depth_to_world(depth, fx, fy, cx, cy, R, cam)
    e = H.detect_handle(pts, np.array([cam[0], bar[1], 1.0]), camera_pos=cam)
    assert e is not None and e.kind == "bar" and e.orientation == "vertical"
    assert abs(e.length_m - 0.12) < 0.03
    assert np.linalg.norm(e.center - bar) < 0.015
    assert e.plane_normal[1] < -0.9                                 # points from the door toward the camera


DEPTH_DIR = os.environ.get("HANDLE_DEPTH_DIR", "")


@pytest.mark.skipif(not DEPTH_DIR or not Path(DEPTH_DIR, "d100.npz").exists(), reason="HANDLE_DEPTH_DIR with the recorded views not set")
@pytest.mark.parametrize("name", ["d100", "d100_side", "d70"])
@pytest.mark.parametrize("noise", [False, True])
def test_recorded_views(name, noise):
    truth = np.array([0.9521, 2.389, 1.0])                          # bar centre in that simulated scene
    d = np.load(Path(DEPTH_DIR) / f"{name}.npz")
    depth = H.add_depth_noise(d["depth"], np.random.default_rng(0)) if noise else d["depth"]
    pts = H.depth_to_world(depth, float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"]), d["cam_R"], d["cam_pos"])
    e = H.detect_handle(pts, d["pelvis"] + d["face"], camera_pos=d["cam_pos"])
    assert e is not None and e.kind == "bar" and e.orientation == "vertical"
    assert abs(e.length_m - 0.12) < 0.02
    assert np.linalg.norm(e.center - truth) < 0.015


def test_matches_scipy_when_available():
    nd = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(1)
    img = rng.normal(size=(37, 53))
    assert np.allclose(H._gaussian_filter(img, 1.0), nd.gaussian_filter(img, 1.0))
    m = rng.random((60, 70)) > 0.6
    a, na = H._label8(m)
    b, nb = nd.label(m, structure=np.ones((3, 3)))
    assert na == nb and np.array_equal(a, b)
