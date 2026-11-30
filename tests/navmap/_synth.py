"""Synthetic scans: surface samples (no occlusion) in the map frame, then moved into the body frame. No sensor FOV is assumed."""
import math
import numpy as np


def rect_surface_points(x0, y0, x1, y1, z0, z1, step=0.04):
    pts = []
    zs = np.arange(z0, z1 + 1e-9, step)
    for x in np.arange(x0, x1 + 1e-9, step):
        for y in (y0, y1):
            pts += [(x, y, z) for z in zs]
    for y in np.arange(y0, y1 + 1e-9, step):
        for x in (x0, x1):
            pts += [(x, y, z) for z in zs]
    return np.array(pts)


def top_points(x0, y0, x1, y1, z, step=0.04):
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step))
    return np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)], 1)


def floor_points(x0, y0, x1, y1, z=0.0, step=0.04):
    return top_points(x0, y0, x1, y1, z, step)


def to_body(points_map, pose):
    x, y, z, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    d = points_map - np.array([x, y, z])
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], 1)


def box_room(rng, size=(6.0, 4.0), box=((3.0, 2.0, 3.4, 2.4, 0.4),), noise=0.01, wall_h=2.0, with_floor=True):
    """all surface points of a rectangular room (walls as thin surfaces) + boxes + floor."""
    W, H = size
    parts = [rect_surface_points(0, 0, W, H, 0.0, wall_h)]
    for (a, b, c, d, h) in box:
        parts.append(rect_surface_points(a, b, c, d, 0.0, h))
        parts.append(top_points(a, b, c, d, h))
    if with_floor:
        parts.append(floor_points(0.05, 0.05, W - 0.05, H - 0.05))
    p = np.vstack(parts)
    return p + rng.normal(0, noise, p.shape)


def visible_from(points, xy, max_range=8.0, min_range=0.9):
    r = np.hypot(points[:, 0] - xy[0], points[:, 1] - xy[1])
    return points[(r <= max_range) & (r >= min_range)]
