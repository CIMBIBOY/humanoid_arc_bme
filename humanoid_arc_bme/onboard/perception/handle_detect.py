"""Door handle from a depth image: where it is, which way it points, how big it is. numpy only (runs on the robot); no simulator.

The planner takes this estimate as its target, so the handle's pose and direction come from what the camera sees (a depth image with the camera's
pose in the world), not from a scene file. Steps:

1. depth image -> 3D points in the world frame;
2. the dominant near-vertical plane in a region of interest (the door leaf, or the wall around it), by RANSAC and a least-squares refit;
3. points that stand off that plane by `min_standoff_m`..`max_standoff_m`, in a height band, grouped into connected blobs on a voxel grid;
4. per blob, a principal-axis fit: the long axis is the handle's axis; its length, width, centre and standoff follow. The blob that looks most like
   a handle (elongated, handle-sized, mid-door height) is returned.

`kind` is only what depth can tell: "bar" (a long thin blob parallel to the plane); "knob" (a short blob); "unknown". A push-down lever is a bar
whose axis is horizontal, with a post at one end; telling it from a horizontal bar needs the post to be visible, which this version does not try.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class HandleEstimate:
    kind: str                    # "bar" | "knob" | "unknown"
    center: np.ndarray           # world, m: on the handle's axis, mid-length
    axis: np.ndarray             # unit, world: the long axis (sign: +z for a vertical handle, else toward +x)
    length_m: float
    width_m: float
    plane_point: np.ndarray      # world: a point on the door plane
    plane_normal: np.ndarray     # unit, world: points from the door toward the camera (the robot's side)
    standoff_m: float            # distance from the plane to the handle's axis
    n_points: int
    confidence: float            # 0..1: how many points, how straight the blob is
    orientation: str             # "vertical" | "horizontal" | "oblique"


def depth_to_world(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float, cam_R: np.ndarray, cam_pos: np.ndarray,
                   min_range: float = 0.28, max_range: float = 4.0) -> np.ndarray:
    """(H, W) depth along the optical axis -> (N, 3) world points. Camera axes: x right, y down, z forward (`cam_R` maps them to the world)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    z = depth.astype(float)
    ok = np.isfinite(z) & (z > min_range) & (z < max_range)
    x = (u - cx) / fx * z
    y = (v - cy) / fy * z
    pc = np.stack([x[ok], y[ok], z[ok]], 1)
    return pc @ np.asarray(cam_R).T + np.asarray(cam_pos)


def add_depth_noise(depth: np.ndarray, rng: np.random.Generator, sigma0: float = 0.002, sigma_z2: float = 0.0035) -> np.ndarray:
    """A stereo-depth style error: sigma = sigma0 + sigma_z2 * z^2 (a few mm near, about 5 mm at 1 m, 15 mm at 2 m). A stand-in until measured."""
    out = depth.copy()
    ok = out > 0
    out[ok] += rng.normal(0.0, 1.0, ok.sum()) * (sigma0 + sigma_z2 * out[ok] ** 2)
    return out


def fit_plane(points: np.ndarray, rng: np.random.Generator, iters: int = 300, tol: float = 0.012, max_tilt: float = 0.25):
    """Dominant near-vertical plane by RANSAC (normal's z component below `max_tilt`), refit by least squares. Returns (point, unit normal, inlier mask)."""
    best, best_n = None, 0
    n = len(points)
    if n < 50:
        return None
    for _ in range(iters):
        a, b, c = points[rng.integers(0, n, 3)]
        nv = np.cross(b - a, c - a)
        ln = np.linalg.norm(nv)
        if ln < 1e-9:
            continue
        nv /= ln
        if abs(nv[2]) > max_tilt:
            continue
        inl = np.abs((points - a) @ nv) < tol
        k = int(inl.sum())
        if k > best_n:
            best, best_n = (a, nv), k
    if best is None:
        return None
    a, nv = best
    inl = np.abs((points - a) @ nv) < tol
    p0 = points[inl].mean(0)
    _, _, vt = np.linalg.svd(points[inl] - p0, full_matrices=False)
    nv = vt[2]
    inl = np.abs((points - p0) @ nv) < tol
    return p0, nv, inl


def _gaussian_filter(img: np.ndarray, sigma: float = 1.0, truncate: float = 4.0) -> np.ndarray:
    """Separable Gaussian blur, equal to scipy's ndimage gaussian_filter(img, sigma) (mode 'reflect' = edge sample repeated, radius
    int(truncate * sigma + 0.5))."""
    r = int(truncate * sigma + 0.5)
    x = np.arange(-r, r + 1, dtype=float)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    out = np.asarray(img, dtype=float)
    for axis in range(out.ndim):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (r, r)
        padded = np.pad(out, pad, mode="symmetric")
        n = out.shape[axis]
        acc = np.zeros_like(out)
        for i, w in enumerate(k):
            acc += w * np.take(padded, np.arange(i, i + n), axis=axis)
        out = acc
    return out


def _nearest_fill(values: np.ndarray, filled: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Each empty cell (filled False) takes the value of the nearest filled cell (Euclidean on the grid), like scipy's
    distance_transform_edt(..., return_indices=True). Exact: the nearest filled cell always has an empty 4-neighbour (otherwise the neighbour
    toward the empty cell would be nearer), so only those boundary cells are searched. Ties may resolve to a different, equally near cell."""
    out = np.array(values, dtype=float, copy=True)
    if filled.all() or not filled.any():
        return out
    pad = np.pad(~filled, 1, constant_values=False)
    edge = filled & (pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:])
    src = np.argwhere(edge).astype(float)
    src_val = values[edge]
    dst = np.argwhere(~filled)
    for a in range(0, len(dst), chunk):
        d = dst[a:a + chunk].astype(float)
        d2 = ((d[:, None, :] - src[None, :, :]) ** 2).sum(-1)
        out[tuple(dst[a:a + chunk].T)] = src_val[np.argmin(d2, axis=1)]
    return out


def _label8(mask: np.ndarray) -> tuple:
    """8-connected component labels (1..n, 0 = background) in raster order of each component's first cell, like scipy's
    ndimage label(mask, structure=np.ones((3, 3)))."""
    lab = np.zeros(mask.shape, dtype=int)
    h, w = mask.shape
    n = 0
    for i0, j0 in np.argwhere(mask):
        if lab[i0, j0]:
            continue
        n += 1
        lab[i0, j0] = n
        stack = [(int(i0), int(j0))]
        while stack:
            i, j = stack.pop()
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, b = i + di, j + dj
                    if 0 <= a < h and 0 <= b < w and mask[a, b] and not lab[a, b]:
                        lab[a, b] = n
                        stack.append((a, b))
    return lab, n


def detect_handle(points: np.ndarray, roi_center: np.ndarray, roi_radius: float = 0.9, height_band: tuple = (0.6, 1.5), camera_pos: np.ndarray | None = None,
                  min_standoff_m: float = 0.012, max_standoff_m: float = 0.09, cell: float = 0.008, seed: int = 0) -> HandleEstimate | None:
    """Find the handle in `points` (world, from `depth_to_world`) near `roi_center` (where the door is: the stack's door detection or the map).

    The points are laid on the door plane's own 2-D grid (u along the plane horizontally, v up); each cell keeps the mean height of the points above
    the plane (their stand-off), the map is Gaussian-smoothed (this is what makes it tolerate depth noise), and the cells that stand off the plane are
    grouped and fitted in 2-D."""
    rng = np.random.default_rng(seed)
    d = np.linalg.norm(points[:, :2] - np.asarray(roi_center)[:2], axis=1)
    roi = points[(d < roi_radius) & (points[:, 2] > height_band[0] - 0.3) & (points[:, 2] < height_band[1] + 0.3)]
    fit = fit_plane(roi, rng)
    if fit is None:
        return None
    p0, nv, _ = fit
    cam = np.asarray(camera_pos if camera_pos is not None else roi.mean(0))
    if (cam - p0) @ nv < 0:
        nv = -nv                                                         # the normal points toward the camera
    ez = np.array([0.0, 0.0, 1.0])
    eu = np.cross(ez, nv)
    eu /= np.linalg.norm(eu)
    ev = np.cross(nv, eu)                                                # up in the plane
    rel = roi - p0
    u, v, off = rel @ eu, rel @ ev, rel @ nv
    band = (roi[:, 2] > height_band[0]) & (roi[:, 2] < height_band[1]) & (np.abs(u) < roi_radius)
    u, v, off = u[band], v[band], off[band]
    if len(u) < 50:
        return None
    iu, iv = np.floor((u - u.min()) / cell).astype(int), np.floor((v - v.min()) / cell).astype(int)
    shape = (iu.max() + 1, iv.max() + 1)
    sums, cnt = np.zeros(shape), np.zeros(shape)
    np.add.at(sums, (iu, iv), off)
    np.add.at(cnt, (iu, iv), 1)
    hmap = np.where(cnt > 0, sums / np.maximum(cnt, 1), 0.0)
    if (cnt == 0).any() and (cnt > 0).any():                             # a depth image samples the plane unevenly: fill the empty cells from the nearest filled one
        filled = _nearest_fill(hmap, cnt > 0)
    else:
        filled = hmap
    smooth = _gaussian_filter(filled, 1.0)                        # averages the noise; a median filter would erase a bar only 1-2 cells wide
    mask = (smooth > min_standoff_m) & (smooth < max_standoff_m)
    lab, n = _label8(mask)
    best, best_score, best_k = None, 0.0, 0
    for k in range(1, n + 1):
        cells = np.argwhere(lab == k)
        if len(cells) < 6:
            continue
        pu = u.min() + (cells[:, 0] + 0.5) * cell
        pv = v.min() + (cells[:, 1] + 0.5) * cell
        w8 = smooth[cells[:, 0], cells[:, 1]]
        c2 = np.array([pu.mean(), pv.mean()])
        q = np.stack([pu, pv], 1) - c2
        _, _, vt = np.linalg.svd(q, full_matrices=False)
        a2 = vt[0]
        t = q @ a2
        length = float(t.max() - t.min()) + cell
        width = float(np.ptp(q @ vt[1])) + cell
        if length > 0.45 or length < 0.03:
            continue                                                       # a wall step or a speck, not a handle
        elong = length / max(width, 1e-3)
        z_mid = p0[2] + c2[1] * ev[2]
        score = len(cells) * min(elong, 8.0) * (1.0 if 0.7 < z_mid < 1.3 else 0.5)
        if score > best_score:
            best_score, best, best_k = score, (c2, a2, length, width, elong, float(np.median(w8)), len(cells)), k
    if best is None:
        return None
    c2, a2, length, width, elong, _so_blur, ncell = best
    member = lab[iu, iv] == best_k
    so = float(np.percentile(off[member], 90)) if member.any() else _so_blur    # the near surface from the raw points (the smoothed map flattens a thin bar)
    width = max(width - cell, 0.008)                                          # the cell grid and the smoothing widen the blob by about a cell
    ax = a2[0] * eu + a2[1] * ev
    ax /= np.linalg.norm(ax)
    if abs(ax[2]) > 0.7:
        ax = ax * (1.0 if ax[2] >= 0 else -1.0)
    elif ax[0] < 0:
        ax = -ax
    tilt = float(np.degrees(np.arcsin(min(1.0, abs(ax[2])))))
    orient = "vertical" if tilt > 65 else ("horizontal" if tilt < 25 else "oblique")
    kind = "bar" if elong > 2.5 else ("knob" if elong < 1.8 else "unknown")
    centre = p0 + c2[0] * eu + c2[1] * ev + nv * (so - width / 2.0)         # the camera sees the near surface; the axis is half a width behind it
    conf = float(min(1.0, ncell / 60.0) * min(1.0, elong / 4.0))
    return HandleEstimate(kind, centre, ax, length, width, p0, nv, so - width / 2.0, ncell, conf, orient)
