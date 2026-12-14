"""Pure-numpy distance between convex polytopes (vertex sets): GJK for the separation distance, SAT over facet normals for an upper bound
of the penetration depth.  No Isaac / PhysX import, unit-tested against brute force in test_convex.py."""
from __future__ import annotations

import itertools

import numpy as np


def hull(points: np.ndarray):
    """Vertices (n,3) and unit facet normals (m,3) of the convex hull of `points`."""
    from scipy.spatial import ConvexHull

    h = ConvexHull(np.asarray(points, dtype=np.float64))
    v = h.points[h.vertices]
    n = h.equations[:, :3]
    n = np.unique(np.round(n, 4), axis=0)
    return v, n


def _closest_on_subsets(S: list, must_last: bool):
    """Closest point to the origin of conv(S); returns (point, indices of the supporting sub-simplex, barycentric weights).
    Johnson: the optimum contains the newest vertex S[-1] unless the old simplex was already optimal (never the case after a support step)."""
    k = len(S)
    best = None
    idx = list(range(k))
    last = k - 1
    for r in range(1, k + 1):
        for sub in itertools.combinations(idx, r):
            if must_last and last not in sub:
                continue
            P = np.array([S[i] for i in sub])
            if r == 1:
                lam = np.array([1.0])
            else:
                D = P[1:] - P[0]                      # affine hull: P0 + sum_j mu_j D_j; minimise |P0 + mu D|
                G = D @ D.T
                try:
                    mu = np.linalg.solve(G, -D @ P[0])
                except np.linalg.LinAlgError:
                    continue
                lam = np.concatenate([[1.0 - mu.sum()], mu])
            if (lam < -1e-12).any():
                continue
            pt = lam @ P
            d2 = pt @ pt
            if best is None or d2 < best[0] - 1e-18:
                best = (d2, pt, sub, lam)
    return best


def gjk_distance(A: np.ndarray, B: np.ndarray, tol: float = 1e-9, max_iter: int = 60):
    """Euclidean distance between conv(A) and conv(B) (0 if they overlap) and the closest-point pair (pa, pb) (meaningless if overlap)."""
    v = A[0] - B[0]
    S = [v.copy()]
    SA = [A[0]]
    SB = [B[0]]
    for _ in range(max_iter):
        nv = np.linalg.norm(v)
        if nv < tol:
            return 0.0, None, None
        ia = int(np.argmax(A @ (-v)))
        ib = int(np.argmax(B @ v))
        w = A[ia] - B[ib]
        if nv * nv - v @ w < tol * max(1.0, nv * nv) * 1e-3 or nv * nv - v @ w < 1e-14:
            break
        S.append(w); SA.append(A[ia]); SB.append(B[ib])
        d2, pt, sub, lam = _closest_on_subsets(S, True)
        S = [S[i] for i in sub]; SA = [SA[i] for i in sub]; SB = [SB[i] for i in sub]
        v = pt
        if len(S) == 4 and d2 < 1e-18:
            return 0.0, None, None
    lam = None
    # closest points: recover barycentric weights of v in the final simplex
    P = np.array(S)
    if len(S) == 1:
        lam = np.array([1.0])
    else:
        D = P[1:] - P[0]
        mu = np.linalg.lstsq(D @ D.T, -D @ P[0], rcond=None)[0]
        lam = np.concatenate([[1.0 - mu.sum()], mu])
    pa = lam @ np.array(SA)
    pb = lam @ np.array(SB)
    return float(np.linalg.norm(v)), pa, pb


def penetration_depth_ub(A: np.ndarray, B: np.ndarray, axes: np.ndarray) -> float:
    """Upper bound of the penetration depth of two overlapping convex sets: the smallest overlap of the projections on the given axes
    (facet normals of both hulls; the exact depth would also need the edge-edge cross products)."""
    pa = A @ axes.T
    pb = B @ axes.T
    ov = np.minimum(pa.max(0) - pb.min(0), pb.max(0) - pa.min(0))
    return float(max(ov.min(), 0.0))
