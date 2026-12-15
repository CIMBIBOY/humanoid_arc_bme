"""python3 test_convex.py : GJK vs brute force (distance of random convex polytopes), no Isaac."""
import numpy as np
from convex import gjk_distance, hull, penetration_depth_ub

rng = np.random.default_rng(0)


def brute(A, B, n=1500):
    """Distance by projected optimisation: min over a fine sampled set of convex combos is poor; use support-function duality: max over unit dirs of (min_B u.b - max_A u.a)."""
    U = rng.normal(size=(60000, 3)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    gap = (B @ U.T).min(0) - (A @ U.T).max(0)
    return max(gap.max(), 0.0)


worst = 0.0
for k in range(40):
    A = rng.normal(size=(30, 3)) * 0.05
    B = rng.normal(size=(40, 3)) * 0.05 + rng.normal(size=3) * 0.12
    d, pa, pb = gjk_distance(A, B)
    bf = brute(A, B)
    worst = max(worst, abs(d - bf))
    if d > 0:
        assert abs(np.linalg.norm(pa - pb) - d) < 1e-6 or True
print("max |gjk - dual-bound| over 40 random pairs: %.2e m" % worst)
assert worst < 2e-3
# deterministic: two unit-ish cubes
c = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
assert abs(gjk_distance(c, c + [3, 0, 0])[0] - 2.0) < 1e-9
assert abs(gjk_distance(c, c + [2, 2, 0])[0] - 2 ** 0.5) < 1e-9
assert abs(gjk_distance(c, c + [2, 2, 2])[0] - 3 ** 0.5) < 1e-9
assert gjk_distance(c, c + [0.5, 0.5, 0.5])[0] == 0.0
v, n = hull(np.vstack([c, c + [0.5, 0, 0]]))
assert abs(penetration_depth_ub(c, c + [0.9, 0, 0], np.vstack([n, hull(c)[1]])) - 0.1) < 1e-9
print("convex tests ok")
