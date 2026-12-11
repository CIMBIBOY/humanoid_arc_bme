"""The packed-integer voxel de-duplication gives exactly what np.unique(axis=0) gave."""
import numpy as np

from humanoid_arc_bme.onboard.runtime.mapview import unique_voxels


def test_same_voxels_as_numpy_unique():
    rng = np.random.default_rng(0)
    for lo, hi, n in ((-50, 50, 5000), (-3, 3, 5000), (-2000, 2000, 20000), (-1, 1, 1)):
        v = rng.integers(lo, hi, (n, 3))
        assert np.array_equal(unique_voxels(v), np.unique(v, axis=0).astype(np.int32))
