"""Repository-wide pytest setup: one math thread per test process.

torch, numpy's BLAS and OpenMP otherwise start a thread pool as wide as the machine for every test process; a full run then
occupies all cores and starves real-time processes on the same host (the behaviour supervisor's control loop of an Isaac
session overran its period). The tests are small; one thread is also faster for them. An explicit setting in the
environment wins.
"""

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

try:
    import torch

    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
except ImportError:  # torch is optional (export tests only)
    pass
