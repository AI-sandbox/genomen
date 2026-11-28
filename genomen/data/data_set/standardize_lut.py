"""Genotype standardization via per-variant 4-entry lookup table.

A PLINK genotype is 0, 1, 2 or missing (-127), so ``(g - mean_j) / std_j`` takes at most four
values per variant. Precomputing the 3-entry table per variant and applying it in one parallel
pass writes the float32 output without full-size intermediate arrays and is bit-identical to
``(X.astype(np.float32) - mean) / std`` with missing or zero-SD columns set to 0.
"""

import os

import numba
import numpy as np
import numpy.typing as npt


@numba.njit(parallel=True, cache=True)
def _standardize_kernel(X, lut, mean, std, out):
    n, p = X.shape
    for i in numba.prange(n):
        for j in range(p):
            g = X[i, j]
            if 0 <= g <= 2:
                out[i, j] = lut[j, g]
            elif g == -127 or std[j] <= np.float32(0.0):
                out[i, j] = np.float32(0.0)
            else:
                out[i, j] = (np.float32(g) - mean[j]) / std[j]


def standardize_int8(
    X: npt.NDArray[np.int8], mean: npt.NDArray[np.float32], std: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    mean = np.ascontiguousarray(mean, dtype=np.float32)
    std = np.ascontiguousarray(std, dtype=np.float32)
    valid_sd = std > np.float32(0.0)
    safe_std = np.where(valid_sd, std, np.float32(1.0)).astype(np.float32)
    lut = np.ascontiguousarray(
        np.stack(
            [
                np.where(valid_sd, (np.float32(g) - mean) / safe_std, np.float32(0.0))
                for g in (0, 1, 2)
            ],
            axis=1,
        ),
        dtype=np.float32,
    )
    out = np.empty(X.shape, dtype=np.float32)
    avail = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    )
    numba.set_num_threads(min(numba.config.NUMBA_NUM_THREADS, avail))
    _standardize_kernel(X, lut, mean, std, out)
    return out
