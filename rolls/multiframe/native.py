"""Load only an explicitly requested local build of the finite-ray accelerator."""
from ctypes import CDLL, c_double, c_int64
from functools import lru_cache

import numpy as np
from numpy.ctypeslib import ndpointer


@lru_cache(maxsize=1)
def entry(path):
    fn = CDLL(path).trace
    d = ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [d, d, c_int64, d, ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
                   c_double, c_double, c_double, ndpointer(dtype=np.bool_, flags="C_CONTIGUOUS")]
    fn.restype = None
    return fn


def native_mask(path, origin, returns, grid, start, margin):
    points = np.ascontiguousarray(returns, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or origin.shape != (3,) or grid.count >= 2**31:
        raise ValueError("Invalid traversal shape")
    mask = np.zeros(grid.count, bool)
    entry(path)(np.ascontiguousarray(origin, dtype=np.float64), points, len(points),
                np.asarray(grid.lower, np.float64), np.asarray(grid.shape, np.int32),
                grid.size, start, margin, mask)
    return mask
