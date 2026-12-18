"""Per-acquisition free-space evidence. Positions are in the target ego frame."""
import os

import numpy as np

from rolls.supervision.labels import FREE, IGNORE


def linear(points, grid):
    idx = grid.index(points)
    ok = grid.valid(idx)
    return np.ravel_multi_index(idx[ok].T, grid.shape), ok


def traversed(origin, returns, grid, start=.5, margin=None):
    """Union of cells with a positive-length intersection before a measured hit.

    Split the finite segment at grid planes. Sampling *interval midpoints* covers
    grazing cells and skips zero-length edge contacts. Never extend a short ray.
    """
    origin = np.asarray(origin, dtype=float)
    returns = np.asarray(returns, dtype=float)
    margin = grid.size/2 if margin is None else margin
    if start < 0 or margin < 0:
        raise ValueError("Negative ray distance")
    if path := os.environ.get("ROLLS_RAY_LIB"):
        from rolls.multiframe.native import native_mask
        free = native_mask(path, origin, returns, grid, start, margin)
        free[linear(returns, grid)[0]] = False
        return free
    v = returns - origin
    length = np.linalg.norm(v, axis=1)
    good = length > start+margin
    unit = v[good] / length[good, None]
    dist = length[good]
    free = np.zeros(grid.count, bool)
    if len(dist):
        # Avoid carving behind a nearer collinear return. Do not collapse distinct rings.
        order = np.argsort(dist)
        _, first = np.unique(unit[order].round(8), axis=0, return_index=True)
        indices = order[first]
        planes = [lo + np.arange(size+1)*grid.size - origin[k]
                  for k, (lo, size) in enumerate(zip(grid.lower, grid.shape))]
        for i in range(0, len(indices), 1024):
            ids = indices[i:i+1024]
            u, end = unit[ids], dist[ids]-margin
            events = [np.full((len(ids), 1), start), end[:, None]]
            for k, offsets in enumerate(planes):
                speed = u[:, k, None]
                cuts = np.full((len(ids), len(offsets)), np.inf)
                np.divide(offsets, speed, out=cuts, where=np.abs(speed) > 1e-13)
                cuts[(cuts <= start) | (cuts >= end[:, None])] = np.inf
                events.append(cuts)
            t = np.concatenate(events, axis=1)
            t.sort(axis=1)
            a, b = t[:, :-1], t[:, 1:]
            row, col = np.nonzero(np.isfinite(b) & (b > a + 1e-10))
            mid = (a[row, col] + b[row, col]) * .5
            pos = origin + mid[:, None]*u[row]
            free[linear(pos, grid)[0]] = True
    # Respect all original terminations including objects later removed or relocated.
    free[linear(returns, grid)[0]] = False
    return free


def fuse(target, hits, free, protected, min_free=2, reject_ratio=2.):
    """Experimental vote rule, not an assertion about the production intersection."""
    if min_free < 1 or not np.isfinite(reject_ratio) or reject_ratio <= 0:
        raise ValueError("Invalid evidence limits")
    out = target.copy()
    occ = (out != IGNORE) & (out != FREE)
    reject = occ & ~protected & (hits > 0) & (free >= min_free) & (free >= reject_ratio*hits)
    out[(out == IGNORE) & (hits == 0) & (free >= min_free)] = FREE
    out[reject] = IGNORE
    return out, reject
