import numpy as np


def pairs(points, origin, grid, offset=.1, fov=None):
    """Drop boundary pairs, invalid ranges and contradictory voxel supervision."""
    if offset <= 0:
        raise ValueError("Positive offset required")
    d = points - origin
    r = np.linalg.norm(d, axis=1)
    ok = np.isfinite(r) & (r > offset)
    delta = offset * d[ok] / r[ok, None]
    q = np.stack((points[ok] - delta, points[ok] + delta), 1)
    i = grid.index(q)
    inside = grid.valid(i).all(1)
    q, i = q[inside], i[inside]
    if fov is not None:
        keep = fov[tuple(i.transpose(2, 0, 1))].all(1)
        q, i = q[keep], i[keep]
    ids = np.ravel_multi_index(tuple(i.transpose(2, 0, 1)), grid.shape)
    conflict = np.intersect1d(ids[:, 0], ids[:, 1])
    keep = ~np.isin(ids, conflict).any(1)
    info = dict(returns=len(points), in_bounds=int(inside.sum()), in_fov=len(i),
                same_voxel=int((ids[:, 0] == ids[:, 1]).sum()), conflicts=int((~keep).sum()),
                accepted=int(keep.sum()))
    return q[keep].astype(np.float32), info


def sample_pairs(q, n, rng):
    if len(q) == 0:
        return np.zeros((n*2, 3), np.float32), np.full(n*2, 255, np.int64)
    idx = rng.choice(len(q), n, replace=len(q) < n)
    return q[idx].reshape(-1, 3), np.tile([0, 1], n)
