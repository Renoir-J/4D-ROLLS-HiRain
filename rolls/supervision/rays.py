import numpy as np


def pairs(points, origin, grid, offset=.1, fov=None):
    """Drop boundary pairs, invalid ranges and contradictory voxel supervision."""
    if offset <= 0:
        raise ValueError("Positive offset required")
    origin = np.asarray(origin)
    if origin.shape not in ((3,), points.shape):
        raise ValueError("Expected one XYZ origin or one per return")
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


def sample_pairs(q, max_pairs, rng):
    """Keep all valid ray pairs unless this frame exceeds the optional cap."""
    if max_pairs is not None and len(q) > max_pairs:
        q = q[rng.choice(len(q), max_pairs, replace=False)]
    return q.reshape(-1, 3), np.tile(np.array([0, 1], dtype=np.int64), len(q))
