"""Measured-beam diagnostics. Distances in metres, no fabricated maximum-range hits."""
import numpy as np
from scipy.spatial import cKDTree


def chamfer(a, b):
    if not len(a) or not len(b):
        return None
    return float(.5 * (cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()))


def render(occupied, points, origin, grid, limit=None):
    points = points[grid.valid(grid.index(points))]
    if limit is not None and len(points) > limit:
        points = points[np.linspace(0, len(points)-1, limit, dtype=int)]
    d = points-origin
    depth = np.linalg.norm(d, axis=1)
    u = d / np.maximum(depth[:, None], 1e-6)
    # Use the analytical exit distance; query beyond the measured return if still in the ROI.
    lower = np.asarray(grid.lower, np.float32)
    upper = lower + np.asarray(grid.shape, np.float32) * grid.size
    speed = np.where(np.abs(u) < 1e-8, 1e-8, u)
    end = ((np.where(speed > 0, upper, lower)-origin)/speed).min(axis=1)
    estimate = np.full(len(depth), np.nan)
    for start in range(0, len(depth), 1024):
        sl = slice(start, start+1024)
        r = np.arange(.5, end[sl].max(initial=0), grid.size/2, dtype=np.float32)
        if not len(r):
            continue
        valid = r[None] < end[sl, None]
        indices = []
        for k, n in enumerate(grid.shape):
            x = ((origin[k]-lower[k])+u[sl, k, None]*r[None])/grid.size
            valid &= (x >= 0) & (x < n)
            indices.append(x.astype(np.int32).clip(0, n-1))
        hits = occupied[tuple(indices)] & valid
        estimate[sl] = np.where(hits.any(1), r[hits.argmax(1)], np.nan)
    ok = np.isfinite(estimate)
    error = np.abs(estimate[ok] - depth[ok])
    reconstructed = origin + u[ok]*estimate[ok, None]
    return dict(rays=len(depth), hits=int(ok.sum()), abs_sum=float(error.sum()),
                sq_sum=float((error**2).sum()), rel_sum=float((error/depth[ok]).sum()),
                cd=chamfer(points, reconstructed))


def aggregate(rows):
    total = {k: sum(r[k] for r in rows) for k in ("rays", "hits", "abs_sum", "sq_sum", "rel_sum")}
    n, m = total["rays"], total["hits"]
    cds = [r["cd"] for r in rows if r["cd"] is not None]
    return dict(rays=n, hits=m, miss=1-m/n if n else None, mae=total["abs_sum"]/m if m else None,
                rmse=(total["sq_sum"]/m)**.5 if m else None, absrel=total["rel_sum"]/m if m else None,
                cd=float(np.mean(cds)) if cds else None, frames_cd=len(cds))
