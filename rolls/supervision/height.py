import numpy as np


def height_map(radar, lidar, grid, fov=None):
    z = np.full(grid.shape[:2], -np.inf, np.float32)
    seen = np.zeros_like(z, dtype=bool)
    for points, radar_mode in ((radar, True), (lidar, False)):
        i = grid.index(points[:, :3])
        valid = grid.valid(i)
        if fov is not None:
            valid[valid] = fov[tuple(i[valid].T)]
        xy = tuple(i[valid, :2].T)
        if radar_mode:
            seen[xy] = True
        else:
            np.maximum.at(z, xy, points[valid, 2] - grid.lower[2])
    mask = seen & np.isfinite(z)
    return np.where(mask, z, 0), mask
