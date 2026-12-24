"""Sample supervised voxel centres. Class quotas assume labels sorted during preparation."""
import numpy as np
import torch

from rolls.data.hirain import batch_points
from rolls.supervision.labels import IGNORE
from rolls.supervision.rays import sample_pairs


def sample_gt(frame, n, rng):
    counts = frame["counts"]
    total = int(counts.sum())
    if not total:
        return np.zeros(n, np.int64), np.full(n, IGNORE, np.int64)
    active = np.flatnonzero(counts)
    uniform = n // 2
    parts = [rng.integers(total, size=uniform)]
    start = np.cumsum(counts) - counts
    for i, k in enumerate(rng.permutation(active)):
        quota = (n - uniform + i) // len(active)
        parts.append(start[k] + rng.choice(counts[k], quota, replace=counts[k] < quota))
    pos = np.concatenate(parts)
    return frame["linear"][pos].astype(np.int64), frame["labels"][pos].astype(np.int64)


def batch(ds, rows, rng, device):
    frames = [ds.training(row["id"]) for row in rows]
    points, mask = batch_points([f["radar"] for f in frames], device)
    if ds.pretrain:
        samples = [sample_pairs(f["pairs"], ds.cfg["pairs"], rng) for f in frames]
        xyz, labels = (torch.from_numpy(np.stack(a)).to(device) for a in zip(*samples))
        height, hmask = (torch.from_numpy(np.stack([f[k] for f in frames])).to(device)
                         for k in ("height", "hmask"))
        return points, mask, xyz, labels, height, hmask
    samples = [sample_gt(f, ds.cfg["queries"], rng) for f in frames]
    ids, y = (torch.from_numpy(np.stack(a)).to(device) for a in zip(*samples))
    return points, mask, ds.grid.centres(ids), y
