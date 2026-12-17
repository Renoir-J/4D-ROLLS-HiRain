import numpy as np
import torch

from rolls.data.hirain import batch_points
from rolls.supervision.rays import sample_pairs


def sample_gt(f, n, rng, balanced=False, binary=False):
    """Fixed class quotas for tests. For real data mix uniform and stratified draws."""
    counts = f["counts"]
    if binary:
        counts = np.array([counts[0], counts[1:].sum()])
    if balanced and not binary:
        counts = counts[:4]
    total = int(counts.sum())
    if not total:
        return np.zeros(n, np.int64), np.full(n, 255, np.int64)
    n_uniform = 0 if balanced else n // 2
    active = np.flatnonzero(counts)
    parts = [rng.integers(total, size=n_uniform)]
    start = np.cumsum(counts)-counts
    for i, k in enumerate(active):
        quota = (n-n_uniform+i)//len(active)
        parts.append(start[k] + rng.choice(counts[k], quota, replace=counts[k] < quota))
    pos = np.concatenate(parts)
    return f["linear"][pos].astype(np.int64), f["labels"][pos].astype(np.int64)


def tensor(items, device):
    return torch.from_numpy(np.stack(items)).to(device)


def batch(ds, rows, stage, rng, device, fixed=False):
    frames = [ds.training(r["id"]) for r in rows]
    cfg = ds.cfg
    using_rays = stage in ("teacher", "stage1", "stage2")
    distill = stage == "stage2"
    source = "lidar" if stage == "teacher" else "radar"
    inputs = batch_points([f[source] for f in frames], device)
    aux = {}
    if using_rays:
        sampled = [sample_pairs(f["pairs"], cfg["pairs"], rng) for f in frames]
        xyz, y = [tensor(a, device) for a in zip(*sampled)]
        if stage != "teacher":
            aux["height"] = tensor([f["height"] for f in frames], device)
            aux["hmask"] = tensor([f["hmask"] for f in frames], device)
        if distill:
            aux["lidar"] = batch_points([f["lidar"] for f in frames], device)
    if not using_rays or stage in ("teacher", "stage2"):
        gt = [sample_gt(f, cfg["queries"], np.random.default_rng(cfg["seed"]+i) if fixed else rng,
                        balanced=fixed, binary=using_rays) for i, f in enumerate(frames)]
        ids, classes = [tensor(a, device) for a in zip(*gt)]
        q = ds.grid.centres(ids)
        if not using_rays:
            xyz, y = q, classes
        elif stage == "teacher":
            # Occupied endpoints and traversed free space are observed from LiDAR alone.
            xyz, y = torch.cat([xyz, q], 1), torch.cat([y, classes], 1)
        else:
            aux.update(map_xyz=q, map_labels=classes)
    return inputs, xyz, y, aux
