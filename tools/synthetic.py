"""Deterministic simulated first returns for software checks only. No sensor accuracy claim."""
import argparse
import json
from pathlib import Path

import numpy as np

from rolls.common import config, write
from rolls.data.transforms import Grid


def scene(grid, rng, frame):
    # Rays through a fan of directions intersect a sloped road or a front face.
    slope = rng.uniform(-.009, .009)
    ys, zs = np.meshgrid(np.linspace(-.76, .76, 400), np.linspace(-.34, .075, 84))
    u = np.stack((np.ones(ys.size), ys.ravel(), zs.ravel()), -1)
    c = np.array([0., 0., .1])
    x = np.where(u[:, 2] < slope, -1.5 / np.minimum(u[:, 2] - slope, -1e-6), np.inf)
    cls = np.full(len(x), 13, dtype=np.uint8)
    # Several fixed obstacles and vehicles, including a distant return.
    faces = [(10, 4, 2.5, 4, 11), (17, -4, 2.2, 1.6, 12), (34, 4, 3, 2.8, 12),
             (22, -11, 5, 4, 11), (54, -8, 8, 3, 11), (71, 10, 3, 2, 12)]
    for depth, lateral, width, height, label in faces:
        d = round((depth + rng.uniform(-2, 2)) / grid.size) * grid.size + rng.uniform(-.035, .035)
        floor = -1.4 + d*slope
        z = c[2] + d*u[:, 2]
        hit = ((x > d) & (np.abs(d*u[:, 1] - lateral - rng.uniform(-.8, .8)) < width/2)
               & (z >= floor) & (z < floor + height))
        x[hit], cls[hit] = d, label
    # Only mark voxels traversed by a measured beam. No extrapolation behind the first hit.
    good = x < 102.4
    p = c + u[good] * x[good, None]
    inside = grid.valid(grid.index(p))
    p, labels = p[inside], cls[good][inside]
    raw = np.full(grid.shape, 255, np.uint8)
    for block in np.array_split(p, 16):
        n = np.linalg.norm(block-c, axis=1)
        d = np.arange(0, n.max(initial=0), grid.size/2)
        sel = np.nonzero(d[None] < n[:, None] - .12)
        q = c + (block[sel[0]] - c) * (d[sel[1]] / n[sel[0]])[:, None]
        idx = grid.index(q)
        raw[tuple(idx[grid.valid(idx)].T)] = 10
    ijk = grid.index(p)
    for label in (13, 11, 12):
        raw[tuple(ijk[labels == label].T)] = label
    if frame < 16 and frame % 4 == 1:
        raw[np.isin(raw, [11, 13])] = 14
    if frame < 16 and frame % 4 == 2:
        raw[(raw == 11) & (rng.random(grid.shape) < .3)] = 15
    sel = rng.random(len(p)) < .065
    radar = p[sel] + rng.normal(0, [.04, .04, .065], (sel.sum(), 3))
    return radar.astype(np.float32), (p-c).astype(np.float32), raw, c


def generate(root, cfg):
    if not cfg.get("synthetic"):
        raise ValueError("Use the synthetic configuration")
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for i in range(24):
        split = "train" if i < 16 else "dev" if i < 20 else "val"
        stem = f"sim_{i:03d}"
        radar, lidar, raw, c = scene(Grid(**cfg["grid"]), rng, i)
        t = np.eye(4)
        t[:3, 3] = c
        stamp = 1_000_000_000 + i*100_000_000
        row = dict(id=stem, synthetic=True, split=split, clip=f"clip_{i//2}", scene=f"scene_{i//2}",
                   ref_ns=stamp, radar_ns=stamp, lidar_ns=stamp, radar_to_ego=np.eye(4).tolist(),
                   lidar_to_ego=t.tolist())
        for key, data in [("radar", radar), ("lidar", lidar), ("gt", raw)]:
            row[key] = stem + "_" + key + ".npy"
            np.save(root / row[key], data)
        rows.append(row)
    write(root / "frames.jsonl", "".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("local/sim"))
    p.add_argument("--config", default="configs/debug.json")
    a = p.parse_args()
    generate(a.root, config(a.config))
