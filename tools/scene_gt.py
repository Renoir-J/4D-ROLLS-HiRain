"""Compact, resumable scene export. Uses the same geometry and ray rules as tools.multiframe."""
import argparse
from collections import Counter
from functools import lru_cache
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np

from rolls.multiframe.labels import SCAN_CONFIG

from rolls.common import digest, file_hash, write
from rolls.data.nuscenes import observed_gt, read_lidar, table
from rolls.data.transforms import Grid
from rolls.multiframe.boxes import Index
from rolls.multiframe.fusion import build, scan, split
from tools.multiframe import window


def generate(a, book, name, cfg, base):
    started = monotonic()
    frames = book.by_scene[name]
    grid = Grid(**cfg["grid"])
    positions = [i for i, d in enumerate(frames) if d["is_key_frame"]]
    if a.frame is not None:
        positions = [positions[a.frame]]
    selected = {d["token"]: d for pos in positions for d in window(frames, pos, a.radius)}
    data = []
    for d in selected.values():
        seg = a.segroot/"lidarseg"/a.version/(d["token"]+"_lidarseg.bin")
        data.append((d["token"], file_hash(a.root/d["filename"]), file_hash(seg) if d["is_key_frame"] else None))
    key = digest([base, data])
    dst = a.out/name
    package = dst/(name+".npz")
    stamp = dst/"summary.json"
    if stamp.exists():
        from rolls.common import read_json
        previous = read_json(stamp)
        if previous["key"] != key:
            raise ValueError(f"Different inputs or settings in {dst}. Choose a fresh output path")
        if package.exists() and file_hash(package) == previous["sha256"]:
            print("Verified", name, flush=True)
            return
    dst.mkdir(exist_ok=True, parents=True)
    seen = set()
    total = Counter()
    @lru_cache(maxsize=len(frames) if a.radius < 0 else 2*a.radius+2)
    def load(token):
        d = selected[token]
        official = book.baseline(d)
        fixed = book.corrected(d, official, a.max_gap, edge_seconds=a.edge_seconds)
        s = scan(book, a.root, a.version, d, a.segroot, (official, fixed))
        static, _, dropped = split(s, fixed, "geometry", a.margin, a.min_speed, .5)
        if token not in seen:
            total.update(points=len(s.points), retained_static=int(static.sum()), removed=int(dropped.sum()),
                         foreground_proxy_in_static=int((static & (s.labels == 2)).sum()))
            seen.add(token)
        # No further box queries on this partition. Release the temporary spatial index.
        s.tree = None
        return s

    rows, volumes, singles, masks, placements = [], [], [], [], []
    for n, pos in enumerate(positions):
        d = frames[pos]
        group = window(frames, pos, a.radius)
        sweeps = [load(x["token"]) for x in group]
        target = load(d["token"])
        rec = dict(version=a.version, sensors={"LIDAR_TOP": dict(token=d["token"], path=d["filename"],
                   to_ref=(np.linalg.inv(book.ego(d)) @ book.world(d)).round(10).tolist())})
        single = observed_gt(*read_lidar(a.root, rec, a.segroot), grid)
        gt, ev = build(sweeps, target, np.linalg.inv(book.ego(d)), single, grid, a, True, "geometry", True)
        occupied = (gt > 0) & (gt != 255)
        original = (single > 0) & (single != 255)
        if not np.array_equal(gt[original], single[original]) or (gt[ev["rejected"]] != 255).any():
            raise ValueError("Direct hits or unknown invariant failed")
        rows.append(dict(sample=d["sample_token"], lidar=d["token"], timestamp=d["timestamp"],
                         source_first=group[0]["token"], source_last=group[-1]["token"], sweeps=len(group),
                         single_occupied=int(original.sum()), single_known=int((single != 255).sum()),
                         occupied=int(occupied.sum()), known=int((gt != 255).sum()),
                         foreground=int((gt == 2).sum()), placed=int(ev["placed"].sum()),
                         conflict=int((occupied & (single == 0)).sum()), rejected=int(ev["rejected"].sum()),
                         added_in_unknown=int((occupied & (single == 255)).sum())))
        volumes.append(gt)
        singles.append(single)
        masks.append(np.packbits(ev["rejected"]))
        placements.append(np.packbits(ev["placed"]))
        print(f"{name} {n+1}/{len(positions)} {len(group)} scans {monotonic()-started:.1f}s", flush=True)
    tmp = dst/(name+".tmp.npz")
    np.savez_compressed(tmp, gt=np.stack(volumes), single=np.stack(singles), rejected=np.stack(masks),
                        placed=np.stack(placements), samples=np.array([r["sample"] for r in rows]),
                        source_tokens=np.array(list(selected)),
                        world_from_lidar=np.stack([book.world(d) for d in selected.values()]),
                        timestamps_us=np.array([d["timestamp"] for d in selected.values()], np.int64),
                        ego_from_world=np.stack([np.linalg.inv(book.ego(frames[p])) for p in positions]))
    with np.load(tmp, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["gt"], np.stack(volumes))
        np.testing.assert_array_equal(saved["single"], np.stack(singles))
    tmp.replace(package)
    summary = dict(scene=name, key=key, sha256=file_hash(package), protocol=base, sources=len(seen),
                   static_pool=dict(total), frames=rows, seconds=round(monotonic()-started, 2))
    write(stamp, summary)
    print("Verified", name, summary["sha256"], flush=True)
    load.cache_clear()


def run(a):
    meta = a.root/a.version
    cfg = SCAN_CONFIG
    scenes = sorted(r["name"] for r in table(meta/"scene.json").values())
    if a.scene:
        scenes = sorted(set(a.scene))
    names = scenes[a.shard::a.shards]
    if not names:
        raise ValueError("Empty shard")
    files = [Path("tools/scene_gt.py"), Path("tools/multiframe.py"), Path("rolls/data/nuscenes.py"),
             Path("rolls/data/transforms.py"), *Path("rolls/multiframe").glob("*.py"),
             Path("rolls/multiframe/traverse.cpp")]
    base = dict(method="nuCraft-inspired geometry proxy; no CMT/MapMOS", version=a.version,
                devkit=version("nuscenes-devkit"), grid=cfg["grid"], radius=a.radius, edge_seconds=a.edge_seconds,
                margin=a.margin, min_speed=a.min_speed, max_gap=a.max_gap, min_free=a.min_free,
                reject_ratio=a.reject_ratio, ray_backend="native" if os.getenv("ROLLS_RAY_LIB") else "numpy",
                code=digest({str(p): file_hash(p) for p in files}),
                metadata=digest({p.name: file_hash(p) for p in sorted(meta.glob("*.json"))}))
    book = Index(meta, set(names))
    for name in names:
        generate(a, book, name, cfg, base)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "segroot", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--version", default="v1.0-mini", choices=["v1.0-mini", "v1.0-trainval"])
    p.add_argument("--scene", action="append")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--frame", type=int, help="Optional zero-based single target for smoke tests")
    p.add_argument("--radius", type=int, default=-1)
    p.add_argument("--edge-seconds", type=float, default=.25)
    p.set_defaults(max_gap=1, margin=.4, min_speed=.5, mos_threshold=.5, min_free=2, reject_ratio=2.)
    a = p.parse_args()
    if not 0 <= a.shard < a.shards or a.radius < -1 or not 0 <= a.edge_seconds <= .5:
        p.error("Invalid window or shard")
    run(a)
