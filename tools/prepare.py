"""Prepare only radar points and final OCC targets. No training is performed.

nuScenes: --root NUSC --splits splits.py --gt-root EXTRACTED --out NEW_DIRECTORY
HiRain:   --manifest frames.jsonl --config configs/base.json --out NEW_DIRECTORY
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from rolls.common import config, file_hash, read_json, write
from rolls.data.hirain import Dataset, load_frame
from rolls.data.nuscenes import index, read_radar
from rolls.data.occupancy import LOS_BITS, grid_config, read_target
from rolls.data.transforms import Grid
from rolls.supervision.labels import CLASSES, IGNORE, SCHEMA, validate_labels


def sparse(target):
    target = validate_labels(target)
    ids = np.flatnonzero(target != IGNORE).astype(np.int32)
    values = target.ravel()[ids]
    order = np.argsort(values, kind="stable")
    return dict(linear=ids[order], labels=values[order], counts=np.bincount(values, minlength=4))


def process(root, row, cfg, out, gt_root=None, record=None):
    grid = Grid(**cfg["grid"])
    token = row["id"]
    if gt_root is not None:
        lidar = row["sensors"]["LIDAR_TOP"]["token"]
        path = gt_root / row["scene"] / (lidar + ".npz")
        if (record["scene"] != row["scene"] or record["sample"] != token
                or record["lidar"] != lidar or file_hash(path) != record["sha256"]):
            raise ValueError(f"GT manifest mismatch for {token}")
        target = read_target(path, row, grid, cfg["visibility"])
        points, _ = read_radar(root, row, cfg["max_dt_ms"])
        radar = points[grid.valid(grid.index(points))]
    else:
        frame = load_frame(root, row, cfg)
        radar, target = frame["radar"], frame["target"]
    arrays = sparse(target)
    inputs = out/"radar"/(token+".npy")
    labels = out/"labels"/(token+".npz")
    np.save(inputs, radar)
    np.savez(labels, **arrays)
    return dict(id=token, split=row["split"], clip=row["clip"], scene=row.get("scene", row["clip"]),
                radar=len(radar), counts=arrays["counts"].tolist(), ignore=int(grid.count-len(arrays["labels"])),
                files=[file_hash(inputs), file_hash(labels)])


def prepare(a):
    if a.workers < 1:
        raise ValueError("Expected a positive worker count")
    cfg = config(a.config or ("configs/base.json" if a.manifest else "configs/nuscenes.json"))
    records = {}
    if a.manifest:
        if a.resolution or a.visibility or a.protocol or a.splits:
            raise ValueError("Manifest targets use the configured grid and optional per-frame FOV")
        ds = Dataset(a.manifest, cfg)
        ds.audit_files()
        root, rows = ds.root, ds.rows
    else:
        root = a.root
        if a.protocol:
            protocol = read_json(a.protocol/"protocol.json")
            path = Path(protocol["index"])
            if file_hash(path) != protocol["index_sha256"]:
                raise ValueError("Changed nuScenes index")
            with path.open() as stream:
                rows = [json.loads(line) for line in stream]
        elif a.splits:
            rows = list(index(root, a.version, a.splits))
        else:
            raise ValueError("Provide --splits or --protocol for nuScenes")
        cfg["grid"] = grid_config(a.resolution or cfg["grid"]["size"])
        cfg["visibility"] = a.visibility or cfg.get("visibility", "completion")
        manifest = read_json(a.gt_root/"manifest.json")
        records = {r["lidar"]: r for r in manifest["records"]}
        expected = {r["sensors"]["LIDAR_TOP"]["token"] for r in rows}
        if (manifest["status"] != "complete" or manifest["frames"] != len(rows)
                or len(records) != len(manifest["records"]) or len(records) != len(rows)
                or records.keys() != expected or len({r["id"] for r in rows}) != len(rows)
                or manifest["counts_order"] != [0, 1, 2, 3, 255] or manifest["priority"] != [3, 1, 2]):
            raise ValueError("Require exact GT coverage and production label order")
    if not rows:
        raise ValueError("Empty dataset")
    for name in ("radar", "labels"):
        (a.out/name).mkdir(parents=True, exist_ok=False)

    def encode(row):
        rec = records[row["sensors"]["LIDAR_TOP"]["token"]] if a.gt_root else None
        return process(root, row, cfg, a.out, a.gt_root, rec)

    with ThreadPoolExecutor(a.workers) as pool:
        results = list(pool.map(encode, rows))
    write(a.out/"prepared.json", dict(schema=SCHEMA, classes=CLASSES, config=cfg, rows=results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--gt-root", type=Path)
    source.add_argument("--manifest", type=Path)
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--splits", type=Path)
    inputs.add_argument("--protocol", type=Path)
    p.add_argument("--root", type=Path, default=Path("local/nuscenes"))
    p.add_argument("--version", choices=("v1.0-mini", "v1.0-trainval"), default="v1.0-mini")
    p.add_argument("--config", type=Path)
    p.add_argument("--resolution", type=float, choices=(.2, .4))
    p.add_argument("--visibility", choices=LOS_BITS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    prepare(p.parse_args())


if __name__ == "__main__":
    main()
