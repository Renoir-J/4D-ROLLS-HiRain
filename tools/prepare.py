"""Prepare a manifest of paired radar/LiDAR scans or radar/offline GT."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from rolls.common import config, file_hash, write
from rolls.data.hirain import Dataset, geometry_frame, load_frame
from rolls.supervision.labels import CLASSES, GEOMETRY_SCHEMA, IGNORE, SCHEMA, validate_labels


def sparse(target):
    target = validate_labels(target)
    ids = np.flatnonzero(target != IGNORE).astype(np.int64)
    values = target.ravel()[ids]
    order = np.argsort(values, kind="stable")
    return dict(linear=ids[order], labels=values[order], counts=np.bincount(values, minlength=4))


def process(root, row, cfg, out):
    token = row["id"]
    if cfg.get("stage") == "stage1":
        arrays = geometry_frame(root, row, cfg)
        radar = arrays.pop("radar")
        summary = dict(pairs=len(arrays["pairs"]), heights=int(arrays["hmask"].sum()))
    else:
        frame = load_frame(root, row, cfg)
        radar, target = frame["radar"], frame["target"]
        arrays = sparse(target)
        summary = dict(counts=arrays["counts"].tolist(), ignore=int(target.size-len(arrays["labels"])))
    inputs = out/"radar"/(token+".npy")
    labels = out/"labels"/(token+".npz")
    np.save(inputs, radar)
    np.savez(labels, **arrays)
    if "scene" in row:
        summary["scene"] = row["scene"]
    return dict(id=token, split=row["split"], clip=row["clip"],
                radar=len(radar), files=[file_hash(inputs), file_hash(labels)], **summary)


def prepare(a):
    if a.workers < 1:
        raise ValueError("Expected a positive worker count")
    cfg = config(a.config)
    ds = Dataset(a.manifest, cfg)
    ds.audit_files()
    for name in ("radar", "labels"):
        (a.out/name).mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(lambda row: process(ds.root, row, cfg, a.out), ds.rows))
    if ds.pretrain:
        if not any(r["split"] == "train" and r["pairs"] and r["radar"] for r in rows):
            raise ValueError("No training frames with radar and usable surface pairs")
        meta = dict(schema=GEOMETRY_SCHEMA)
    else:
        meta = dict(schema=SCHEMA, classes=CLASSES)
    write(a.out/"prepared.json", dict(**meta, config=cfg, rows=rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    prepare(p.parse_args())


if __name__ == "__main__":
    main()
