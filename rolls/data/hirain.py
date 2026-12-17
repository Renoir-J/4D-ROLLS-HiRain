"""Manifest-relative input. Loading a radar frame never opens supervision files."""
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from rolls.common import digest, file_hash, read_json
from rolls.data.transforms import Grid, aligned, apply, rae
from rolls.supervision.labels import BG, IGNORE, ground_votes, remap


def pcd(path):
    with open(path, "rb") as f:
        header = {}
        while "DATA" not in header:
            line = f.readline()
            if not line:
                raise ValueError("Missing PCD DATA")
            fields = line.decode("ascii").split()
            if fields and not fields[0].startswith("#"):
                header[fields[0].upper()] = fields[1:]
        names = header["FIELDS"]
        counts = list(map(int, header.get("COUNT", ["1"] * len(names))))
        n = int(header["POINTS"][0]) if "POINTS" in header else int(header["WIDTH"][0])*int(header["HEIGHT"][0])
        mode = header["DATA"][0]
        if mode == "ascii":
            a = np.loadtxt(f, ndmin=2) if n else np.empty((0, sum(counts)))
            if a.shape != (n, sum(counts)):
                raise ValueError("Bad PCD shape")
            return {name: a[:, i] for name, i, count in zip(names, np.cumsum([0]+counts), counts) if count == 1}
        if mode != "binary":
            raise ValueError("Convert compressed PCD to binary or ASCII first")
        dtype = [(name, "<" + typ.lower() + size, (count,))
                 for name, typ, size, count in zip(names, header["TYPE"], header["SIZE"], counts, strict=True)]
        a = np.fromfile(f, dtype=dtype, count=n)
        if len(a) != n:
            raise ValueError("Truncated PCD")
        return {name: a[name][:, 0] for name, count in zip(names, counts) if count == 1}


def columns(path):
    path = Path(path)
    if path.suffix.lower() == ".pcd":
        return pcd(path)
    if path.suffix.lower() == ".json":
        obj = read_json(path)
        pts = obj["points"] if isinstance(obj, dict) else obj
        if pts and isinstance(pts[0], dict):
            return {k: np.asarray([p[k] for p in pts]) for k in pts[0]}
        names = obj["fields"]
        return dict(zip(names, np.asarray(pts).reshape(len(pts), len(names)).T))
    if path.suffix.lower() == ".npy":
        a = np.load(path, allow_pickle=False)
        if a.dtype.names:
            return {k: a[k] for k in a.dtype.names}
        if a.ndim == 2 and a.shape[1] == 3:
            return dict(zip("xyz", a.T))
    raise ValueError(f"Unsupported point file {path}")


def cloud(root, rec, sensor, features=()):
    fields = columns(root / rec[sensor])
    names = rec.get(sensor + "_fields", {})
    def get(key):
        return np.asarray(fields[names.get(key, key)], dtype=np.float64)

    if names.get("x", "x") in fields:
        xyz = np.column_stack([get(k) for k in "xyz"])
        good = np.isfinite(xyz).all(1)
    else:
        xyz = rae(get("range"), get("azimuth"), get("elevation"), rec[sensor + "_unit"])
        good = np.isfinite(xyz).all(1) & (get("range") >= 0)
    if names.get("valid", "valid") in fields:
        good &= get("valid") == 1
    t = aligned(rec, sensor)
    pts = np.column_stack([apply(xyz, t)] + [get(k) for k in features]).astype(np.float32)
    good &= np.isfinite(pts).all(axis=1)
    return pts[good], t[:3, 3].astype(np.float32), good


def radar_only(root, rec, cfg):
    pts, _, _ = cloud(root, rec, "radar", cfg["features"])
    grid = Grid(**cfg["grid"])
    return pts[grid.valid(grid.index(pts[:, :3]))]


def load_frame(root, rec, cfg):
    grid = Grid(**cfg["grid"])
    radar = radar_only(root, rec, cfg)
    sample = dict(id=rec["id"], radar=radar, origin=np.zeros(3, np.float32),
                  lidar=np.empty((0, 3), np.float32))
    if rec.get("lidar"):
        pts, origin, good = cloud(root, rec, "lidar")
        sample.update(lidar=pts, origin=origin)
    if rec.get("gt"):
        raw = np.load(root / rec["gt"], allow_pickle=False)
        if raw.shape != grid.shape:
            raise ValueError(f"GT must be XYZ {grid.shape}, got {raw.shape}")
        target = remap(raw, cfg["mapping"])
    else:
        target = np.full(grid.shape, IGNORE, np.uint8)
    legacy = np.ones(grid.shape, bool)
    if rec.get("legacy_mask"):
        legacy = np.load(root / rec["legacy_mask"], allow_pickle=False)
        if legacy.shape != grid.shape or not np.isin(legacy, [0, 1]).all():
            raise ValueError("Invalid original evaluator mask")
        legacy = legacy.astype(bool)
    elif cfg["legacy_ground"] == "mask" and rec.get("gt"):
        raise ValueError("Need original evaluator mask for this protocol")
    if rec.get("fov"):
        fov = np.load(root / rec["fov"], allow_pickle=False)
        if fov.shape != grid.shape or not np.isin(fov, [0, 1]).all():
            raise ValueError("Invalid FoV mask")
        target[~fov.astype(bool)] = IGNORE
        sample["fov"] = fov.astype(bool)
    sample["pseudo"] = np.zeros(grid.shape, bool)
    if rec.get("votes"):
        if not rec.get("votes_verified") or not rec.get("lidar"):
            raise ValueError("Point masks require verified segmentation and aligned LiDAR")
        scores = np.load(root / rec["votes"], allow_pickle=False)[good]
        sample.update(ground_votes(target, pts, scores, grid, cfg.get("confidence", .9)))
    sample.update(target=target, bg_only=target == BG, legacy=legacy)
    return sample


def batch_points(arrays, device):
    # Keep a masked padding row for an all-empty batch.
    rows = [torch.from_numpy(a if a.flags.writeable else a.copy()) for a in arrays]
    lengths = torch.tensor([len(a) for a in rows])
    if not lengths.max():
        rows[0] = torch.zeros(1, arrays[0].shape[-1])
    padded = pad_sequence(rows, batch_first=True)
    mask = torch.arange(padded.shape[1])[None] < lengths[:, None]
    return padded.to(device), mask.to(device)


class Dataset:
    def __init__(self, manifest, cfg):
        path = Path(manifest)
        self.root, self.cfg = path.parent, cfg
        self.rows = [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
        self.splits = {k: [] for k in ("train", "dev", "val", "test")}
        seen, ids, scans = {}, set(), set()
        for row in self.rows:
            split = row["split"]
            if bool(row.get("synthetic")) != bool(cfg.get("synthetic")):
                raise ValueError("Keep real and synthetic runs separate")
            if not re.fullmatch(r"[A-Za-z0-9_-]+", row["id"]) or row["id"].lower() in ids:
                raise ValueError("Unsafe or repeated frame ID")
            ids.add(row["id"].lower())
            for key in ("clip", "scene"):
                if key == "scene" and key not in row:
                    continue
                token = (key, str(row[key]).strip().casefold())
                if not token[1] or seen.setdefault(token, split) != split:
                    raise ValueError(f"Split leakage or empty {key}")
            for sensor in ("radar", "lidar"):
                if not row.get(sensor):
                    continue
                if abs(row[sensor + "_ns"] - row["ref_ns"]) > cfg["max_dt_ms"] * 1e6:
                    raise ValueError(f"Out of sync {sensor}")
                aligned(row, sensor)
                scan = (sensor, (self.root / row[sensor]).resolve())
                if scan in scans:
                    raise ValueError(f"Duplicate {sensor} scan")
                scans.add(scan)
            self.splits[split].append(row)
        if not self.splits["train"] or not self.splits["val"]:
            raise ValueError("Separate training and validation clips required")
        self.hashes = {k: digest(v) for k, v in self.splits.items()}
        self.hash = digest(self.hashes)

    def frame(self, row):
        return load_frame(self.root, row, self.cfg)

    def audit_files(self):
        files, owners = {}, {}
        for row in self.rows:
            for key in ("radar", "lidar", "gt", "legacy_mask", "fov", "votes"):
                if not row.get(key):
                    continue
                h = file_hash(self.root / row[key])
                if key in ("radar", "lidar") and owners.setdefault((key, h), row["split"]) != row["split"]:
                    raise ValueError(f"Duplicate {key} content across splits")
                files.setdefault(row["id"], {})[key] = h
        return files
