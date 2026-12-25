"""Manifest-relative input. Loading a radar frame never opens supervision files."""
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from rolls.common import digest, file_hash, read_json
from rolls.data.pcd import pcd
from rolls.data.transforms import Grid, aligned, apply, rae
from rolls.supervision.labels import IGNORE, remap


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
    if sensor == "lidar" and "msc_poses" in rec:
        from rolls.msc.deskew import load
        if features or "lidar_origin_ref" in rec or "world_from_ref" in rec or not np.allclose(
                aligned(rec, sensor), np.eye(4)):
            raise ValueError("MSC LiDAR is already deskewed with per-return origins")
        return load(root, rec, fields)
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
    if not rec.get("gt"):
        raise ValueError("Missing offline occupancy target")
    target = remap(np.load(root / rec["gt"], allow_pickle=False), cfg["mapping"])
    if target.shape != grid.shape:
        raise ValueError("Offline GT grid mismatch")
    fov = load_fov(root, rec, grid)
    if fov is not None:
        target[~fov] = IGNORE
    return dict(id=rec["id"], radar=radar, target=target)


def load_fov(root, rec, grid):
    if rec.get("fov"):
        fov = np.load(root / rec["fov"], allow_pickle=False)
        if fov.shape != grid.shape or not np.isin(fov, [0, 1]).all():
            raise ValueError("Invalid FoV mask")
        return fov.astype(bool)
    return None


def geometry_frame(root, rec, cfg):
    from rolls.supervision.height import height_map
    from rolls.supervision.rays import pairs

    grid = Grid(**cfg["grid"])
    radar = radar_only(root, rec, cfg)
    lidar, origin, _ = cloud(root, rec, "lidar")
    if "lidar_origin_ref" in rec:
        origin = np.asarray(rec["lidar_origin_ref"], dtype=np.float32)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("Expected finite XYZ for lidar_origin_ref")
    fov = load_fov(root, rec, grid)
    queries, _ = pairs(lidar, origin, grid, cfg["ray_offset"], fov)
    height, hmask = height_map(radar, lidar, grid, fov)
    return dict(radar=radar, pairs=queries, height=height, hmask=hmask)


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
        self.pretrain = cfg.get("stage") == "stage1"
        seen, ids, scans = {}, set(), set()
        for row in self.rows:
            split = row["split"]
            if split not in self.splits:
                raise ValueError(f"Unknown split {split}")
            if not re.fullmatch(r"[A-Za-z0-9_-]+", row["id"]) or row["id"].lower() in ids:
                raise ValueError("Unsafe or repeated frame ID")
            ids.add(row["id"].lower())
            for key in ("clip", "scene"):
                if key == "scene" and key not in row:
                    continue
                token = (key, str(row[key]).strip().casefold())
                if not token[1] or seen.setdefault(token, split) != split:
                    raise ValueError(f"Split leakage or empty {key}")
            for sensor in (("radar", "lidar") if self.pretrain else ("radar",)):
                if not row.get(sensor):
                    raise ValueError(f"Missing {sensor} in {row['id']}")
                check_ns = row[sensor+"_ns"]
                if sensor == "lidar" and "msc_poses" in row:
                    from rolls.msc.match import MID, LIMIT
                    check_ns = row["scan_start_ns"] + MID
                    if (row["ref_ns"] != row["radar_ns"] or row["lidar_ns"] != row["ref_ns"]
                            or abs(check_ns-row["ref_ns"]) > LIMIT):
                        raise ValueError("Invalid MSC reference or midpoint")
                if abs(check_ns - row["ref_ns"]) > cfg["max_dt_ms"] * 1e6:
                    raise ValueError(f"Out of sync {sensor}")
                aligned(row, sensor)
            scan = (self.root / row["radar"]).resolve()
            if scan in scans:
                raise ValueError("Duplicate radar scan")
            scans.add(scan)
            self.splits[split].append(row)
        if not self.splits["train"]:
            raise ValueError("Training split required")
        self.hashes = {k: digest(v) for k, v in self.splits.items()}
        self.hash = digest(self.hashes)

    def frame(self, row):
        if self.pretrain:
            return geometry_frame(self.root, row, self.cfg)
        return load_frame(self.root, row, self.cfg)

    def audit_files(self):
        files, owners = {}, {}
        for row in self.rows:
            for key in ("radar", "lidar" if self.pretrain else "gt", "fov"):
                if not row.get(key):
                    continue
                h = file_hash(self.root / row[key])
                if key in ("radar", "lidar") and owners.setdefault((key, h), row["split"]) != row["split"]:
                    raise ValueError(f"Duplicate {key} content across splits")
                files.setdefault(row["id"], {})[key] = h
        return files
