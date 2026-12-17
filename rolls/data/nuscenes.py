"""nuScenes keyframes. The ego frame at LIDAR_TOP time is the common reference.
All conversions use official metadata. The radar path uses no LiDAR point data.
"""
import ast
import json
import mmap
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from rolls.common import read_json
from rolls.data.hirain import pcd
from rolls.data.transforms import apply
from rolls.supervision.labels import BG, FG, GROUND, IGNORE, OBS, OCC

RADARS = ("RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT")
NAMES = (*RADARS, "LIDAR_TOP")


def official_splits(path, version):
    # Extract literal lists only. Never import or execute downloaded Python.
    tree = ast.parse(Path(path).read_text(encoding="utf8"))
    lists = {n.targets[0].id: set(ast.literal_eval(n.value)) for n in tree.body
             if isinstance(n, ast.Assign) and isinstance(n.value, ast.List)}
    if version == "v1.0-mini":
        train, val, reserve = lists["mini_train"], lists["mini_val"], 1
        expected = (8, 2)
    else:
        train, val, reserve = lists["train_detect"] | lists["train_track"], lists["val"], 10
        expected = (700, 150)
    if train & val or (len(train), len(val)) != expected:
        raise ValueError("Bad nuScenes split")
    dev = set(sorted(train)[-reserve:])
    return {s: "dev" if s in dev else "train" if s in train else "val" for s in train | val}


def table(path):
    return {x["token"]: x for x in read_json(path)}


def flat_records(path, poses=None):
    """Stream the two large flat JSON arrays without deserializing every sweep."""
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for match in re.finditer(rb'\{[^{}]+\}', mm):
            data = match.group()
            if poses is None:
                if b"samples/RADAR_" not in data and b"samples/LIDAR_TOP/" not in data:
                    continue
            elif re.search(rb'"token"\s*:\s*"([^"]+)"', data)[1] not in poses:
                continue
            yield json.loads(data)


def rigid(meta):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(np.roll(meta["rotation"], -1)).as_matrix()
    t[:3, 3] = meta["translation"]
    return t


def index(root, version, split_file):
    meta = root / version
    samples = table(meta / "sample.json")
    scenes = table(meta / "scene.json")
    sensors = table(meta / "sensor.json")
    cal = table(meta / "calibrated_sensor.json")
    splits = official_splits(split_file, version)
    scans, needed = {}, set()
    for r in flat_records(meta / "sample_data.json"):
        if not r["is_key_frame"]:
            continue
        ch = sensors[cal[r["calibrated_sensor_token"]]["sensor_token"]]["channel"]
        if ch not in NAMES:
            continue
        batch = scans.setdefault(r["sample_token"], {})
        if ch in batch:
            raise ValueError("Duplicate keyframe")
        batch[ch] = r
        needed.add(r["ego_pose_token"].encode())
    poses = {r["token"]: r for r in flat_records(meta / "ego_pose.json", needed)}
    for token, sample in sorted(samples.items(), key=lambda x: (x[1]["scene_token"], x[1]["timestamp"])):
        scene = scenes[sample["scene_token"]]
        batch = scans[token]
        ref = batch["LIDAR_TOP"]
        ref_inv = np.linalg.inv(rigid(poses[ref["ego_pose_token"]]))
        items = {}
        for ch in NAMES:
            r = batch[ch]
            extrinsic = rigid(cal[r["calibrated_sensor_token"]])
            ego_shift = ref_inv @ rigid(poses[r["ego_pose_token"]])
            items[ch] = dict(path=r["filename"], token=r["token"], ts_us=r["timestamp"],
                             dt_ms=(r["timestamp"]-ref["timestamp"])/1000,
                             extrinsic=extrinsic.round(10).tolist(), to_ref=(ego_shift @ extrinsic).round(10).tolist(),
                             ego_shift_m=float(np.linalg.norm(ego_shift[:3, 3])))
        yield dict(id=token, scene=scene["name"], clip=scene["name"], split=splits[scene["name"]],
                   description=scene["description"], version=version, ref_ns=ref["timestamp"]*1000, sensors=items)


def read_radar(root, row, max_dt_ms):
    clouds, kept = [], []
    for channel in RADARS:
        rec = row["sensors"][channel]
        if abs(rec["dt_ms"]) > max_dt_ms:
            continue
        f = pcd(root / rec["path"])
        # Default nuScenes-devkit filters. Doppler/velocity fields are never confused with power.
        xyz = np.column_stack([f[k] for k in "xyz"])
        ok = ((f["invalid_state"] == 0) & (f["ambig_state"] == 3)
              & np.isin(f["dyn_prop"], np.arange(7)) & np.isfinite(xyz).all(1))
        if ok.any():
            clouds.append(apply(xyz[ok], np.asarray(rec["to_ref"])))
            kept.append(channel)
    return np.vstack(clouds) if clouds else np.empty((0, 3), np.float32), kept


def read_lidar(root, row, segroot):
    rec = row["sensors"]["LIDAR_TOP"]
    raw = np.fromfile(root / rec["path"], dtype="<f4").reshape(-1, 5)[:, :3]
    labels = None
    keep = np.isfinite(raw).all(1) & (np.linalg.norm(raw[:, :2], axis=1) >= 1.)
    if segroot is not None:
        path = segroot / "lidarseg" / row["version"] / (rec["token"] + "_lidarseg.bin")
        ids = np.fromfile(path, dtype=np.uint8)
        if len(ids) != len(raw) or ids.max(initial=0) > 31:
            raise ValueError("LiDAR/segmentation mismatch")
        keep &= (ids != 0) & (ids != 31)
        labels = ids[keep]
    t = np.asarray(rec["to_ref"])
    return apply(raw[keep], t), t[:3, 3].astype(np.float32), labels


def observed_gt(points, origin, labels, grid):
    """Sparse, single-scan proxy. Free only on measured segments, surface wins.
    Project at half-voxel intervals, never behind or beyond a return.
    """
    target = np.full(grid.shape, IGNORE, np.uint8)
    idx = grid.index(points)
    inside = grid.valid(idx)
    hits = points[inside]
    vec = hits - origin
    length = np.linalg.norm(vec, axis=-1)
    # Carve front-facing rays with endpoints in the evaluation box.
    direction = vec / np.maximum(length[:, None], 1e-6)
    lower = np.array(grid.lower, np.float32)
    for start in range(0, len(vec), 2048):
        sl = slice(start, start+2048)
        depth = np.arange(.5, length[sl].max(), grid.size/2, dtype=np.float32)
        free = depth[None, :] < length[sl, None] - .5*grid.size
        coords = [(origin[k] - lower[k] + direction[sl, k, None]*depth[None, :])/grid.size for k in range(3)]
        for axis, size in zip(coords, grid.shape):
            free &= (axis >= 0) & (axis < size)
        target[tuple(a[free].astype(np.intp) for a in coords)] = 0
    cells = tuple(idx[inside].T)
    if labels is None:
        target[cells] = OCC
    else:
        ids = labels[inside]
        fg = ((ids >= 1) & (ids <= 8)) | ((ids >= 14) & (ids <= 23))
        ground = (ids >= 24) & (ids <= 27)
        # Resolve conflicting observations conservatively without relabelling them Free.
        bits = np.zeros(grid.shape, np.uint8)
        np.bitwise_or.at(bits, cells, np.where(fg, 2, np.where(ground, 4, 1)).astype(np.uint8))
        target[cells] = np.array([IGNORE, OBS, FG, OCC, GROUND, BG, OCC, OCC], np.uint8)[bits[cells]]
    return target
