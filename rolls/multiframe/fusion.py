"""Build a target-ego grid without ever raycasting the reassembled point cloud."""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from rolls.multiframe.rays import fuse, linear, traversed
from rolls.supervision.labels import BG, FG, FREE, GROUND, IGNORE, OBS, OCC


@dataclass
class Sweep:
    token: str
    timestamp: int
    origin: np.ndarray
    points: np.ndarray  # filtered physical returns in global coordinates, float64
    rows: np.ndarray    # indices into the original .pcd.bin
    labels: np.ndarray
    boxes: dict
    speeds: dict
    mos: np.ndarray | None = None
    truth: np.ndarray | None = None
    tree: object = field(default=None, repr=False)
    partitions: dict = field(default_factory=dict, repr=False)


def scan(index, root, version, d, segroot, boxes, mos=None, truth=None):
    raw = np.fromfile(root/d["filename"], dtype="<f4").reshape(-1, 5)[:, :3]
    valid = np.isfinite(raw).all(1) & (np.linalg.norm(raw[:, :2], axis=1) >= 1.)
    labels = np.full(len(raw), OCC, np.uint8)
    if segroot and d["is_key_frame"]:
        ids = np.fromfile(segroot/"lidarseg"/version/(d["token"]+"_lidarseg.bin"), np.uint8)
        if len(ids) != len(raw) or ids.max(initial=0) > 31:
            raise ValueError("LiDAR/segmentation mismatch")
        valid &= (ids != 0) & (ids != 31)
        labels[:] = OBS
        labels[((ids >= 1) & (ids <= 8)) | ((ids >= 14) & (ids <= 23))] = FG
        labels[(ids >= 24) & (ids <= 27)] = GROUND
    for arr in (mos, truth):
        if arr is not None and (arr.shape != (len(raw),) or not np.isfinite(arr).all()
                                or np.any((arr < 0) | (arr > 1))):
            raise ValueError("Expected one probability or motion flag per raw point")
    if truth is not None and not np.isin(truth, [0, 1]).all():
        raise ValueError("Motion reference must be binary")
    transform = index.world(d)
    origin = transform[:3, 3]
    world = raw[valid] @ transform[:3, :3].T + origin
    return Sweep(d["token"], d["timestamp"], origin, world, np.flatnonzero(valid), labels[valid],
                 boxes, index.motion_speed[d["sample_token"]],
                 mos[valid] if mos is not None else None,
                 truth[valid].astype(bool) if truth is not None else None)


def split(sweep, boxes, motion, margin, min_speed, mos_threshold):
    """Keep object-local points separate. Discard residuals only from the static pool."""
    key = (id(boxes), motion, margin, min_speed, mos_threshold)
    if key in sweep.partitions:
        return sweep.partitions[key]
    static = np.ones(len(sweep.points), bool)
    suspect = np.zeros_like(static)
    objects = {}
    if sweep.tree is None:
        sweep.tree = cKDTree(sweep.points)
    for track, box in boxes.items():
        moving = motion == "geometry" and sweep.speeds.get(track, 0.) >= min_speed
        radius = np.linalg.norm(.55*box.size + (margin if moving else 0.)) + abs(.05*box.size[2]-.1)
        subset = sweep.tree.query_ball_point(box.center, radius+1e-8)
        if not subset:
            continue
        subset = np.asarray(subset)
        local = box.local(sweep.points[subset])
        in_box = box.contains(local)
        static[subset[in_box]] = False
        if in_box.any():
            objects[track] = local[in_box]
        if moving:
            suspect[subset[box.contains(local, margin)]] = True
    if motion == "external":
        if sweep.mos is None:
            raise ValueError("Missing raw motion scores for " + sweep.token)
        suspect = sweep.mos >= mos_threshold
    sweep.partitions[key] = static & ~suspect, objects, static & suspect
    return sweep.partitions[key]


def transform(x, matrix):
    return x @ matrix[:3, :3].T + matrix[:3, 3]


def add(bits, ids, labels):
    # A geometry-only sweep never overwrites known semantics.
    np.bitwise_or.at(bits, ids, np.array([0, 1, 2, 4, 0, 8], np.uint8)[labels])


def build(sweeps, target, ref, single, grid, options, auto=False, motion="off", rays=False):
    """Return uint8 GT, numeric evidence and per-source audit masks."""
    size = grid.count
    out = single.reshape(-1).copy()
    original = (out != IGNORE) & (out != FREE)
    bits = np.zeros(size, np.uint8)
    hits = np.zeros(size, np.uint16)
    free = np.zeros(size, np.uint16)
    placed = np.zeros(size, bool)
    target_boxes = target.boxes[int(auto)]
    current_free = None
    for sweep in sweeps:
        boxes = sweep.boxes[int(auto)]
        static, objects, _ = split(sweep, boxes, motion, options.margin,
                                         options.min_speed, options.mos_threshold)
        xyz = transform(sweep.points, ref)
        ids, ok = linear(xyz[static], grid)
        hits[np.unique(ids)] += 1
        add(bits, ids, sweep.labels[static][ok])
        for track, points in objects.items():
            if track not in target_boxes:
                continue
            box = target_boxes[track]
            world = box.place(points[box.contains(points)])
            cell = linear(transform(world, ref), grid)[0]
            placed[cell] = True
            name = box.name
            semantic = FG if name.startswith(("vehicle.", "human.", "animal")) else OBS
            add(bits, cell, semantic)
        if rays:
            seen = traversed(transform(sweep.origin, ref), xyz, grid)
            free += seen
            if sweep.token == target.token:
                current_free = seen
    fine = bits & 7
    occupied = bits != 0
    out[occupied] = np.array([OCC, OBS, FG, OCC, GROUND, BG, OCC, OCC], np.uint8)[fine[occupied]]
    # Current direct measurements are authoritative. Current free conflicts remain auditable.
    out[original] = single.ravel()[original]
    protected = placed | original
    rejected = np.zeros(size, bool)
    if rays:
        if current_free is None:
            raise ValueError("Ray fusion requires the current physical scan")
        # The legacy sampler can carve behind a nearer collinear return. Do not
        # carry those free cells into the new protocol without independent votes.
        out[(out == FREE) & ~current_free] = IGNORE
        out, rejected = fuse(out, hits, free, protected, options.min_free, options.reject_ratio)
    evidence = dict(static_hits=hits, free_votes=free, placed=placed, rejected=rejected,
                    current_conflict=occupied & (single.ravel() == FREE))
    return out.reshape(grid.shape), {k: a.reshape(grid.shape) for k, a in evidence.items()}
