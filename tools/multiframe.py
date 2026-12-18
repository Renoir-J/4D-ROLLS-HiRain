"""Generate paired single-scan and temporal nuScenes Prepared datasets."""
import argparse
import os
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np

from rolls.common import config, digest, file_hash, read_json, write
from rolls.data.nuscenes import index
from rolls.data.prepared import Prepared
from rolls.data.transforms import Grid
from rolls.multiframe.audit import errors, evaluate, summarize, totals
from rolls.multiframe.boxes import Box, Index
from rolls.multiframe.fusion import build, scan, split
from tools.prepare import process

STAGES = ("single", "baseline", "auto", "motion", "rays")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--version", default="v1.0-mini", choices=["v1.0-mini", "v1.0-trainval"])
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--scene", action="append", required=True)
    p.add_argument("--target", action="append", help="Optional sample token, repeatable")
    p.add_argument("--segroot", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--radius", type=int, default=2, help="Sweeps either side, -1 for full scene")
    p.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    p.add_argument("--auto", choices=["off", "bridge", "external"], default="bridge")
    p.add_argument("--max-gap", type=int, default=1)
    p.add_argument("--edge-seconds", type=float, default=0., help="Optional bounded track-edge extrapolation")
    p.add_argument("--detections", type=Path)
    p.add_argument("--min-score", type=float, default=.5)
    p.add_argument("--motion", choices=["off", "geometry", "external"], default="geometry")
    p.add_argument("--mos", type=Path)
    p.add_argument("--mos-threshold", type=float, default=.5)
    p.add_argument("--min-speed", type=float, default=.5)
    p.add_argument("--margin", type=float, default=.4)
    p.add_argument("--min-free", type=int, default=2)
    p.add_argument("--reject-ratio", type=float, default=2.)
    p.add_argument("--reference", type=Path, help="Optional, evaluation only. See docs/multiframe.md")
    a = p.parse_args(argv)
    if (not 0 <= a.edge_seconds <= .5 or a.radius < -1 or a.max_gap < 0 or a.min_free < 1 or a.reject_ratio <= 0 or
            not np.isfinite([a.min_speed, a.margin, a.reject_ratio]).all() or
            min(a.min_speed, a.margin) < 0 or not 0 <= a.min_score <= 1 or not 0 <= a.mos_threshold <= 1):
        p.error("Invalid window, gap or evidence thresholds")
    if (a.auto == "external") != bool(a.detections) or (a.motion == "external") != bool(a.mos):
        p.error("Supply --detections or --mos exactly when its corresponding mode is external")
    a.stages = [s for s in STAGES if s in a.stages or s == "single"]
    return a


def window(scans, pos, radius):
    return scans if radius == -1 else scans[max(0, pos-radius):pos+radius+1]


def modes(stage, a):
    auto = stage in ("auto", "motion", "rays") and a.auto != "off"
    motion = a.motion if stage in ("motion", "rays") else "off"
    return auto, motion, stage == "rays"


def load_array(folder, token):
    return np.load(folder/(token+".npy"), allow_pickle=False) if folder else None


def serialize(boxes):
    return {key: {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(b).items()}
            for key, b in boxes.items()}


def save_frame(base, dest, row, gt, ev, sources, key):
    token = row["id"]
    radar = dest/"radar"/(token+".npy")
    labels = dest/"labels"/(token+".npz")
    np.save(radar, np.load(base/"radar"/radar.name, allow_pickle=False))
    with np.load(base/"labels"/labels.name, allow_pickle=False) as f:
        arrays = dict(f)
    ids = np.flatnonzero(gt.ravel() != 255).astype(np.int32)
    values = gt.ravel()[ids]
    order = np.argsort(values, kind="stable")
    counts = np.bincount(values, minlength=6)
    arrays.update(linear=ids[order], labels=values[order], counts=counts)
    np.savez(labels, **arrays)
    np.savez_compressed(dest/"evidence"/labels.name, **ev)
    record = dict(row, source=digest([key, dest.name, sources]), counts=counts.tolist(),
                  ignore=int(gt.size-len(ids)), label_source=dest.name,
                  files=[file_hash(radar), file_hash(labels)], sources=sources)
    write(dest/"records"/(token+".json"), record)
    return record


def run(a):
    cfg = config("configs/nuscenes.json")
    grid = Grid(**cfg["grid"])
    meta = a.root/a.version
    book = Index(meta, set(a.scene))
    targets = [r for r in index(a.root, a.version, a.splits) if r["scene"] in a.scene
               and (not a.target or r["id"] in a.target)]
    if not targets or (a.target and set(a.target) != {r["id"] for r in targets}):
        raise ValueError("Missing target in selected scenes")
    windows = {}
    selected = {}
    for row in targets:
        frames = book.by_scene[row["scene"]]
        pos = next(i for i, d in enumerate(frames) if d["token"] == row["sensors"]["LIDAR_TOP"]["token"])
        group = window(frames, pos, a.radius)
        windows[row["id"]] = [d["token"] for d in group]
        selected.update({d["token"]: d for d in group})
    ref = a.reference
    truth_boxes = read_json(ref/"boxes.json") if ref and (ref/"boxes.json").exists() else None
    motion_dir = ref/"motion" if ref and (ref/"motion").is_dir() else None
    truth_dir = ref/"grids" if ref and (ref/"grids").is_dir() else None
    if ref and not (truth_boxes or motion_dir or truth_dir):
        raise ValueError("Empty evaluation reference")
    detections = read_json(a.detections) if a.detections else None
    files = [meta/(k+".json") for k in ("sample_data", "sample", "scene", "ego_pose", "sensor",
             "calibrated_sensor", "sample_annotation", "category", "instance")] + [a.splits]
    files += [a.root/d["filename"] for d in selected.values()]
    files += [a.root/s["path"] for r in targets for s in r["sensors"].values()]
    if a.segroot:
        files += [a.segroot/"lidarseg"/a.version/(k+"_lidarseg.bin")
                  for k, d in selected.items() if d["is_key_frame"]]
    if a.detections:
        files.append(a.detections)
    if truth_boxes is not None:
        files.append(ref/"boxes.json")
    for folder in (motion_dir, a.mos):
        if folder:
            files += [folder/(k+".npy") for k in selected]
    if truth_dir:
        files += [truth_dir/(r["id"]+".npy") for r in targets]
    files += [Path(__file__), Path("tools/prepare.py"), *Path("rolls/multiframe").glob("*.py"),
              *Path("rolls/data").glob("*.py"), *Path("rolls/supervision").glob("*.py")]
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != "out"}
    files.append(Path("rolls/multiframe/traverse.cpp"))
    if path := os.environ.get("ROLLS_RAY_LIB"):
        options["ray_library_sha256"] = file_hash(path)
    manifest = dict(schema="multiframe-v1", config=cfg, devkit=version("nuscenes-devkit"),
                    options=options, windows=windows,
                    hashes={str(p): file_hash(p) for p in sorted(set(files))})
    key = digest(manifest)
    root = a.out/key[:20]
    if (root/"manifest.json").exists() and digest(read_json(root/"manifest.json")) != key:
        raise ValueError("Cache identity mismatch")
    write(root/"manifest.json", manifest)
    base = root/"single"
    for stage in a.stages:
        for sub in ("radar", "labels", "records", "evidence"):
            (root/stage/sub).mkdir(parents=True, exist_ok=True)
    (root/"sources").mkdir(exist_ok=True)
    rows = {s: [] for s in a.stages}
    metrics = {s: {} for s in a.stages}
    leakage = {s: Counter() for s in a.stages if s != "single"}
    quality = {"baseline": Counter(), "auto": Counter()}
    held = Counter()
    processed = set()

    @lru_cache(maxsize=max(8, 2*a.radius+1) if a.radius >= 0 else 512)
    def get(token):
        d = selected[token]
        original = book.baseline(d)
        corrected = (book.corrected(d, original, a.max_gap, detections, a.min_score, a.edge_seconds)
                     if a.auto != "off" else original)
        sweep = scan(book, a.root, a.version, d, a.segroot, (original, corrected), load_array(a.mos, token),
                     load_array(motion_dir, token))
        if token in processed:
            return sweep
        processed.add(token)
        if d["is_key_frame"]:
            for track, estimated, real in book.holdouts[d["sample_token"]]:
                held.update(errors({track: estimated}, {track: real}))
        elif truth_boxes is not None and token in truth_boxes:
            truth = {b["instance_token"]: Box.from_record(b, "reference") for b in truth_boxes[token]}
            for mode, boxes in zip(quality, sweep.boxes):
                quality[mode].update(errors(boxes, truth))
        masks = {}
        for stage, stat in leakage.items():
            use_auto, motion, _ = modes(stage, a)
            static, _, removed = split(sweep, sweep.boxes[int(use_auto)], motion,
                                       a.margin, a.min_speed, a.mos_threshold)
            masks[stage+"_static"] = static
            masks[stage+"_removed"] = removed
            stat.update(static_points=int(static.sum()), removed=int(removed.sum()),
                        foreground_proxy_in_static=int((static & (sweep.labels == 2)).sum()))
            if sweep.truth is not None:
                stat.update(moving_in_static=int((static & sweep.truth).sum()), moving=int(sweep.truth.sum()),
                            removed_static=int((removed & ~sweep.truth).sum()))
        np.savez_compressed(root/"sources"/(token+".npz"), origin=sweep.origin, world_xyz=sweep.points,
                            raw_indices=sweep.rows, labels=sweep.labels, **masks)
        write(root/"sources"/(token+".json"), dict(sample_data=d, world_from_lidar=book.world(d).tolist(),
              baseline=serialize(original), auto=serialize(corrected)))
        return sweep

    for row in targets:
        token = row["id"]
        group = windows[token]
        target = get(row["sensors"]["LIDAR_TOP"]["token"])
        sweeps = [get(k) for k in group]
        reference = load_array(truth_dir, token)
        rec = process((a.root, row, cfg, a.segroot, base, digest([key, token, "first_returns_v1"])))
        rec["label_source"] = "lidarseg" if a.segroot else "single_geometry"
        write(base/"records"/(token+".json"), rec)
        rows["single"].append(rec)
        with np.load(base/"labels"/(token+".npz"), allow_pickle=False) as f:
            single = np.full(grid.shape, 255, np.uint8)
            single.ravel()[f["linear"]] = f["labels"]
        metrics["single"][token] = evaluate(single, single, None, reference)
        for stage in a.stages[1:]:
            inv = np.linalg.inv(book.ego(selected[target.token]))
            gt, evidence = build(sweeps, target, inv, single, grid, a, *modes(stage, a))
            rows[stage].append(save_frame(base, root/stage, rec, gt, evidence, group, key))
            metrics[stage][token] = evaluate(gt, single, evidence, reference)
        print(row["scene"], token, len(group), "sweeps", flush=True)
    for stage in a.stages:
        stage_cfg = dict(cfg, gt_mode=stage, gt_run=key)
        write(root/stage/"prepared.json", dict(config=stage_cfg, rows=rows[stage], subset=True))
        ds = Prepared(root/stage)
        for row in rows[stage]:
            counts = np.bincount(ds.frame(row["id"])["target"].ravel(), minlength=256)
            if counts[:6].tolist() != row["counts"] or counts[255] != row["ignore"]:
                raise ValueError("Prepared roundtrip failed")
    report = dict(run=key, frames=len(targets), sources=len(selected), grid=cfg["grid"],
                  holdout_keyframe_proxy=summarize(held),
                  nonkey_boxes={k: summarize(v) if v else None for k, v in quality.items()},
                  static_pool=leakage, by_frame=metrics,
                  totals={k: totals(list(v.values())) for k, v in metrics.items()})
    write(root/"comparison.json", report)
    print(root/"comparison.json")
    return root


if __name__ == "__main__":
    run(parse())
