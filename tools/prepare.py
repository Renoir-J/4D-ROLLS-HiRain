"""Prepare source-independent training records and G1 evidence."""
import argparse
import hashlib
import json
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw

from rolls.common import config, digest, environment, file_hash, read_json, write
from rolls.data.hirain import Dataset, load_frame
from rolls.data.nuscenes import observed_gt, read_lidar, read_radar
from rolls.data.prepared import Prepared
from rolls.data.transforms import Grid
from rolls.report import report, table
from rolls.supervision.height import height_map
from rolls.supervision.rays import pairs
from tools.download import verify


def extract_seg(archive, dest, version):
    if version == "v1.0-mini":
        if hashlib.md5(archive.read_bytes()).hexdigest() != "ad672c43828356460e6b078b2ddef15c":
            raise ValueError("Bad nuScenes mini lidarseg archive")
    else:
        verify(archive, 162788682, "1ee24ded75c5ac54b78c41b4826125fc-20")
    dest.mkdir(parents=True, exist_ok=True)
    folder = dest / "lidarseg" / version
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r|bz2") as f:
        for m in f:
            name = PurePosixPath(m.name)
            if not m.isfile() or "\\" in m.name or ":" in m.name:
                continue
            if name.parts[:2] == ("lidarseg", version) and name.name.endswith("_lidarseg.bin"):
                (folder / name.name).write_bytes(f.extractfile(m).read())
            elif name.parts[0] == version and name.name in ("category.json", "lidarseg.json"):
                (dest / (version + "-" + name.name)).write_bytes(f.extractfile(m).read())
    print("labels", len(list(folder.glob("*.bin"))), flush=True)


def process(args):
    root, row, cfg, segroot, out, key = args
    grid = Grid(**cfg["grid"])
    base = row["id"]
    radar_file = out / "radar" / (base + ".npy")
    target_file = out / "labels" / (base + ".npz")
    record = out / "records" / (base + ".json")
    if record.exists() and radar_file.exists() and target_file.exists():
        old = read_json(record)
        if old.get("source") == key and old["files"] == [file_hash(radar_file), file_hash(target_file)]:
            return old
    evidence = dict(id=base, split=row["split"], clip=row["clip"], scene=row.get("scene", row["clip"]),
                    description=row.get("description", ""), source=key)
    if "sensors" in row:
        radar_raw, kept = read_radar(root, row, cfg["max_dt_ms"])
        radar = radar_raw[grid.valid(grid.index(radar_raw))]
        lidar, origin, ids = read_lidar(root, row, segroot)
        gt = observed_gt(lidar, origin, ids, grid)
        evidence.update(channels=kept, points_all=len(radar_raw),
                        raw_hist=np.bincount(ids, minlength=32).tolist() if ids is not None else None)
        f = dict(radar=radar, lidar=lidar, origin=origin, target=gt, legacy=np.ones(grid.shape, bool),
                 pseudo=np.zeros(grid.shape, bool))
    else:
        f = load_frame(root, row, cfg)
        if row.get("gt"):
            u, n = np.unique(np.load(root / row["gt"], allow_pickle=False), return_counts=True)
            evidence["raw_hist"] = {str(k): int(v) for k, v in zip(u, n)}
    target = f["target"]
    linear = np.flatnonzero(target != 255).astype(np.int32)
    labels = target.ravel()[linear]
    order = np.argsort(labels, kind="stable")
    q, info = pairs(f["lidar"], f["origin"], grid, cfg["ray_offset"], f.get("fov"))
    height, hmask = height_map(f["radar"], f["lidar"], grid, f.get("fov"))
    lidar = f["lidar"][grid.valid(grid.index(f["lidar"]))]
    np.save(radar_file, f["radar"])
    aux = {k: f[k] for k in ("confidence", "conflict") if k in f}
    counts = np.bincount(labels, minlength=6)
    np.savez(target_file, linear=linear[order], labels=labels[order], counts=counts,
             lidar=lidar, origin=f["origin"], pairs=q, height=height, hmask=hmask,
             legacy_bits=np.packbits(f["legacy"]), pseudo_bits=np.packbits(f["pseudo"]), **aux)
    evidence.update(radar=len(f["radar"]), lidar=len(lidar), pairs=info, heights=int(hmask.sum()),
                    counts=counts.tolist(), ignore=int(grid.count-len(labels)), pseudo=int(f["pseudo"].sum()),
                    label_source=f.get("source", "lidarseg" if segroot else "manifest"),
                    files=[file_hash(radar_file), file_hash(target_file)])
    write(record, evidence)
    return evidence


def overlay(frame, grid, title):
    colors = np.array([[21, 39, 54], [231, 155, 54], [230, 76, 112], [70, 149, 101],
                       [156, 118, 201], [123, 136, 155]], dtype=np.uint8)
    w, h, margin = 720, 435, 22
    img = Image.new("RGB", (w, h), "#081423")
    draw = ImageDraw.Draw(img)
    draw.text((margin, 9), title, fill="white")
    draw.text((margin, 28), "RADAR white     OBSTACLE orange     FG rose     GROUND green     UNKNOWN navy", fill="#bdd2ec")
    for projection, axes in enumerate(((0, 1), (0, 2))):
        top, bottom = [(52, 310), (334, 418)][projection]
        shape = np.array(grid.shape)[list(axes)]
        scale = np.array([w-2*margin, bottom-top]) / shape
        gt = frame["target"]
        layer = np.zeros((*shape, 3), np.uint8)
        layer[:] = (8, 20, 35)
        for label in (0, 3, 4, 5, 1, 2):
            layer[(gt == label).any(axis=2-projection)] = colors[label]
        patch = Image.fromarray(layer.transpose(1, 0, 2)[::-1])
        img.paste(patch.resize((w-2*margin, bottom-top), Image.Resampling.NEAREST), (margin, top))
        draw.text((1, top), "Y" if not projection else "Z", fill="#bdd2ec")
        draw.text((w-14, bottom-14), "X", fill="#bdd2ec")
        coords = (grid.index(frame["radar"][:, :3])[:, list(axes)]+.5) * scale
        for x, y in coords:
            draw.ellipse((margin+x-1, bottom-y-1, margin+x+1, bottom-y+1), fill="white")
    return img


def alignment(out):
    ds = Prepared(out)
    rows = ds.rows
    ids = np.linspace(0, len(rows)-1, min(20, len(rows)), dtype=int)
    directory = out / "reports" / "overlays"
    directory.mkdir(exist_ok=True, parents=True)
    sheet = Image.new("RGB", (4*360, 5*218), "#081423")
    links = []
    for i, j in enumerate(ids):
        r = rows[j]
        im = overlay(ds.frame(r["id"]), ds.grid, f"{r['scene']}   {r['id']}   radar {r['radar']}")
        im.save(directory / f"{i:02d}.png")
        sheet.paste(im.resize((360, 218)), (i%4*360, i//4*218))
        links.append(f"[{i+1}](overlays/{i:02d}.png)")
    sheet.save(directory / "overview.png")
    counts = np.sum([r["counts"] for r in rows], axis=0).tolist()
    stats = {k: np.percentile([r[k] for r in rows], [0, 50, 95, 100]).tolist() for k in ("radar", "lidar", "heights")}
    rays = {k: sum(r["pairs"][k] for r in rows) for k in rows[0]["pairs"]}
    stats.update(counts=counts, rays=rays, frames=len(rows), hash=ds.hash, split_hash=ds.hashes,
                 zero_radar=sum(r["radar"] == 0 for r in rows),
                 zero_queries=sum(r["pairs"]["accepted"] == 0 for r in rows),
                 pseudo=sum(r["pseudo"] for r in rows), overlays=[rows[j]["id"] for j in ids])
    source = "合成工程测试" if ds.cfg.get("synthetic") else ds.cfg.get("dataset", "本地数据")
    report(out, "G1", "时间、坐标与标签对齐", "自动核验完成，叠图供复核", f"""
{source} 共 {len(rows)} 帧。雷达空帧 {stats['zero_radar']}，无有效成对查询 {stats['zero_queries']} 帧。各阶段原始直方图、坐标处理记录、掩码与文件指纹见 prepared.json 和 records 目录。

{table(["统计项", "最小", "中位", "P95", "最大"], [[k, *stats[k]] for k in ("radar", "lidar", "heights")])}

有效标签按 Free、Obstacle、Foreground、Ground、合并背景、仅几何依次为 {counts}。伪标签 {stats['pseudo']} 个。射线对保留 {rays['accepted']}，同格 {rays['same_voxel']}，包括同格在内的冲突 {rays['conflicts']}。空闲标注截至首回波，未观测区域保持未知。

![俯视与侧视叠图](overlays/overview.png)

{' · '.join(links)}""", stats)


def prepare(a):
    out = a.out
    for sub in ("radar", "labels", "records"):
        (out / sub).mkdir(exist_ok=True, parents=True)
    if a.manifest:
        cfg = config(a.config)
        data = Dataset(a.manifest, cfg)
        files = data.audit_files()
        rows, root = data.rows, data.root
        report(out, "G0", "实验协议", "仅合成测试" if cfg.get("synthetic") else "清单核验完成",
               f"按场景隔离，共 {len(rows)} 帧，旧地面口径 {cfg['legacy_ground']}。", dict(
                   config=cfg, manifest=data.hash, hashes=data.hashes, environment=environment("cuda")))
        segroot = None
    else:
        protocol = read_json(a.protocol / "protocol.json")
        cfg = protocol["config"]
        root, segroot = a.root, a.segroot
        path = Path(protocol["index"])
        if file_hash(path) != protocol["index_sha256"]:
            raise ValueError("Index changed since G0")
        rows, files = [], {}
        with path.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                if a.partial and not all((root / ch["path"]).exists() for ch in row["sensors"].values()):
                    continue
                rows.append(row)
        if a.partial and out.resolve() == a.protocol.resolve():
            raise ValueError("Subsets require an independent output directory")
        if not rows:
            raise ValueError("No complete keyframes")
    key = digest([cfg, str(segroot), "first_returns_v1"])
    tasks = ((root, row, cfg, segroot, out, digest([key, row, files.get(row["id"])])) for row in rows)
    results = []
    with ProcessPoolExecutor(a.workers) as pool:
        for n, record in enumerate(pool.map(process, tasks, chunksize=12), 1):
            results.append(record)
            if n % 500 == 0:
                print(n, "/", len(rows), flush=True)
    write(out / "prepared.json", dict(config=cfg, rows=results, subset=a.partial))
    alignment(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--protocol", type=Path, default=Path("runs/trainval"))
    p.add_argument("--root", type=Path, default=Path("local/nuscenes"))
    p.add_argument("--segroot", type=Path)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--config", default="configs/debug.json")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seg-archive", type=Path)
    p.add_argument("--version", default="v1.0-trainval")
    a = p.parse_args()
    if a.seg_archive:
        extract_seg(a.seg_archive, a.out, a.version)
    else:
        prepare(a)
