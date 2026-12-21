"""Historical report layout and codecs for previously frozen evidence."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
from pathlib import Path
import re
import tarfile

import numpy as np

# Purposive cases. Use exactly the same consecutive frame indices in every scene.
CASES = [
    ("0106", "施工路段", "楼宇之间减速接近路口，沿途有施工锥桶"),
    ("0015", "窄路会车", "跟随公交车行驶，对向也有公交车"),
    ("0107", "繁忙路口", "穿过交叉口，铰接公交车变道"),
    ("0275", "路口等候", "车辆停在路口，周边有行人、公交车和护栏"),
    ("0632", "雨天工业区", "车辆连续右转，沿路有停放车辆"),
    ("0637", "雨天街道", "湿路反光，街边有停放车辆和行人"),
    ("1073", "夜间车流", "夜间左转，周边有踏板车和密集车流"),
    ("0777", "静止停车场", "自车静止，停车场内有人上车"),
]
WINDOW = range(16, 25)


def read(p):
    return json.loads(Path(p).read_bytes())


def select_frames(raw):
    result = {}
    for line in (raw/"index.jsonl").open(encoding="utf8"):
        row = json.loads(line)
        if row["split"] == "val":
            result.setdefault(row["scene"][6:], []).append(row)
    selected = {}
    for k, _, _ in CASES:
        rows = sorted(result[k], key=lambda r:r["ref_ns"])
        if len(rows) != 40 or any(b["ref_ns"] <= a["ref_ns"] for a, b in zip(rows, rows[1:])):
            raise ValueError(f"Unexpected keyframe sequence for scene {k}")
        selected[k] = [dict(rows[i], position=i+1) for i in WINDOW]
    return selected


def camera_sources(raw, root, archives, cache, selected):
    """Recover only the matching CAM_FRONT JPEG bytes. No camera is passed to a model."""
    cache.mkdir(parents=True, exist_ok=True)
    ids = {row["id"]:row for rows in selected.values() for row in rows}
    index = cache/"cameras.json"
    cameras = read(index) if index.exists() else {}
    if set(cameras) != set(ids):
        cameras = {}
        with (raw/"v1.0-trainval"/"sample_data.json").open("rb") as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                for found in re.finditer(rb'samples/CAM_FRONT/', mm):
                    lo, hi = mm.rfind(b"{", 0, found.start()), mm.find(b"}", found.end())
                    item = json.loads(mm[lo:hi+1])
                    token = item["sample_token"]
                    if item["is_key_frame"] and token in ids:
                        if token in cameras:
                            raise ValueError("Duplicated front keyframe")
                        dt = (int(item["timestamp"])*1000-ids[token]["ref_ns"])/1e6
                        cameras[token] = dict(filename=item["filename"], dt_ms=dt, token=item["token"])
        if set(cameras) != set(ids):
            raise ValueError("CAM_FRONT keyframes missing from metadata")
        index.write_text(json.dumps(cameras, indent=2), encoding="utf8")
    paths = {v["filename"]:cache/(k+".jpg") for k,v in cameras.items()}
    for filename, dest in paths.items():
        path = raw/filename
        if (path.is_file() and path.resolve().is_relative_to(raw.resolve()) and not dest.exists()):
            dest.write_bytes(path.read_bytes())
    missing = {v["filename"]:k for k,v in cameras.items() if not paths[v["filename"]].exists()}
    if missing:
        lookup = {}
        for f in root.glob("*.tgz.verified.paths.json"):
            for p in read(f):
                if p.startswith("samples/LIDAR_TOP/"):
                    lookup[p] = f.name.split(".verified")[0]
        tasks = {}
        for filename, token in missing.items():
            shard = lookup[ids[token]["sensors"]["LIDAR_TOP"]["path"]]
            tasks.setdefault(shard, set()).add(filename)

        def extract(pair):
            shard, names = pair
            with tarfile.open(archives/shard, "r:gz") as tar:
                for member in tar:
                    name = member.name.removeprefix("./")
                    if name not in names or not member.isfile():
                        continue
                    jpeg = tar.extractfile(member).read()
                    if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
                        raise ValueError(name)
                    paths[name].write_bytes(jpeg)
                    names.remove(name)
                    if not names:
                        break
            if names:
                raise ValueError(f"Missing front cameras in {shard}")
            print("Camera references recovered", shard, flush=True)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(extract, tasks.items()))
    print(len(cameras), "paired front views. Time offsets in ms",
          np.percentile([r["dt_ms"] for r in cameras.values()], [0,50,100]), flush=True)
    return cameras


def encode_grid(gt, first, second, semantic):
    """Each packed byte holds GT (7 = unknown), S1, S2 and the 2-bit semantic prediction."""
    if not gt.shape == first.shape == second.shape == semantic.shape:
        raise ValueError("Mismatched volumes")
    if (not np.isin(gt, [0, 1, 2, 3, 4, 5, 255]).all() or not np.isin(first, [0, 1]).all()
            or not np.isin(second, [0, 1]).all() or not np.isin(semantic, [0, 1, 2, 3]).all()):
        raise ValueError("Unexpected labels")
    packed = (gt & 7) | (first.astype(np.uint8) << 3) | (second.astype(np.uint8) << 4) | (semantic.astype(np.uint8) << 5)
    # Store the most spatially coherent axis last. Every high-bit byte introduces a run.
    raw = packed.transpose(2, 0, 1).ravel()
    idx = np.r_[0, np.flatnonzero(raw[1:] != raw[:-1])+1, len(raw)]
    lengths = np.diff(idx)
    # Force splits at 255 to avoid count overflow even on empty slices.
    if lengths.max() > 255:
        idx = np.union1d(idx, np.arange(0, len(raw), 255))
        lengths = np.diff(idx)
    run = (lengths > 1)
    offsets = np.cumsum(1 + run.astype(int)) - 1 - run
    out = np.empty(len(lengths)+int(run.sum()), dtype=np.uint8)
    out[offsets] = raw[idx[:-1]] | (run.astype(np.uint8) << 7)
    out[offsets[run]+1] = lengths[run]
    return base64.b64encode(out).decode("ascii")


def occupancy(gt, pred):
    valid = gt != 255
    gt_occ = (gt != 0) & valid
    hits = int((gt_occ & pred).sum())
    n = int(pred.sum())
    return dict(tp=hits, fp=int((pred & (gt == 0)).sum()), fn=int(gt_occ.sum())-hits,
                unknown=int((~valid & pred).sum()), occupied=n, known=int(valid.sum()))


def check_counts(observed, frame):
    iou = observed["tp"] / (observed["tp"] + observed["fp"] + observed["fn"])
    if (abs(iou-frame["sc_iou"]) > 1e-10 or observed["fn"] != frame["false_negative"]
            or observed["fp"] != frame["false_positive"]):
        raise ValueError(f"Replay differs from accepted results for {frame['id']}")


def curve(selection):
    h = np.array(selection["histogram"], dtype=np.int64)
    fp, tp = np.cumsum(h[:, ::-1], 1)[:, ::-1][:, 1:100]
    v = tp/(h[1].sum()+fp)
    if abs(v.max()-selection["iou"]) > 1e-10 or int(v.argmax())+1 != round(selection["threshold"]*100):
        raise ValueError("Development threshold mismatch")
    return v.tolist()


def main():
    # Historical replay accepts only previously saved report data.
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("local/voxel-report"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    evidence = a.cache/"evidence.json"
    template = Path(__file__).with_name("voxel_report.html").read_text(encoding="utf8")
    if template.count("{{PAYLOAD}}") != 1:
        raise ValueError("Expected a single embedded data block")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(template.replace("{{PAYLOAD}}", evidence.read_text(encoding="utf8")),
                     encoding="utf8", newline="\n")
    print(a.out, a.out.stat().st_size)


if __name__ == "__main__":
    main()
