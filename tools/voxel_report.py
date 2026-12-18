"""Build the offline nuScenes performance report from frozen runs and native scans."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
from pathlib import Path
from math import sqrt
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
STAGES = ("stage1", "stage2", "joint_dev")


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


def parameters(net):
    blocks = {k:sum(p.numel() for p in v.parameters()) for k, v in net.named_children()}
    count = sum(p.numel() for p in net.parameters())
    if count != sum(blocks.values()):
        raise ValueError("Unexpected shared parameter")
    return dict(total=count, active=count-blocks["height"], blocks=blocks)


def geometry_stats(row):
    g = row["geometry"]
    return dict(cd=g["cd"], miss=1-g["hits"]/g["rays"], mae=g["abs_sum"]/g["hits"],
                rmse=sqrt(g["sq_sum"]/g["hits"]), rays=g["rays"])


def make_evidence(root, raw, archives, cache, device):
    import torch
    from rolls.common import file_hash, digest
    from rolls.infer import predict, decode
    from rolls.runtime import load_network
    from rolls.eval.geometry import aggregate

    selected = select_frames(raw)
    camera = camera_sources(raw, root, archives, cache, selected)
    ds = read(root/"protocol.json")
    if ds["version"] != "v1.0-trainval" or file_hash(raw/"index.jsonl") != ds["index_sha256"]:
        raise ValueError("This report expects the original trainval index")
    g4, g5 = (read(root/("reports/G%d.json"%n))["results"] for n in (4, 5))
    if not g4["replay"] or g5["verification"]["mismatches"]:
        raise ValueError("Run geometry and deployment checks first")
    device = torch.device(device)
    nets, rows, evaluations, models = {}, {}, {}, {}
    for stage in (*STAGES, "binary", "direct_dev", "conditional_dev", "probe"):
        folder = root/stage
        e = read(folder/"evaluation.json")
        if ((g4 if stage in STAGES[:2] else g5)["results"][stage] != e or
                e["val_hash"] != ds["hash"]["val"] or e["frames"] != ds["frames"]["val"]
                or file_hash(folder/"best.pt") != e["checkpoint"]):
            raise ValueError(f"Stale results for {stage}")
        evaluations[stage] = e
        path = folder/"radar.pt"
        net, state = load_network(path, device)
        if state["threshold"] != e["selection"]["threshold"] or state["split_hash"] != e["data_hash"]:
            raise ValueError("Checkpoint or threshold mismatch")
        weights = file_hash(path)
        if stage in STAGES:
            expected = (g4["replay"]["weights"][stage] if stage != "joint_dev" else
                        g5["verification"]["model_sha256"])
            if weights != expected:
                raise ValueError("Unexpected inference checkpoint")
            nets[stage] = net, state
            samples = read(folder/"frames.json")
            rows[stage] = {f["id"]:f for f in samples}
            if len(samples) != len(rows[stage]) or digest(sorted(rows[stage])) != e["val_hash"]:
                raise ValueError("Incomplete per-frame evidence")
        key = stage.removesuffix("_dev")
        settings = read(root/key/"settings.json")
        with (root/key/"steps.jsonl").open() as f:
            logs = [json.loads(line) for line in f]
        if len(logs) != settings["steps"]:
            raise ValueError("Expected a completed training run")
        profile = {k:{a:b for a,b in e["profile"][k].items() if a != "raw_ms"}
                   for k in ("network","end_to_end")} if "profile" in e else None
        models[stage] = dict(step=e["step"], steps=settings["steps"], lr=settings["lr"],
                             batch=settings["batch"]*settings["accumulation"],
                             peak=max(v["peak_mib"] for v in logs), retries=sum(v["overflow_retries"] for v in logs),
                             params=parameters(net), weights=weights, bytes=path.stat().st_size,
                             g=e["selection"]["threshold"], dev=curve(e["selection"]), scores=e["metrics"],
                             profile=profile, depth=e.get("geometry"), outside=e["outside_mini"]["metrics"]["full"])
    # Aggregate every validation scene, retaining the realized per-frame order separately.
    population = []
    for name in sorted(evaluations["stage2"]["scene_sc"]):
        item = {"scene":name, "iou":[evaluations[k]["scene_sc"][name]["iou"][1] for k in STAGES]}
        item["depth"] = [aggregate([f["geometry"] for f in rows[k].values() if f["scene"] == name])
                         for k in STAGES[:2]]
        population.append(item)
    scenes = []
    for code, name, description in CASES:
        clip = selected[code]
        scene_name = "scene-"+code
        full = next(s for s in population if s["scene"] == scene_name)
        series = [[f["sc_iou"] for f in rows[k].values() if f["scene"] == scene_name] for k in STAGES]
        ranks = sorted(p["iou"][1] for p in population)
        case = dict(**full, label=name, description=description, series=series, frames=[],
                    rank=ranks.index(full["iou"][1])+1)
        for row in clip:
            token = row["id"]
            assert all(list(v for v in rows[k].values() if v["scene"] == scene_name)[row["position"]-1]["id"]
                       == token for k in STAGES)
            xyz = np.load(root/"radar"/(token+".npy"), allow_pickle=False)
            pred = []
            for stage in STAGES:
                net, state = nets[stage]
                prob = predict(net, xyz, state["config"], device)
                output = decode(prob, state["threshold"])
                if stage == "joint_dev":
                    for key, array in output.items():
                        saved = np.load(root/stage/"predictions"/key/(token+".npy"), allow_pickle=False)
                        np.testing.assert_array_equal(array, saved)
                pred.append(output["native"] if stage == "joint_dev" else output["geometry"])
            with np.load(root/"labels"/(token+".npz"), allow_pickle=False) as f:
                target = np.full((128,128,15), 255, np.uint8)
                target.ravel()[f["linear"]] = f["labels"]
                if not np.unpackbits(f["legacy_bits"])[f["linear"]].all():
                    raise ValueError("Unexpected evaluation mask")
            stats = [occupancy(target, p != 0) for p in pred]
            for k, result in zip(STAGES, stats):
                check_counts(result, rows[k][token])
            cam = camera[token]
            fine = target <= 3
            native = np.bincount(4*target[fine]+pred[2][fine], minlength=16).reshape(4,4)
            case["frames"].append(dict(id=token, n=row["position"], t=(row["ref_ns"]-clip[0]["ref_ns"])/1e9,
                ref_ns=str(row["ref_ns"]), camera_ms=cam["dt_ms"], camera_token=cam["token"],
                radar=xyz.round(4).astype(float).round(4).tolist(), stats=stats, cm=native.tolist(),
                geo=[geometry_stats(rows[k][token]) for k in STAGES[:2]], grid=encode_grid(target,*pred),
                jpg=base64.b64encode((cache/(token+".jpg")).read_bytes()).decode("ascii")))
        scenes.append(case)
        print(scene_name, name, len(case["frames"]), "replayed and verified", flush=True)
    visibility = read(cache/"visibility.json")
    if (visibility["val"] != ds["hash"]["val"] or visibility["frames"] != ds["frames"]["val"]
            or visibility["weights"] != {k:models[k]["weights"] for k in STAGES}):
        raise ValueError("Rerun tools.occupancy_audit for the current checkpoints")
    changes = Counter(np.sign(rows["stage2"][t]["sc_iou"]-f["sc_iou"])
                      for t,f in rows["stage1"].items())
    return dict(scenes=scenes, population=population, models=models, paired=g4["paired"],
                visibility=visibility, better=changes[1], worse=changes[-1],
                grid=ds["config"]["grid"], frames=ds["frames"], val=ds["hash"]["val"],
                radar=read(root/"reports/radar.json")["summary"], deploy=g5["verification"],
                gpu=evaluations["stage2"]["environment"]["gpu"], version=ds["version"],
                train=ds["config"], protocol=read(root/"experiment.json"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/trainval"))
    p.add_argument("--raw", type=Path, default=Path("local/nuscenes"))
    p.add_argument("--archives", type=Path, default=Path("local/downloads"))
    p.add_argument("--cache", type=Path, default=Path("local/voxel-report"))
    p.add_argument("--out", type=Path, default=Path("output/4D-ROLLS-nuScenes.html"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--layout-only", action="store_true", help="Reuse the last verified evidence for layout work")
    a = p.parse_args()
    evidence = a.cache/"evidence.json"
    if not a.layout_only:
        data = make_evidence(a.root, a.raw, a.archives, a.cache, a.device)
        payload = json.dumps(data, ensure_ascii=False, separators=(",",":"), allow_nan=False)
        evidence.write_text(payload.replace("<", "\\u003c"), encoding="utf8")
    template = Path(__file__).with_name("voxel_report.html").read_text(encoding="utf8")
    if template.count("{{PAYLOAD}}") != 1:
        raise ValueError("Expected a single embedded data block")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(template.replace("{{PAYLOAD}}", evidence.read_text(encoding="utf8")),
                     encoding="utf8", newline="\n")
    print(a.out, a.out.stat().st_size)


if __name__ == "__main__":
    main()
