"""Threshold selection on held-out development scenes, followed by radar-only scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from rolls.common import digest, environment, file_hash, read_json, write
from rolls.data.hirain import batch_points
from rolls.data.nuscenes import read_radar
from rolls.data.prepared import Prepared
from rolls.engine.checkpoint import save
from rolls.engine.train import amp, load_network
from rolls.eval.geometry import aggregate, render
from rolls.eval.profile import profile
from rolls.eval.ssc import Metrics, counts, summarize
from rolls.infer import predict, decode, export


# All ten official nuScenes mini scenes. Neither split's weights are shared.
MINI = {f"scene-{n:04d}" for n in (61, 553, 655, 757, 796, 1077, 1094, 1100, 103, 916)}


@torch.inference_mode()
def calibrate(model, ds, device):
    # Work with valid development voxels only. No validation GT is loaded here.
    thresholds = np.arange(1, 100)/100
    hist = np.zeros((2, 101), dtype=np.int64)
    for row in ds.splits["dev"]:
        f = ds.training(row["id"])
        if not len(f["linear"]):
            continue
        ids = torch.from_numpy(f["linear"].astype(np.int64)).to(device)
        with amp(device, ds.cfg["amp"]):
            planes = model.encode(*batch_points([f["radar"]], device))
            z = torch.cat([model.decode(planes, ds.grid.centres(part)[None]) for part in ids.split(ds.cfg["chunk"])], 1)
            g = (1-z.float().softmax(-1)[0, :, 0]) if model.mode == "direct" else z[0, :, 0].float().sigmoid()
        y = f["labels"] > 0
        bins = np.searchsorted(thresholds.astype(np.float32), g.cpu().numpy(), side="right")
        for k in range(2):
            hist[k] += np.bincount(bins[y == k], minlength=101)
    if not hist[1].sum():
        return dict(threshold=.5, source="fixed", dev_hash=ds.hashes["dev"], iou=None)
    fp, tp = np.cumsum(hist[:, ::-1], 1)[:, ::-1][:, 1:100]
    iou = tp / (hist[1].sum() + fp)
    best = int(np.argmax(iou))
    return dict(threshold=float(thresholds[best]), source="dev", dev_hash=ds.hashes["dev"],
                iou=float(iou[best]), histogram=hist.tolist())


def error_image(path, y, pred, title):
    good = y != 255
    tp = (good & (y > 0) & (pred > 0)).any(-1)
    fp = (good & (y == 0) & (pred > 0)).any(-1)
    fn = (good & (y > 0) & (pred == 0)).any(-1)
    img = np.full((*tp.shape, 3), [9, 22, 37], np.uint8)
    img[good.any(-1)] = [30, 52, 70]
    img[tp] = [76, 176, 143]
    img[fp] = [255, 176, 70]
    img[fn] = [234, 81, 112]
    w = 540
    h = round(w*tp.shape[1]/tp.shape[0])
    canvas = Image.new("RGB", (w, h+55), "#091625")
    canvas.paste(Image.fromarray(img.transpose(1, 0, 2)[::-1]).resize((w, h), Image.Resampling.NEAREST), (0, 55))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 7), title, fill="white")
    draw.text((10, 29), "BEV    TP green   FP orange   FN pink    priority FN > FP > TP", fill="#bccfde")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def raw_reader(ds, raw_root):
    meta = read_json(ds.root/"protocol.json")
    ids = {r["id"] for r in ds.splits["val"][:100]}
    selected = {}
    with open(meta["index"], encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in ids:
                selected[row["id"]] = row
    def read(token):
        radar, _ = read_radar(raw_root, selected[token], ds.cfg["max_dt_ms"])
        return radar[ds.grid.valid(ds.grid.index(radar))]
    return read


@torch.inference_mode()
def check(model, ds, row, device, reader, portable):
    radar = ds.radar(row["id"])
    if reader is not None:
        actual = reader(row["id"])
        np.testing.assert_array_equal(actual, radar)
    a = predict(model, radar, ds.cfg, device)
    b = predict(model, radar, ds.cfg, device, ds.grid.count)
    stripped, _ = load_network(portable, device)
    c = predict(stripped, radar, ds.cfg, device)
    diff = float((a-b).abs().max())
    changed = int((a.argmax(0) != b.argmax(0)).sum())
    return dict(token=row["id"], whole_vs_chunk=diff, hard_changes=changed,
                deployment_equal=bool(torch.equal(a, c)), probability_error=float((a.sum(0)-1).abs().max()),
                raw_rechecked=reader is not None)


def evaluate(ds, name, device, *, geometry=False, exports=False, bench=False, raw_root=None, beam_limit=None):
    directory = ds.root/name
    path = directory/"best.pt"
    model, state = load_network(path, device)
    if state["stage"] == "teacher" or state["split_hash"] != ds.hash:
        raise ValueError("Need a radar checkpoint from this split")
    device = torch.device(device)
    rows = ds.splits["val"]
    if not rows:
        raise ValueError("Validation split is empty")
    selection = calibrate(model, ds, device)
    write(directory/"threshold.json", selection)
    threshold = selection["threshold"]
    portable = directory/"radar.pt"
    save(portable, dict(config=ds.cfg, mode=model.mode, stage=name, model=state["model"],
                        split_hash=ds.hash, threshold=threshold))
    reader = raw_reader(ds, raw_root) if raw_root else None
    checks = check(model, ds, rows[0], device, reader, portable)
    if not checks["deployment_equal"] or checks["probability_error"] > 1e-5:
        raise RuntimeError(checks)
    binary = model.mode == "binary"
    metric = Metrics(ds.grid, binary)
    is_full = (ds.root/"protocol.json").exists() and read_json(ds.root/"protocol.json")["version"] == "v1.0-trainval"
    excluded = Metrics(ds.grid, binary) if is_full else None
    frames, geom, scenes, worst = [], [], {}, {}
    for i, row in enumerate(rows):
        token = row["id"]
        # Complete the forward pass before reading any validation target.
        p = predict(model, ds.radar(token), ds.cfg, device)
        result = decode(p, threshold)
        pred = result["binary"] if binary else result["native"]
        f = ds.frame(token)
        y = f["target"]
        valid = (y != 255) & f["legacy"]
        metric.update(y, pred, result["geometry"], f["legacy"], f["pseudo"])
        if is_full and row["scene"] in MINI:
            excluded.update(y, pred, result["geometry"], f["legacy"], f["pseudo"])
        if exports:
            export(directory/"predictions", token, result)
        scene = row["scene"]
        hard = result["geometry"] if binary else result["binary"]
        cm = counts(y[valid] > 0, hard[valid], 2)
        scenes.setdefault(scene, np.zeros((2, 2), dtype=np.int64))
        scenes[scene] += cm
        iou = summarize(cm)["iou"][1]
        current = dict(scene=scene, id=token, description=row["description"], sc_iou=iou,
                       false_positive=int(cm[0, 1]), false_negative=int(cm[1, 0]))
        if geometry:
            diag = render(result["geometry"].astype(bool), f["lidar"], f["origin"], ds.grid, beam_limit)
            geom.append(diag)
            current["geometry"] = diag
        frames.append(current)
        if iou is not None and (scene not in worst or iou < worst[scene]["sc_iou"]):
            worst[scene] = current
            error_image(directory/"errors"/(scene.replace("/", "_").replace(chr(92), "_")+".png"),
                        y, hard, f"{scene}  {token}  SC {iou:.3f}")
        if (i+1) % 250 == 0:
            print(name, "val", i+1, "/", len(rows), flush=True)
    metrics = metric.result()
    result = dict(name=name, mode=model.mode, frames=len(frames), selection=selection, step=state["step"],
                  metrics=metrics, checks=checks, checkpoint=file_hash(path), data_hash=ds.hash,
                  val_hash=ds.hashes["val"], environment=environment(device), beam_limit=beam_limit,
                  scene_sc={k: summarize(v) for k, v in scenes.items()}, worst=worst,
                  geometry=aggregate(geom) if geometry else None)
    write(directory/"frames.json", frames)
    if is_full:
        clean = [r for r in frames if r["scene"] not in MINI]
        result["outside_mini"] = dict(frames=len(clean), scenes=len(set(scenes)-MINI),
                                      excluded=sorted(set(scenes) & MINI),
                                      hash=digest(sorted(r["id"] for r in clean)),
                                      metrics=metric.excluding(excluded).result(),
                                      geometry=aggregate([r["geometry"] for r in clean]) if geometry else None)
    if bench:
        result["profile"] = profile(model, ds, device, reader)
    write(directory/"evaluation.json", result)
    print(name, "threshold", threshold, "IoU", metrics["full"]["threshold"]["iou"][1],
          "SC", metrics["full"]["sc"]["iou"][1], "consistency", checks, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stages", nargs="+")
    p.add_argument("--raw-root", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--beam-limit", type=int)
    p.add_argument("--exports", action="store_true")
    p.add_argument("--bench", action="store_true")
    a = p.parse_args()
    ds = Prepared(a.root)
    for stage in a.stages:
        evaluate(ds, stage, a.device, raw_root=a.raw_root, beam_limit=a.beam_limit,
                 geometry=stage in ("stage1", "stage2"), exports=a.exports, bench=a.bench)
