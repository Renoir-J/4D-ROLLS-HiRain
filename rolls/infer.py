"""Single-scan inference. No manifest, supervision, camera or teacher is required."""
import argparse
from pathlib import Path

import numpy as np
import torch

from rolls.common import read_json, write
from rolls.data.hirain import batch_points, radar_only
from rolls.engine.train import amp, load_network
from rolls.supervision.labels import export_ids


@torch.inference_mode()
def predict(model, radar, cfg, device, chunk=None):
    data = batch_points([radar], device)
    with amp(device, cfg["amp"]):
        p = model.predict(*data, chunk or cfg["chunk"])[0]
    return p


def decode(p, threshold):
    pred = p.argmax(0).byte().cpu().numpy()
    geom = ((1-p[0]) >= threshold).byte().cpu().numpy()
    if p.shape[0] == 2:
        return dict(binary=pred, geometry=geom)
    legacy, binary = export_ids(pred)
    return dict(native=pred, legacy=legacy, binary=binary, geometry=geom)


def export(out, token, result):
    for name, array in result.items():
        path = Path(out) / name / (token + ".npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array, allow_pickle=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("radar", type=Path, help="Aligned N x 3 .npy, or a JSON record with radar extrinsics")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    device = torch.device(a.device)
    net, state = load_network(a.weights, device)
    if state["stage"] == "teacher":
        raise ValueError("Teacher is not a radar network")
    cfg = state["config"]
    if a.radar.suffix == ".json":
        points = radar_only(a.radar.parent, read_json(a.radar), cfg)
    else:
        points = np.load(a.radar, allow_pickle=False).astype(np.float32)
    if points.ndim != 2 or points.shape[1] != 3+len(cfg["features"]) or not np.isfinite(points).all():
        raise ValueError("Expect finite aligned XYZ plus configured features")
    values = predict(net, points, cfg, device)
    threshold = state.get("threshold", .5)
    export(a.out, a.radar.stem, decode(values, threshold))
    write(a.out/"protocol.json", dict(grid=cfg["grid"], threshold=threshold, axes="XYZ", mode=state["mode"]))
