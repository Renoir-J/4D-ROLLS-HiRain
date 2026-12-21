"""Predict production IDs in XYZ order from aligned radar points alone."""
import argparse
from pathlib import Path

import numpy as np
import torch

from rolls.common import read_json, write
from rolls.data.hirain import batch_points, pcd, radar_only
from rolls.runtime import amp, load_network
from rolls.supervision.labels import CLASSES


def read_points(path, cfg):
    """A bare PCD or NPY is already in the reference frame. JSON supplies extrinsics."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        return radar_only(path.parent, read_json(path), cfg)
    if path.suffix.lower() == ".pcd":
        fields = pcd(path)
        return np.column_stack([fields[k] for k in ("x", "y", "z", *cfg["features"])]).astype(np.float32)
    return np.load(path, allow_pickle=False)


@torch.inference_mode()
def predict(model, radar, cfg, device, chunk=None):
    if radar.ndim != 2 or radar.shape[1] != 3+len(cfg["features"]) or not np.isfinite(radar).all():
        raise ValueError("Expected finite aligned radar XYZ plus configured features")
    data = batch_points([radar.astype(np.float32, copy=False)], device)
    with amp(device, cfg["amp"]):
        return model.predict(*data, chunk or cfg["chunk"])[0]


def decode(probabilities):
    return probabilities.argmax(0).byte().cpu().numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("radar", type=Path, help="Aligned NPY / PCD or JSON with radar extrinsics")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    device = torch.device(a.device)
    net, state = load_network(a.weights, device)
    cfg = state["config"]
    points = read_points(a.radar, cfg)
    prediction = decode(predict(net, points, cfg, device))
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out/(a.radar.stem+".npy"), prediction)
    write(a.out/"protocol.json", dict(grid=cfg["grid"], axes="XYZ", classes=CLASSES))
