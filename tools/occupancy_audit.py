"""Measure how much of the rendered occupancy has offline reference evidence."""
import argparse
from pathlib import Path

import numpy as np
import torch

from rolls.common import file_hash, write
from rolls.data.prepared import Prepared
from rolls.runtime import load_network
from rolls.infer import predict, decode


def layer_counts(gt, prediction):
    if prediction.shape != gt.shape or prediction.ndim != 3:
        raise ValueError("Expected matching XYZ grids")
    counts = np.zeros((4, prediction.shape[-1]), dtype=np.int64)
    occupied = prediction != 0
    unknown = gt == 255
    surface = (~unknown) & (gt != 0)
    for i, mask in enumerate((surface & occupied, (gt == 0) & occupied, surface & ~occupied, unknown & occupied)):
        counts[i] = mask.sum((0, 1))
    return counts


@torch.inference_mode()
def audit(root, out, device):
    ds = Prepared(root)
    weights = root/"conditional"/"best.pt"
    net, state = load_network(weights, device)
    if ds.hash != state["split_hash"]:
        raise ValueError("Mismatched checkpoint")
    totals = np.zeros((4, ds.grid.shape[2]), dtype=np.int64)
    for row in ds.splits["val"]:
        frame = ds.frame(row["id"])
        pred = decode(predict(net, frame["radar"], ds.cfg, device))
        totals += layer_counts(frame["target"], pred)
    write(out, dict(weights=file_hash(weights), val=ds.hashes["val"], frames=len(ds.splits["val"]),
                    order=["tp", "fp", "fn", "unknown_predicted"], layers=totals.tolist()))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=Path("runs/trainval"))
    ap.add_argument("--out",type=Path,default=Path("local/conditional-visibility.json"))
    ap.add_argument("--device",default="cuda")
    args=ap.parse_args()
    audit(args.root,args.out,torch.device(args.device))
