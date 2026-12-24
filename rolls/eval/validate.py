"""Score full radar predictions on the prepared, masked offline targets."""
import argparse
from pathlib import Path

import torch

from rolls.common import write
from rolls.data.prepared import Prepared
from rolls.eval.ssc import Metrics
from rolls.infer import decode, predict
from rolls.runtime import load_network


@torch.inference_mode()
def evaluate(model, ds, device, split="val"):
    rows = ds.splits[split]
    if not rows:
        raise ValueError(f"Empty {split} split")
    model.eval()
    metrics = Metrics(ds.grid, ds.cfg.get("regions"))
    for row in rows:
        f = ds.frame(row["id"])
        prediction = decode(predict(model, f["radar"], ds.cfg, device))
        metrics.update(f["target"], prediction)
    result = metrics.result()
    if result["full"]["valid"] == 0:
        raise ValueError("No valid evaluation targets")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--split", default="val", choices=["val", "dev", "test"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    ds = Prepared(args.root)
    weights = args.weights or args.root/"conditional"/"best.pt"
    device = torch.device(args.device)
    model, state = load_network(weights, device)
    if ds.hash != state["split_hash"]:
        raise ValueError("Checkpoint and prepared dataset differ")
    metrics = evaluate(model, ds, device, args.split)
    write(args.out or weights.parent/("metrics-"+args.split+".json"),
          dict(split=args.split, split_hash=ds.hash, metrics=metrics))
    print(metrics["full"])
