"""Validate prepared geometry or conditional records and run one inference-only check per split."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from rolls.common import file_hash
from rolls.data.prepared import Prepared
from rolls.engine.losses import terms
from rolls.engine.train import forward_loss, objective
from rolls.engine.sampling import batch
from rolls.models.heads import probabilities
from rolls.models.tpv import TPV
from rolls.models.geometry import GeometryTPV


@torch.inference_mode()
def check(root, device):
    ds = Prepared(root)
    device = torch.device(device)
    torch.manual_seed(ds.cfg["seed"])
    net = (GeometryTPV(ds.cfg) if ds.pretrain else TPV(ds.cfg)).to(device).eval()
    rng = np.random.default_rng(ds.cfg["seed"])
    print(ds.stage, ds.grid, "device", device)
    if not ds.splits["train"]:
        raise ValueError("Missing training split")
    for split, rows in ds.splits.items():
        if not rows:
            continue
        totals = np.zeros(4, np.int64)
        empty = Counter()
        example = None
        for row in rows:
            token = row["id"]
            files = [ds.root/"radar"/(token+".npy"), ds.root/"labels"/(token+".npz")]
            if [file_hash(f) for f in files] != row["files"]:
                raise ValueError(f"Prepared file changed for {token}")
            frame = ds.training(token)
            if ds.offsets:
                source = ds.unpacked(token)
                for key, value in source.items():
                    np.testing.assert_array_equal(frame[key], value)
            xyz = frame["radar"]
            if (xyz.ndim != 2 or xyz.shape[1] != 3+len(ds.cfg["features"]) or
                    not np.isfinite(xyz).all() or not ds.grid.valid(ds.grid.index(xyz[:, :3])).all()):
                raise ValueError(f"Invalid radar coordinates for {token}")
            if ds.pretrain:
                pairs, height, hmask = frame["pairs"], frame["height"], frame["hmask"]
                if (pairs.shape != (row["pairs"], 2, 3) or not np.isfinite(pairs).all()
                        or not ds.grid.valid(ds.grid.index(pairs)).all()
                        or height.shape != ds.grid.shape[:2] or hmask.shape != height.shape
                        or not np.isfinite(height).all() or hmask.dtype != np.bool_
                        or int(hmask.sum()) != row["heights"]):
                    raise ValueError(f"Invalid surface or height data for {token}")
                if example is None and len(xyz) and len(pairs):
                    example = row
                continue
            ids, y = frame["linear"], frame["labels"]
            if (ids.shape != y.shape or y.ndim != 1 or (ids < 0).any() or (ids >= ds.grid.count).any()
                    or len(np.unique(ids)) != len(ids) or (y[1:] < y[:-1]).any()
                    or not np.array_equal(np.bincount(y, minlength=4), row["counts"])
                    or not np.array_equal(frame["counts"], row["counts"])):
                raise ValueError(f"Invalid sparse occupancy for {token}")
            totals += frame["counts"]
            empty["radar"] += int(len(xyz) == 0)
            empty["gt"] += int(len(y) == 0)
            if example is None and len(xyz) and len(y):
                example = row
        if ds.pretrain:
            print(split, "frames", len(rows), "pairs", sum(r["pairs"] for r in rows),
                  "height cells", sum(r["heights"] for r in rows))
            if example is None:
                raise ValueError(f"No usable radar/LiDAR pair in {split}")
            losses = forward_loss(net, batch(ds, [example], rng, device))
            if not torch.isfinite(objective(losses, ds.cfg)):
                raise ValueError(f"Non-finite geometry loss in {split}")
            continue
        print(split, "frames", len(rows), "counts", totals.tolist(), "empty", dict(empty))
        if example is None or not totals[1:].sum():
            raise ValueError(f"No usable radar/GT pair or occupied targets in {split}")
        data = batch(ds, [example], rng, device)
        logits = net(*data[:3])
        probs = probabilities(logits)
        torch.testing.assert_close(probs.sum(-1), torch.ones_like(probs[..., 0]))
        if not all(torch.isfinite(v).item() for v in terms(logits, data[3]).values()):
            raise ValueError(f"Non-finite loss in {split}")
    print("Input checks and random-weight forward passes passed. No training.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    check(args.root, args.device)
