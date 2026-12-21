"""Validate prepared Radar/OCC records and run one inference-only check per split."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from rolls.common import file_hash
from rolls.data.prepared import Prepared
from rolls.engine.losses import terms
from rolls.engine.sampling import batch
from rolls.models.heads import probabilities
from rolls.models.tpv import TPV
from rolls.supervision.labels import CLASSES


@torch.inference_mode()
def check(root, device):
    ds = Prepared(root)
    device = torch.device(device)
    torch.manual_seed(ds.cfg["seed"])
    net = TPV(ds.cfg).to(device).eval()
    rng = np.random.default_rng(ds.cfg["seed"])
    print("Grid", ds.grid, "classes", CLASSES, "device", device)
    if not ds.splits["train"] or not ds.splits["val"]:
        raise ValueError("Need separate train and val splits")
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
            xyz, ids, y = frame["radar"], frame["linear"], frame["labels"]
            if (xyz.ndim != 2 or xyz.shape[1] != 3+len(ds.cfg["features"]) or
                    not np.isfinite(xyz).all() or not ds.grid.valid(ds.grid.index(xyz[:, :3])).all()):
                raise ValueError(f"Invalid radar coordinates for {token}")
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
        print(split, "frames", len(rows), "counts", totals.tolist(), "empty", dict(empty))
        if example is None or not totals[1:].sum():
            raise ValueError(f"No usable radar/GT pair or occupied targets in {split}")
        points, mask, coords, y = batch(ds, [example], rng, device)
        logits = net(points, mask, coords)
        probs = probabilities(logits)
        torch.testing.assert_close(probs.sum(-1), torch.ones_like(probs[..., 0]))
        if not all(torch.isfinite(v).item() for v in terms(logits, y).values()):
            raise ValueError(f"Non-finite loss in {split}")
    print("Input checks and random-weight forward passes passed. No training.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    check(args.root, args.device)
