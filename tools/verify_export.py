"""Read-only check of conditional deployment logits with two query chunk sizes."""
import argparse
from pathlib import Path

import torch

from rolls.data.prepared import Prepared
from rolls.infer import predict
from rolls.runtime import load_network


@torch.inference_mode()
def verify(ds, weights, device):
    net, state = load_network(weights, device)
    if state["split_hash"] != ds.hash or not ds.splits["val"]:
        raise ValueError("Mismatched or empty validation split")
    for row in ds.splits["val"]:
        radar = ds.radar(row["id"])
        a = predict(net, radar, ds.cfg, device)
        b = predict(net, radar, ds.cfg, device, max(1, ds.cfg["chunk"]//2))
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(a.argmax(0), b.argmax(0))
    print("Verified", len(ds.splits["val"]), "frames")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    verify(Prepared(a.root), a.weights or a.root/"conditional"/"best.pt", torch.device(a.device))
