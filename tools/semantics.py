"""Select a semantic checkpoint on the dev split using occupied-class macro IoU.
Keep the original minimum-NLL baseline untouched and report every candidate.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

from rolls.common import file_hash, write
from rolls.data.hirain import batch_points
from rolls.data.prepared import Prepared
from rolls.engine.train import amp, load_network
from rolls.eval.ssc import counts, summarize
from rolls.models.heads import probabilities


@torch.inference_mode()
def dev_semantic(model, ds, device):
    cm = np.zeros((4, 4), np.int64)
    for row in ds.splits["dev"]:
        f = ds.training(row["id"])
        mask = (f["labels"] < 4) & ~np.unpackbits(f["pseudo_bits"])[f["linear"]].astype(bool)
        if not mask.any():
            continue
        linear = torch.from_numpy(f["linear"][mask].astype(np.int64)).to(device)
        with amp(device, ds.cfg["amp"]):
            planes = model.encode(*batch_points([f["radar"]], device))
            logits = torch.cat([model.decode(planes, ds.grid.centres(q)[None])
                                for q in linear.split(ds.cfg["chunk"])], 1)
            pred = probabilities(logits, model.mode)[0].argmax(-1).cpu().numpy()
        cm += counts(f["labels"][mask], pred, 4)
    return summarize(cm)


def select(root, name, device):
    ds = Prepared(root)
    candidates = []
    for filename in ("best.pt", "last.pt", "best_semantic.pt"):
        path = root/name/filename
        if not path.exists():
            continue
        net, state = load_network(path, device)
        if state["split_hash"] != ds.hash or state["mode"] == "binary":
            raise ValueError("Require semantic checkpoint on this split")
        s = dev_semantic(net, ds, torch.device(device))
        candidates.append(dict(weights=filename, sha256=file_hash(path), step=state["step"], **s))
    if not candidates or any(c["miou"] is None for c in candidates):
        raise ValueError("Dev needs fine annotations")
    best = max(candidates, key=lambda c: c["miou"])
    target = root/(name + "_dev")
    target.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(root/name/best["weights"], target/"best.pt")
    write(target/"selection.json", dict(source=name, split="dev", hash=ds.hashes["dev"],
          candidates=candidates, selected=best["weights"]))
    print(name, [(c["weights"], c["step"], c["miou"], c["iou"]) for c in candidates],
          "chosen", best["weights"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    for name in a.names:
        select(a.root, name, a.device)
