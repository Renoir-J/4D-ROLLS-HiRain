"""Validate independent radar deployment against all saved hard-label variants."""
import argparse
from pathlib import Path

import numpy as np
import torch

from rolls.common import file_hash, read_json, write
from rolls.data.prepared import Prepared
from rolls.engine.train import load_network
from rolls.eval.profile import profile
from rolls.eval.validate import raw_reader
from rolls.infer import decode, predict


@torch.inference_mode()
def verify(ds, stage, device, raw_root, run_profile=False):
    directory = ds.root/stage
    device = torch.device(device)
    model, state = load_network(directory/"radar.pt", device)
    reader = raw_reader(ds, raw_root) if raw_root else None
    if state["split_hash"] != ds.hash or state["stage"] == "teacher":
        raise ValueError("Mismatched deployment")
    errors, changed, maxerr, nfiles = [], 0, 0., 0
    for i, row in enumerate(ds.splits["val"]):
        token = row["id"]
        radar = ds.radar(token)
        if reader and i < 100:
            np.testing.assert_array_equal(reader(token), radar)
        a = predict(model, radar, ds.cfg, device)
        b = predict(model, radar, ds.cfg, device, ds.grid.count)
        changes = int((a.argmax(0) != b.argmax(0)).sum())
        changed += changes
        maxerr = max(maxerr, float((a-b).abs().max()))
        for key, labels in decode(a, state["threshold"]).items():
            saved = np.load(directory/"predictions"/key/(token+".npy"), allow_pickle=False)
            nfiles += 1
            if not np.array_equal(labels, saved):
                errors.append([token, key])
    stats = dict(frames=len(ds.splits["val"]), files=nfiles, mismatches=errors, hard_changes=changed,
                 max_difference=maxerr, model_sha256=file_hash(directory/"radar.pt"),
                 verified_raw=min(100, len(ds.splits["val"])) if reader else 0)
    if run_profile:
        stats["profile"] = profile(model, ds, device, reader)
    write(directory/"deployment.json", stats)
    print(stage, nfiles, "files, errors", len(errors), "whole vs chunks", changed, maxerr)
    if errors or changed or maxerr > 1e-5:
        raise RuntimeError("Deployment verification failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage")
    p.add_argument("--raw-root", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--bench", action="store_true")
    a = p.parse_args()
    verify(Prepared(a.root), a.stage, a.device, a.raw_root, a.bench)
