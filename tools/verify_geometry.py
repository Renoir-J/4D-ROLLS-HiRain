"""Replay both geometry models from nuScenes PCDs and check every validation scene."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rolls.common import digest, file_hash, read_json, write
from rolls.data.nuscenes import read_radar
from rolls.infer import decode, predict
from rolls.runtime import load_network


def score(labels, predictions):
    # Independent of the training cache, dense GT reconstruction and the main Metrics class.
    with np.load(labels, allow_pickle=False) as f:
        idx = f["linear"].astype(np.int64)
        valid = np.unpackbits(f["legacy_bits"])[idx].astype(bool)
        gt = f["labels"]
        valid &= gt != 255
        binary = (gt[valid] > 0).astype(np.int64)
    return {k: np.bincount(2*binary + p.ravel()[idx[valid]], minlength=4).reshape(2, 2)
            for k, p in predictions.items()}


@torch.inference_mode()
def verify(root, raw, device):
    meta = read_json(root/"protocol.json")
    stages = ("stage1", "stage2")
    nets, totals, errors, records, weights = {}, {}, {}, {}, {}
    for stage in stages:
        path = root/stage/"radar.pt"
        e = records[stage] = read_json(root/stage/"evaluation.json")
        model, state = load_network(path, device)
        if (state["mode"] != "binary" or state["stage"] != stage or state["split_hash"] != e["data_hash"]
                or state["threshold"] != e["selection"]["threshold"] or e["val_hash"] != meta["hash"]["val"]
                or file_hash(root/stage/"best.pt") != e["checkpoint"]):
            raise ValueError(f"Wrong model, threshold or validation set for {stage}")
        weights[stage] = file_hash(path)
        nets[stage] = (model, state)
        totals[stage], errors[stage] = {}, 0.
    grid = nets["stage1"][0].grid
    cfg = nets["stage1"][1]["config"]
    if cfg != nets["stage2"][1]["config"]:
        raise ValueError("Inconsistent geometry configuration")
    tokens = []
    with open(meta["index"], encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            if row["split"] != "val":
                continue
            token, scene = row["id"], row["scene"]
            radar, _ = read_radar(raw, row, cfg["max_dt_ms"])
            radar = radar[grid.valid(grid.index(radar))]
            np.testing.assert_array_equal(radar, np.load(root/"radar"/(token+".npy"), allow_pickle=False))
            predictions = {}
            for stage, (model, state) in nets.items():
                a = predict(model, radar, cfg, device)
                b = predict(model, radar, cfg, device, grid.count)
                err = float((a-b).abs().max())
                if not np.isfinite(err) or err > 1e-5:
                    raise ValueError(f"Probability mismatch {stage} {token} {err}")
                errors[stage] = max(err, errors[stage])
                labels, whole = [decode(p, state["threshold"]) for p in (a, b)]
                for key in labels:
                    np.testing.assert_array_equal(labels[key], whole[key])
                predictions[stage] = labels["geometry"]
            # Only the scorer reads label arrays, after both predictions are complete.
            for stage, cm in score(root/"labels"/(token+".npz"), predictions).items():
                totals[stage].setdefault(scene, np.zeros((2, 2), dtype=np.int64))
                totals[stage][scene] += cm
            tokens.append(token)
            if len(tokens) % 500 == 0:
                print("Raw replay", len(tokens), flush=True)
    if not tokens or digest(sorted(tokens)) != meta["hash"]["val"]:
        raise ValueError("Incomplete raw validation data")
    for stage in stages:
        matrices = {k: cm.tolist() for k, cm in totals[stage].items()}
        if matrices != {k: v["matrix"] for k, v in records[stage]["scene_sc"].items()}:
            raise ValueError(f"Scene counts disagree for {stage}")
    result = dict(frames=len(tokens), scenes=len(totals["stage1"]), val_hash=meta["hash"]["val"],
                  weights=weights, max_difference=errors, hard_changes=0, mismatched_scenes=0,
                  evaluations={s:file_hash(root/s/"evaluation.json") for s in stages})
    write(root/"reports/geometry_replay.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    verify(a.root, a.raw_root, torch.device(a.device))
