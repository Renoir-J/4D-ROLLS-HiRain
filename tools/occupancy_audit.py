"""Measure how much of the rendered occupancy has single-scan reference evidence."""
import argparse
from pathlib import Path

import numpy as np
import torch

from rolls.common import file_hash, write
from rolls.data.prepared import Prepared
from rolls.runtime import load_network
from rolls.infer import predict, decode
from tools.voxel_report import STAGES, read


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
    models, totals, groups, weights = {}, {}, {}, {}
    for stage in STAGES:
        weights[stage] = file_hash(root/stage/"radar.pt")
        net, state = load_network(root/stage/"radar.pt", device)
        if ds.hash != state["split_hash"] or stage != state["stage"]:
            raise ValueError(f"Stale model for {stage}")
        models[stage] = net, state
        totals[stage] = np.zeros((4, ds.grid.shape[2]), dtype=np.int64)
    known, count_top = 0, np.zeros(ds.grid.shape[2], dtype=np.int64)
    for i,row in enumerate(ds.splits["val"]):
        token = row["id"]
        radar = ds.radar(token)
        predictions = {}
        for stage, (net, state) in models.items():
            values = predict(net, radar, state["config"], device)
            labels = decode(values, state["threshold"])
            pred = labels["native" if stage == "joint_dev" else "geometry"]
            if stage == "joint_dev":
                saved = np.load(root/stage/"predictions"/"native"/(token+".npy"), allow_pickle=False)
                np.testing.assert_array_equal(pred, saved)
            predictions[stage] = pred
        target = ds.frame(token)["target"]
        observed = target != 255
        known += int(observed.sum())
        count_top += observed.sum((0, 1))
        # Fixed bins, including the right tail.
        key = ("1-19" if len(radar)<20 else "20-39" if len(radar)<40 else "40-59" if len(radar)<60 else "60+")
        group = groups.setdefault(key, dict(frames=0, counts={s:np.zeros(4, np.int64) for s in STAGES}))
        group["frames"] += 1
        for stage,prediction in predictions.items():
            cm = layer_counts(target, prediction)
            totals[stage] += cm
            group["counts"][stage] += cm.sum(axis=1)
        if (i+1)%500==0:
            print("Visibility check",i+1,flush=True)
    for group in groups.values():
        group["counts"] = {k:a.tolist() for k,a in group["counts"].items()}
    for stage in STAGES:
        e = read(root/stage/"evaluation.json")
        key = "sc" if stage=="joint_dev" else "threshold"
        (tn,fp),(fn,tp) = e["metrics"]["full"][key]["matrix"]
        if e["val_hash"] != ds.hashes["val"] or tn+fp+fn+tp != known:
            raise ValueError("Invalid split or mask")
        np.testing.assert_array_equal(totals[stage].sum(axis=1)[:3],[tp,fp,fn])
    result = dict(weights=weights,val=ds.hashes["val"],frames=len(ds.splits["val"]),known=known,
                  cells=len(ds.splits["val"])*ds.grid.count, observed_by_z=count_top.tolist(),
                  order=["tp","fp","fn","unknown_predicted"], layers={k:v.tolist() for k,v in totals.items()},
                  by_points=groups)
    write(out,result)
    print("Verified",out,known,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=Path("runs/trainval"))
    ap.add_argument("--out",type=Path,default=Path("local/voxel-report/visibility.json"))
    ap.add_argument("--device",default="cuda")
    args=ap.parse_args()
    audit(args.root,args.out,torch.device(args.device))
