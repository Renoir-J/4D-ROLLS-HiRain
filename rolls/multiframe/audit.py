"""Independent references are optional. Never report a proxy as measured error."""
from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation

from rolls.supervision.labels import FREE, IGNORE


def errors(pred, truth):
    common = set(pred) & set(truth)
    stat = Counter(reference=len(truth), matched=len(common), missing=len(truth)-len(common),
                   unmatched=len(pred)-len(common), center_sum_m=0., angle_sum_deg=0., size_sum_m=0.)
    for key in common:
        a, b = pred[key], truth[key]
        stat["center_sum_m"] += float(np.linalg.norm(a.center-b.center))
        stat["angle_sum_deg"] += float(np.degrees(Rotation.from_matrix(a.rotation.T @ b.rotation).magnitude()))
        stat["size_sum_m"] += float(np.linalg.norm(a.size-b.size))
    return stat


def summarize(stats):
    d = dict(stats)
    for metric in ("center", "angle", "size"):
        unit = "deg" if metric == "angle" else "m"
        d[f"{metric}_mae_{unit}"] = (d[f"{metric}_sum_{unit}"]/d["matched"] if d.get("matched") else None)
    return d


def evaluate(gt, single, evidence, truth=None):
    occ = (gt != IGNORE) & (gt != FREE)
    row = dict(occupied=int(occ.sum()), free=int((gt == FREE).sum()), unknown=int((gt == IGNORE).sum()),
               added_in_unknown=int((occ & (single == IGNORE)).sum()),
               occupied_in_current_free=int((occ & (single == FREE)).sum()))
    if evidence:
        row.update(rejected=int(evidence["rejected"].sum()),
                   static_ray_conflict=int(((evidence["static_hits"] > 0) & (evidence["free_votes"] > 0)).sum()),
                   placed=int(evidence["placed"].sum()))
    if truth is not None:
        if truth.shape != gt.shape or not np.isin(truth, [0, 1, 255]).all():
            raise ValueError("Reference must be a matching binary occupancy grid with optional 255")
        pos, neg = truth == 1, truth == 0
        row.update(tp=int((occ & pos).sum()), fp=int((occ & neg).sum()),
                   missed_including_unknown=int((~occ & pos).sum()),
                   false_free=int(((gt == FREE) & pos).sum()),
                   known_on_reference=int(((gt != IGNORE) & (pos | neg)).sum()),
                   reference=int((pos | neg).sum()))
        if evidence:
            row.update(rejected_true=int((evidence["rejected"] & pos).sum()),
                       rejected_false=int((evidence["rejected"] & neg).sum()))
    return row


def totals(rows):
    out = dict(sum((Counter(r) for r in rows), Counter()))
    for k in {k for r in rows for k in r}:
        out.setdefault(k, 0)
    if "reference" in out:
        den = out["tp"] + out["fp"] + out["missed_including_unknown"]
        out["fixed_reference_iou"] = out["tp"]/den if den else None
        out["coverage"] = out["known_on_reference"]/out["reference"] if out["reference"] else None
    return out
