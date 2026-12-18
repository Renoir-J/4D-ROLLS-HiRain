"""Metadata-only diagnostics. Non-key ground truth is not inferred from keyframes."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from rolls.common import write
from rolls.data.nuscenes import table
from rolls.multiframe.audit import errors, summarize
from rolls.multiframe.boxes import Index


def parity(meta, book, stride):
    """Optional independent table/index check against the complete Devkit loader."""
    from nuscenes.nuscenes import NuScenes
    from rolls.data.nuscenes import rigid
    sdk = NuScenes(version=meta.name, dataroot=str(meta.parent), verbose=False)
    scans = boxes = 0
    for frames in book.by_scene.values():
        for d in frames[::stride]:
            expected = sdk.get_boxes(d["token"])
            got = book.baseline(d)
            if len(expected) != len(got):
                raise ValueError("Devkit box counts differ")
            for box in expected:
                track = sdk.get("sample_annotation", box.token)["instance_token"]
                obj = got[track]
                np.testing.assert_allclose(box.center, obj.center, rtol=0., atol=1e-9)
                np.testing.assert_allclose(box.wlh, obj.size, rtol=0., atol=1e-9)
                np.testing.assert_allclose(box.orientation.rotation_matrix, obj.rotation, rtol=0., atol=1e-9)
                boxes += 1
            pose = rigid(sdk.get("ego_pose", d["ego_pose_token"]))
            ext = rigid(sdk.get("calibrated_sensor", d["calibrated_sensor_token"]))
            np.testing.assert_allclose(book.world(d), pose @ ext, rtol=0., atol=1e-9)
            scans += 1
    return dict(stride=stride, scans=scans, boxes=boxes, atol=1e-9)


def audit(meta, scenes=None, edge_seconds=0., verify_stride=0):
    if verify_stride < 0:
        raise ValueError("Choose a nonnegative verification stride")
    if not 0 <= edge_seconds <= .5:
        raise ValueError("Choose an edge window in [0, 0.5] s")
    if not scenes:
        scenes = {r["name"] for r in table(meta/"scene.json").values()}
    book = Index(meta, set(scenes))
    counts = Counter()
    groups = {"all": [], "moving_proxy": [], "slow_proxy": []}
    for name, frames in sorted(book.by_scene.items()):
        for d in frames:
            sample = book.get("sample", d["sample_token"])
            key = sample["token"]
            if d["is_key_frame"]:
                counts["keyframes"] += 1
                for track, pred, truth in book.holdouts[key]:
                    err = errors({track: pred}, {track: truth})
                    groups["all"].append(err)
                    speed = book.motion_speed[key].get(track, 0.)
                    groups["moving_proxy" if speed >= .5 else "slow_proxy"].append(err)
                continue
            counts["sweeps"] += 1
            def ids(s):
                return {book.get("sample_annotation", k)["instance_token"] for k in s["anns"]}
            after = ids(sample)
            before = ids(book.get("sample", sample["prev"])) if sample["prev"] else set()
            counts.update(both=len(before & after), previous_only=len(before-after),
                          current_only=len(after-before))
            official = book.baseline(d)
            if set(official) != after:
                raise ValueError("Unexpected get_boxes membership")
            counts["returned"] += len(official)
            fixed = book.corrected(d, official, 1, edge_seconds=edge_seconds)
            counts["bridged"] += sum(b.source == "bridge" for b in fixed.values())
            counts["extrapolated_added"] += sum(b.source == "velocity" and k not in official for k, b in fixed.items())
            counts["extrapolated_shifted"] += sum(b.source == "velocity" and k in official for k, b in fixed.items())
    result = {}
    for k, rows in groups.items():
        stat = Counter()
        for row in rows:
            stat.update(row)
        result[k] = summarize(stat)
        result[k]["center_p50_p95_m"] = (np.percentile([r["center_sum_m"] for r in rows],
                                                       [50, 95]).tolist() if rows else None)
    return dict(scenes=sorted(scenes), edge_seconds=edge_seconds, counts=dict(counts),
                official_sdk_parity=parity(meta, book, verify_stride) if verify_stride else None,
                holdout_keyframe_proxy=result,
                note="Hold out a middle keyframe of a consecutive triple. Not ground truth for non-key sweeps.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--scene", action="append")
    p.add_argument("--edge-seconds", type=float, default=0.)
    p.add_argument("--verify-stride", type=int, default=0, help="Also check native SDK tables. Needs maps.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    write(args.out, audit(args.meta, args.scene, args.edge_seconds, args.verify_stride))
    print(args.out)
