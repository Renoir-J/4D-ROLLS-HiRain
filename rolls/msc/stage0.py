"""Materialize MSC single-scan compensation as compact time-keyed SE(3) blocks."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from rolls.data.pcd import pcd
from rolls.msc.deskew import POSE, apply_poses, groups
from rolls.msc.match import MID, LIMIT, HEADER
from rolls.msc.motion import Trajectory, CoverageError, calibration


def process(pairs, inputs, raw, out):
    by_seq = defaultdict(list)
    seen = set()
    with pairs.open() as f:
        reader = csv.reader(f, delimiter='\t')
        if next(reader) != HEADER:
            raise ValueError('Expected MSC midpoint pairs')
        for l, r, start, rt, diff in reader:
            seq = l.split('/')[0]
            if (l in seen or r in seen or not r.startswith(seq+'/3_RADAR/PCD/')
                    or not l.startswith(seq+'/2_LIDAR/PCD/') or int(rt)-int(start)-MID != int(diff)
                    or abs(int(diff)) > LIMIT):
                raise ValueError(f'Invalid pair {l}, {r}')
            seen.update((l, r))
            by_seq[seq].append((l, r, int(start), int(rt)))
    if not by_seq:
        raise ValueError('Empty pair manifest')
    out.mkdir(parents=True, exist_ok=False)
    reserve = len(seen)//2 * 1024 * POSE.itemsize + 500_000_000
    if shutil.disk_usage(out).free < reserve:
        raise OSError('Insufficient Stage 0 storage')
    rel = Path(os.path.relpath(raw.resolve(), out.resolve()))
    report = {}
    with (out/'partial.jsonl').open('w') as meta, (out/'excluded.tsv').open('w') as rejected:
        rejected.write('lidar_pcd\tradar_pcd\treason\n')
        for seq, rows in by_seq.items():
            folder = inputs/seq
            il, lr, flipped = calibration(folder/('5_CALIBRATION_'+seq.split('_')[0]))
            trajectory = Trajectory(folder/'4_NAVIGATION', il)
            counts = Counter()
            block = seq+'.bin'
            with (out/block).open('xb') as f:
                for l, r, start, rt in rows:
                    lidar = pcd(raw/l)
                    radar = pcd(raw/r)
                    xyz = np.column_stack([radar[k] for k in 'xyz'])
                    finite = xyz[np.isfinite(xyz).all(1)]
                    if not len(finite):
                        raise ValueError(f'No usable radar points in {r}')
                    if np.median(finite[:, 2]) <= 0:
                        raise ValueError(f'Unexpected Radar forward axis in {r}')
                    offsets, indices = groups(lidar)
                    try:
                        matrix = trajectory.relative(start, offsets, rt)
                    except CoverageError as e:
                        counts[str(e)] += 1
                        rejected.write(f'{l}\t{r}\t{e}\n')
                        continue
                    pose = np.empty(len(offsets), dtype=POSE)
                    pose['ns'], pose['matrix'] = offsets, matrix
                    xyz, origins, valid = apply_poses(lidar, pose, indices)
                    if not len(xyz) or not np.isfinite(origins).all():
                        raise ValueError(f'Invalid deskewed scan {l}')
                    counts['grouped'] += int(indices is not None)
                    counts['returns'] += len(xyz)
                    data = pose.tobytes()
                    info = dict(path=block, offset=f.tell(), sha256=hashlib.sha256(data).hexdigest())
                    f.write(data)
                    rec = dict(id=seq+'_'+Path(l).stem, split='train', clip=seq, scene=seq,
                               lidar=str(rel/l), radar=str(rel/r), scan_start_ns=start,
                               lidar_ns=rt, radar_ns=rt, ref_ns=rt, msc_poses=info,
                               lidar_to_ego=np.eye(4).tolist(), radar_to_ego=lr.tolist())
                    meta.write(json.dumps(rec, separators=(',', ':'))+'\n')
                    counts['accepted'] += 1
            if not counts['accepted']:
                raise ValueError(f'No usable pairs in {seq}')
            report[seq] = dict(counts, input=len(rows), radar_branch_corrected=flipped)
            print(seq, report[seq], flush=True)
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    (out/'partial.jsonl').rename(out/'stage1.jsonl')
    print('Stage 0 complete', sum(r['accepted'] for r in report.values()), 'of', len(seen)//2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('pairs', 'inputs', 'raw', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    process(**vars(parser.parse_args()))
