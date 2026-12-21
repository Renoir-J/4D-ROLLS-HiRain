"""A/B devkit vs CMT-L. No motion filter, identical observations and finite-ray voting."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from rolls.multiframe.labels import SCAN_CONFIG

from rolls.common import digest, file_hash, read_json, write
from rolls.cmt.model import SHA256
from rolls.cmt.tracking import angle, bridge_priors, category, counts, decode, hidden_interval, track
from rolls.data.nuscenes import observed_gt, read_lidar
from rolls.data.transforms import Grid
from rolls.multiframe.boxes import Index
from rolls.multiframe.fusion import build, scan, split
from tools.cmt_infer import args, indices, inputs


def load(book, root, frames, keys, folder):
    meta = read_json(folder/'model.json')
    classes = meta.pop('classes')
    if meta['model'] != SHA256 or digest(meta)[:16] != folder.name:
        raise ValueError("Unexpected detector cache")
    result, hashes = [], []
    for i in range(keys[0], keys[-1]+1):
        d = frames[i]
        entry = read_json(folder/(d['token']+'.json'))
        _, history = inputs(book, root, frames, i)
        world = book.world(d)
        if (entry['key'] != digest([meta, history, world.tolist()]) or
                digest(entry['raw']) != entry['hash'] or entry['token'] != d['token']):
            raise ValueError('Mismatched detector input or output')
        hashes.append((entry['key'], entry['hash']))
        result.append(decode(entry['raw'], classes, world))
    return result, hashes


def paired(book, frames, detections, keys):
    a = [book.baseline(f) for f in frames]
    b = [dict(row) for row in a]
    audit = [{} for _ in a]
    for lo, hi in zip(keys, keys[1:]):
        sub = slice(lo, hi+1)
        times = [d['timestamp'] for d in frames[sub]]
        pred, why = track(times, a[sub], detections[sub], bridge_priors(book, frames[sub], a[sub]))
        b[sub], audit[sub] = pred, why
    for i in keys:
        if a[i].keys() != b[i].keys() or any(b[i][k] is not v for k, v in a[i].items()):
            raise ValueError('Modified annotation')
    tally = counts(*[[rows[i] for i in range(len(rows)) if i not in keys] for rows in [a, b, audit]])
    return a, b, audit, tally


def holdout(book, frames, detections, keys, root):
    errors, points = [], Counter()
    for lo, mid, hi in zip(keys, keys[1:], keys[2:]):
        sub = frames[lo:hi+1]
        times = [d['timestamp'] for d in sub]
        a = hidden_interval(book, sub)
        b, _ = track(times, a, detections[lo:hi+1])
        # Truth first accessed after both predictions. No keyframe semantics or speed in either mask.
        d = frames[mid]
        truth = book.baseline(d)
        j = mid-lo
        obs = scan(book, root, None, d, None, (a[j], b[j]))
        moving = np.zeros(len(obs.points), bool)
        covered = np.zeros_like(moving)
        for k, box in truth.items():
            local = box.local(obs.points)
            inside = (np.abs(local) <= box.size[[1, 0, 2]]*.5).all(1)
            covered |= inside
            if k not in a[0] or k not in a[-1]:
                continue
            speed = np.linalg.norm(a[0][k].center-a[-1][k].center)*1e6/(times[-1]-times[0])
            if speed >= .5:
                moving |= inside
            row = dict(lidar=d['token'], instance=k, name=box.name, speed=float(speed),
                       changed=b[j][k] is not a[j][k], truth=box.center.tolist())
            for tag, pred in [('A', a[j][k]), ('B', b[j][k])]:
                delta = pred.center-box.center
                row[tag] = dict(center=pred.center.tolist(), xy=float(np.linalg.norm(delta[:2])),
                                xyz=float(np.linalg.norm(delta)), yaw=float(abs(np.rad2deg(angle(box, pred)))))
            errors.append(row)
        points['moving_returns'] += int(moving.sum())
        points['outside_manual'] += int((~covered).sum())
        for tag, pred in [('A', a[j]), ('B', b[j])]:
            static = split(obs, pred, 'off', 0., .5, .5)[0]
            points[tag+'_moving_in_static'] += int((moving & static).sum())
            points[tag+'_outside_removed'] += int((~covered & ~static).sum())
            points[tag+'_missed'] += len(truth.keys()-pred.keys())
            points[tag+'_extra'] += len(pred.keys()-truth.keys())
        points['manual_boxes'] += len(truth)
    return errors, points


def metrics(errors):
    output = {}
    for name, rows in [('both_anchors', errors), ('moving', [e for e in errors if e['speed'] >= .5]),
                       ('changed', [e for e in errors if e['changed']])]:
        output[name] = dict(n=len(rows))
        if rows:
            for tag in 'AB':
                output[name][tag] = {k: float(np.mean([r[tag][k] for r in rows])) for k in ('xy','xyz','yaw')}
            output[name]['improved_xy'] = sum(r['A']['xy'] > r['B']['xy'] for r in rows)
            output[name]['worse_xy'] = sum(r['A']['xy'] < r['B']['xy'] for r in rows)
    return output


def row(box):
    return dict(center=box.center.tolist(), rotation=box.rotation.tolist(), wlh=box.size.tolist(),
                name=box.name, source=box.source)


def export(a, book, frames, keys, pair, dst, grid):
    scans, stats = [], Counter()
    packed = {'A': [], 'B': []}
    for i, d in enumerate(frames):
        s = scan(book, a.root, a.version, d, a.segroot, (pair[0][i], pair[1][i]))
        scans.append(s)
        left, right = [split(s, boxes, "off", a.margin, a.min_speed, a.mos_threshold)[0] for boxes in s.boxes]
        stats.update(static_A=int(left.sum()), static_B=int(right.sum()),
                     static_to_instance=int((left & ~right).sum()), instance_to_static=int((right & ~left).sum()))
        s.tree = None
    for i in keys:
        d = frames[i]
        ref = np.linalg.inv(book.ego(d))
        rec = dict(version=a.version, sensors={'LIDAR_TOP': dict(token=d['token'], path=d['filename'],
                   to_ref=(ref @ book.world(d)).round(10).tolist())})
        single = observed_gt(*read_lidar(a.root, rec, a.segroot), grid)
        direct = (single != 255) & (single > 0)
        evidence = []
        for idx, tag in enumerate('AB'):
            gt, ev = build(scans, scans[i], ref, single, grid, a, bool(idx), 'off', True)
            if not np.array_equal(gt[direct], single[direct]) or (gt[ev['rejected']] != 255).any():
                raise ValueError("Ray invariant failed")
            packed[tag].append(gt)
            evidence.append(ev)
            stats[tag+'_rejected'] += int(ev['rejected'].sum())
            stats[tag+'_occupied'] += int(((gt > 0) & (gt != 255)).sum())
        if not np.array_equal(evidence[0]['free_votes'], evidence[1]['free_votes']):
            raise ValueError('Ray evidence changed')
        x, y = (packed[k][-1] for k in 'AB')
        ax, by = ((g > 0) & (g != 255) for g in (x,y))
        stats.update(voxel_changes=int((x != y).sum()), occ_added=int((by & ~ax).sum()),
                     occ_lost=int((ax & ~by).sum()), foreground_flips=int(((x==2) != (y==2)).sum()))
    for tag in 'AB':
        path = dst/(tag+'.npz')
        np.savez_compressed(path, gt=np.stack(packed[tag]), samples=[frames[i]['sample_token'] for i in keys])
        stats[tag+'_sha256'] = file_hash(path)
    return stats


def run(a):
    book = Index(a.root/a.version, {a.scene})
    fs = book.by_scene[a.scene]
    keys = indices(fs, a.begin, a.end)
    detections, hashes = load(book, a.root, fs, keys, a.detections)
    frames = fs[keys[0]:keys[-1]+1]
    keys = [i-keys[0] for i in keys]
    grid = Grid(**SCAN_CONFIG['grid'])
    protocol = dict(scene=a.scene, first=a.begin, last=a.begin+len(keys)-1, version=a.version,
                    model=SHA256, inference=a.detections.name, detections=digest(hashes),
                    min_free=a.min_free, reject_ratio=a.reject_ratio, motion='off', grid=vars(grid),
                    code=digest({str(p): file_hash(p) for p in [Path('tools/cmt_compare.py'),
                          Path('rolls/data/nuscenes.py'), Path('rolls/data/transforms.py'),
                          *Path('rolls/cmt').glob('*.py'), *Path('rolls/multiframe').glob('*.py')]}),
                    labels=digest([file_hash(a.segroot/'lidarseg'/a.version/(frames[i]['token']+'_lidarseg.bin'))
                                   for i in keys]),
                    metadata=digest([file_hash(p) for p in sorted((a.root/a.version).glob('*.json'))]))
    dst = a.out/a.scene/digest(protocol)[:16]
    dst.mkdir(exist_ok=True, parents=True)
    left, right, audit, tally = paired(book, frames, detections, keys)
    errors, points = holdout(book, frames, detections, keys, a.root)
    write(dst/'holdout.json', errors)
    write(dst/'tracks.json', [dict(lidar=f['token'], timestamp=f['timestamp'], key=f['is_key_frame'],
          A={k:row(v) for k,v in x.items()}, B={k:row(v) for k,v in y.items()}, audit=why)
          for f,x,y,why in zip(frames, left, right, audit)])
    stats = export(a, book, frames, keys, (left, right), dst, grid)
    result = dict(protocol=protocol, scans=len(frames), targets=len(keys), tracks=dict(tally),
                  holdout=metrics(errors), residual=dict(points), gt=dict(stats))
    write(dst/'comparison.json', result)
    print(dst, result['tracks'], result['holdout']['moving'], result['residual'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument('--detections', type=Path, required=True)
    p.add_argument('--segroot', type=Path, required=True)
    p.set_defaults(min_free=2, reject_ratio=2., margin=.4, min_speed=.5, mos_threshold=.5)
    run(p.parse_args())
