"""Validate and package only verified trainval B outputs and one BEV/3D preview per scene."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image

from tools.render_b_gt import render_file

COMMIT = 'a63a7527275bb232193d60ef6085ddfed4d64fa3'
CHECKPOINT = 'e2a82a8b8d8bad911e315db94e19642bf2141e5eb15da5d9ac8041febb1ce74f'


def load(p):
    return json.loads(p.read_text())


def fingerprint(p):
    return sha256(p.read_bytes()).hexdigest()


def scenes(meta):
    names = {r['token']: r['name'] for r in load(meta/'scene.json')}
    samples = defaultdict(list)
    for row in load(meta/'sample.json'):
        samples[names[row['scene_token']]].append((row['timestamp'],row['token']))
    return {k:[t for _,t in sorted(v)] for k,v in samples.items()}


def validate(root, info, targets):
    name = info['scene']
    folder = root/name
    path = folder/'B.npz'
    schema = dict(version='v1.0-trainval', method='B', commit=COMMIT, checkpoint=CHECKPOINT,
                  backend='cpu', motion='off', min_free=2, reject_ratio=2.,
                  grid=dict(size=.4, lower=[0,-25.6,-3],shape=[128,128,15]),targets=len(targets))
    if info.get('backend') == 'cuda-spconv':
        revision = info.get('commit','')
        keys = ('gate_sha256','detection_key','cache_sha256')
        if (len(revision)!=40 or any(len(info.get(k,''))!=64 for k in keys)
                or any(c not in '0123456789abcdef' for c in revision+''.join(info[k] for k in keys))):
            raise ValueError('Missing CUDA provenance')
        schema.update(backend='cuda-spconv',post_backend='cpu',commit=revision)
    if any(info.get(k) != v for k,v in schema.items()) or info != load(folder/'summary.json'):
        raise ValueError(f'{name} summary or protocol mismatch')
    if fingerprint(path) != info['sha256']:
        raise ValueError(f'{name} SHA-256 mismatch')
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {'gt','samples','lidar','source_tokens'}:
            raise ValueError(f'{name} unexpected fields')
        gt = f['gt']
        if f['samples'].tolist() != targets or gt.shape != (len(targets),128,128,15) or gt.dtype != np.uint8:
            raise ValueError(f'{name} GT shape, type or IDs')
        sources = f['source_tokens'].tolist()
        ids = f['lidar'].tolist()
        positions = {t:i for i,t in enumerate(sources)}
        if (len(positions) != len(sources) or len(sources) != info['sources']
                or len(set(ids)) != len(targets) or len(ids) != len(targets)
                or [v for v in sources if v in set(ids)] != ids):
            raise ValueError(f'{name} LiDAR IDs')
        counts = np.bincount(gt.ravel(),minlength=256)
        if counts[6:255].any() or not counts[1:6].sum():
            raise ValueError(f'{name} invalid labels')
    return sources, [int(counts[i]) for i in (0,1,2,3,4,5,255)]


def preview(args):
    path, dst = args
    idx = render_file(path,dst)
    with Image.open(dst) as img:
        img.verify()
    return dict(frame=idx, render_sha256=fingerprint(dst))


def pack(out, number, batch):
    name = f'B-{number:03d}-{batch[0][1][:10]}-to-{batch[-1][1][:10]}.zip'
    archive = out/name
    tmp = archive.with_suffix('.zip.tmp')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=1) as z:
        for path, rel in batch:
            z.write(path,rel)
    with ZipFile(tmp) as z:
        if z.testzip() is not None or len(z.namelist()) != len(batch):
            raise ValueError(f'Invalid archive {name}')
    tmp.replace(archive)
    return dict(file=name, size=archive.stat().st_size, sha256=fingerprint(archive),
                scenes=[rel.split('/')[0] for _,rel in batch[::3]])


def run(root, meta, out, workers, max_mib):
    verified = load(root/'verified.json')
    expected = scenes(meta)
    checks = {r['scene']:r for r in verified['checks']}
    samples = [s for seq in expected.values() for s in seq]
    if (verified['method'] != 'B' or len(expected) != 850 or verified['scenes'] != 850
            or len(checks) != len(verified['checks']) or checks.keys() != expected.keys()
            or len(samples) != 34149 or len(set(samples)) != 34149 or verified['targets'] != 34149):
        raise ValueError('Expected exactly 850 trainval scenes and 34149 unique targets')
    print('Checking all source archives before rendering',flush=True)
    seen, jobs, records = set(), [], {}
    for name in sorted(expected):
        ids, counts = validate(root, checks[name], expected[name])
        if seen.intersection(ids):
            raise ValueError(f'Cross-scene LiDAR overlap {name}')
        seen.update(ids)
        jobs.append((root/name/'B.npz',out/'renders'/(name+'.png')))
        records[name] = dict(counts=counts,targets=len(expected[name]),sha256=checks[name]['sha256'])
    out.mkdir(exist_ok=True,parents=True)
    releases = {(v['commit'],v['backend'],v.get('gate_sha256')) for v in checks.values()}
    if len(releases)!=1:
        raise ValueError('Mixed releases')
    revision, backend, gate = releases.pop()
    manifest = dict(commit=revision,backend=backend,gate_sha256=gate,checkpoint=CHECKPOINT,scenes=850,targets=34149,sources=len(seen),
                    label_order=[0,1,2,3,4,5,255],records=records,parts=[])
    batch, size = [], 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(name,rendered) in enumerate(zip(sorted(expected),pool.map(preview,jobs)),1):
            records[name].update(rendered)
            records[name]['sample'] = expected[name][rendered['frame']]
            files = [(root/name/'B.npz',name+'/B.npz'),(root/name/'summary.json',name+'/summary.json'),
                     (out/'renders'/(name+'.png'),name+'/preview.png')]
            add = sum(f.stat().st_size for f,_ in files)
            if batch and size+add > max_mib*1024**2:
                manifest['parts'].append(pack(out,len(manifest['parts'])+1,batch))
                batch, size = [], 0
            batch.extend(files)
            size += add
            if i % 50 == 0:
                print('Rendered',i,flush=True)
    manifest['parts'].append(pack(out,len(manifest['parts'])+1,batch))
    (out/'verified.json').write_bytes((root/'verified.json').read_bytes())
    manifest['verified_sha256'] = fingerprint(out/'verified.json')
    temp = out/'manifest.tmp'
    temp.write_text(json.dumps(manifest,indent=2))
    temp.replace(out/'manifest.json')
    print('Verified',len(records),'scenes in',len(manifest['parts']),'parts',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','meta','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--max-mib',type=int,default=24)
    a = p.parse_args()
    run(a.root,a.meta,a.out,a.workers,a.max_mib)
