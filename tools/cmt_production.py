"""Hoffman2 B-only production. One CUDA detection task or CPU consumer per shard."""
import argparse
import fcntl
from pathlib import Path
import shutil
import tempfile
from time import monotonic
from types import SimpleNamespace

import numpy as np

from rolls.multiframe.labels import SCAN_CONFIG

from rolls.cmt.cuda import CudaDetector
from rolls.cmt.model import SHA256
from rolls.cmt.tracking import decode
from rolls.common import digest, file_hash, read_json, write
from rolls.data.nuscenes import observed_gt, read_lidar
from rolls.data.transforms import Grid
from rolls.multiframe.boxes import Index
from rolls.multiframe.fusion import scan, build, split
from tools.cmt_compare import paired
from tools.cmt_infer import indices, inputs
from tools.cmt_probe import model_id

VERSION = 'v1.0-trainval'
BACKEND = 'cuda-spconv'
CHUNK = 40


def validate_gate(gate):
    if (gate['passed'] is not True or gate['checkpoint'] != SHA256 or gate['code'] != model_id()
            or len(gate['checks']) < 3 or gate['cuda_convs'] != 189 or gate['gpu_fps'] <= 0):
        raise ValueError('Require successful matching CUDA preflight')


def store(path, **arrays):
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    with np.load(tmp, allow_pickle=False) as saved:
        for key,value in arrays.items():
            if not np.array_equal(value,saved[key]):
                raise ValueError(f'Corrupt output {path}')
    tmp.replace(path)


def read_chunk(path, expected, key):
    with np.load(path, allow_pickle=False) as data:
        if data['key'].item() != key or data['tokens'].tolist() != expected:
            raise ValueError(f'Wrong input in {path}')
        matrix, lengths = data['raw'], data['lengths']
        if (len(lengths) != len(expected) or np.any(lengths > 300) or np.any(lengths < 1)
                or matrix.shape != (sum(lengths),11) or not np.isfinite(matrix).all()):
            raise ValueError(f'Wrong detection payload {path}')
        return np.split(matrix,np.cumsum(lengths)[:-1])


def detect(book, frames, local, folder, key, model):
    import torch
    tokens = [d['token'] for d in frames]
    chunks = []
    start = monotonic()
    for first in range(0,len(frames),CHUNK):
        path = folder/f'{first:04d}.npz'
        ids = tokens[first:first+CHUNK]
        if not path.exists():
            raw = [model(inputs(book,local,frames,i)[0]) for i in range(first,first+len(ids))]
            store(path, key=key, tokens=ids, raw=np.concatenate(raw), lengths=[len(r) for r in raw])
        read_chunk(path,ids,key)
        chunks.append(dict(file=path.name,sha256=file_hash(path)))
        print(folder.name,first+len(ids),len(frames),round(monotonic()-start,2),flush=True)
    write(folder/'complete.json',dict(key=key,classes=model.classes,chunks=chunks,backend=BACKEND,
          gpu=torch.cuda.get_device_name(),checkpoint=SHA256,sources=len(tokens),seconds=monotonic()-start))


def restored(book, frames, folder, key):
    marker = read_json(folder/'complete.json')
    if (marker['key'] != key or marker['backend'] != BACKEND or marker['sources'] != len(frames)
            or marker['checkpoint'] != SHA256):
        raise ValueError(f'Invalid detection cache {folder}')
    det = []
    for item in marker['chunks']:
        path = folder/item['file']
        if file_hash(path) != item['sha256']:
            raise ValueError(f'Changed chunk {path}')
        sub = frames[len(det):len(det)+CHUNK]
        raw = read_chunk(path,[f['token'] for f in sub],key)
        det.extend(decode(r,marker['classes'],book.world(d)) for r,d in zip(raw,sub,strict=True))
    if len(det) != len(frames):
        raise ValueError('Missing sweeps')
    return det


def process(book, frames, keys, local, seg, folder, dst, key, revision, gate_hash):
    started = monotonic()
    det = restored(book,frames,folder,key)
    _, boxes, _, counts = paired(book,frames,det,keys)
    grid = Grid(**SCAN_CONFIG['grid'])
    opt = SimpleNamespace(margin=.4,min_speed=.5,mos_threshold=.5,min_free=2,reject_ratio=2.)
    scans = []
    for d,b in zip(frames,boxes,strict=True):
        s = scan(book,local,VERSION,d,seg,(b,b))
        split(s,b,'off',.4,.5,.5)
        s.tree = None
        scans.append(s)
    volumes = []
    for i in keys:
        d = frames[i]
        ref = np.linalg.inv(book.ego(d))
        rec = dict(version=VERSION,sensors={'LIDAR_TOP':dict(token=d['token'],path=d['filename'],
                   to_ref=(ref@book.world(d)).round(10).tolist())})
        single = observed_gt(*read_lidar(local,rec,seg),grid)
        gt,ev = build(scans,scans[i],ref,single,grid,opt,True,'off',True)
        direct = (single>0)&(single!=255)
        if not np.array_equal(single[direct],gt[direct]) or (gt[ev['rejected']]!=255).any():
            raise ValueError('Ray or direct-hit invariant failed')
        volumes.append(gt)
    dst.mkdir(exist_ok=True,parents=True)
    out = dst/'B.npz'
    store(out,gt=np.stack(volumes),samples=[frames[i]['sample_token'] for i in keys],
          lidar=[frames[i]['token'] for i in keys],source_tokens=[d['token'] for d in frames])
    write(dst/'summary.json',dict(scene=dst.name,version=VERSION,method='B',commit=revision,
          checkpoint=SHA256,backend=BACKEND,post_backend='cpu',gate_sha256=gate_hash,
          detection_key=key,cache_sha256=file_hash(folder/'complete.json'),motion='off',
          min_free=2,reject_ratio=2.,grid=vars(grid),sources=len(frames),targets=len(keys),
          counts=dict(counts),seconds=monotonic()-started,sha256=file_hash(out)))


def run(base, phase, shard):
    gate = read_json(base/'gate.json')
    validate_gate(gate)
    revision = (base/'revision.txt').read_text().strip()
    if len(revision)!=40:
        raise ValueError('Missing release revision')
    meta = base/'meta'/f'{shard:03d}'
    hashes = read_json(meta/'hashes.json')
    if not all(file_hash(meta/k)==v for k,v in hashes.items()):
        raise ValueError('Changed metadata')
    names = sorted(d['name'] for d in read_json(meta/'scene.json'))
    print(phase,shard,names,flush=True)
    book = Index(meta,set(names))
    model = None
    for name in names:
        folder = base/'cache'/name
        dst = base/'results'/name
        folder.mkdir(exist_ok=True,parents=True)
        with (folder/'.lock').open('a') as lock, tempfile.TemporaryDirectory() as tmp:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            local = Path(tmp)
            frames = book.by_scene[name]
            keys = indices(frames,0,None)
            if keys[0] or keys[-1]!=len(frames)-1:
                raise ValueError('Unexpected sweep outside manual anchors')
            raw_files = []
            for d in frames:
                f = local/d['filename']
                f.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(base.parent.parent/'data/nuscenes'/d['filename'],f)
                raw_files.append((d['token'],file_hash(f)))
            key = digest([revision,gate['code'],SHA256,hashes,raw_files])
            if phase=='detect':
                if (folder/'complete.json').exists():
                    restored(book,frames,folder,key)
                else:
                    if model is None:
                        model = CudaDetector(base.parent/'lidar_voxel0075_epoch20.pth')
                    detect(book,frames,local,folder,key,model)
            else:
                stamp = dst/'summary.json'
                if stamp.is_file() and (dst/'B.npz').is_file():
                    prev = read_json(stamp)
                    if prev['detection_key']==key and prev['sha256']==file_hash(dst/'B.npz'):
                        print('Verified previous B',name,flush=True)
                        continue
                process(book,frames,keys,local,base.parent,folder,dst,key,revision,file_hash(base/'gate.json'))
            print('Verified',phase,name,flush=True)


def verify(base):
    from tools.package_b_gt import validate, scenes
    validate_gate(read_json(base/'gate.json'))
    expected = scenes(base.parent.parent/'data/nuscenes'/VERSION)
    if len(expected)!=850 or sum(map(len,expected.values()))!=34149:
        raise ValueError('Unexpected trainval split')
    seen, scans, checks = set(), set(), []
    for name, samples in sorted(expected.items()):
        info = read_json(base/'results'/name/'summary.json')
        if (info['scene']!=name or info['backend']!=BACKEND or info['gate_sha256']!=file_hash(base/'gate.json')
                or info['commit']!=(base/'revision.txt').read_text().strip()
                or info['cache_sha256']!=file_hash(base/'cache'/name/'complete.json')):
            raise ValueError(f'Inconsistent B cache {name}')
        sources,_ = validate(base/'results',info,samples)
        if scans.intersection(sources) or seen.intersection(samples):
            raise ValueError('Duplicate scan or sample')
        seen.update(samples)
        scans.update(sources)
        checks.append(info)
    if len(seen)!=34149 or len(scans)!=read_json(base/'meta/ready.json')['sources']:
        raise ValueError('Coverage mismatch')
    write(base/'results/verified.json',dict(method='B',backend=BACKEND,scenes=len(expected),targets=len(seen),
          sources=len(scans),checks=checks))
    print('Verified B',len(expected),len(seen),len(scans))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['detect','post','verify'])
    p.add_argument('base',type=Path)
    p.add_argument('--shard',type=int)
    a = p.parse_args()
    if a.phase=='verify':
        verify(a.base)
    else:
        run(a.base,a.phase,a.shard)
