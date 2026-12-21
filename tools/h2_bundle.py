"""CPU-only publisher run from the frozen production checkout."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import numpy as np

from rolls.multiframe.labels import SCAN_CONFIG

if __package__:
    from .h2_manifest import COUNTS, EXTRAS, INDEX, coverage, describe, inventory, read, require, save
else:
    from h2_manifest import COUNTS, EXTRAS, INDEX, coverage, describe, inventory, read, require, save
from tools.cmt_production import read_chunk, CHUNK, BACKEND, validate_gate
from tools.package_b_gt import CHECKPOINT, run, fingerprint


def cache_scene(folder, info, tokens):
    marker = folder/'complete.json'
    doc = read(marker)
    require(not folder.is_symlink() and not marker.is_symlink()
            and fingerprint(marker) == info['cache_sha256'] and doc['key'] == info['detection_key']
            and doc['sources'] == len(tokens) == info['sources'] and doc['backend'] == BACKEND
            and len(doc['classes']) == 10 and doc['checkpoint'] == CHECKPOINT, 'Wrong marker '+folder.name)
    chunks = doc['chunks']
    ordered = [f'{i:04d}.npz' for i in range(0, len(tokens), CHUNK)]
    require([ch['file'] for ch in chunks] == ordered == sorted(p.name for p in folder.glob('*.npz')),
            'Missing or unordered blocks '+folder.name)
    files = [(marker, info['cache_sha256'])]
    for i, chunk in enumerate(chunks):
        path = folder/chunk['file']
        require(not path.is_symlink() and fingerprint(path) == chunk['sha256'], 'Changed '+str(path))
        with np.load(path, allow_pickle=False) as npz:
            require(set(npz.files) == {'raw','key','tokens','lengths'} and len(npz.files)==4,
                    'Unexpected detection fields')
        blocks = read_chunk(path, tokens[i*CHUNK:(i+1)*CHUNK], doc['key'])
        det = np.concatenate(blocks)
        require(np.isin(det[:,10], np.arange(10)).all() and (det[:,3:6]>0).all()
                and (det[:,9]>=0).all() and (det[:,9]<=1).all(), 'Bad detection values')
        files.append((path, chunk['sha256']))
    record = dict(sources=len(tokens), chunks=chunks, complete_sha256=info['cache_sha256'],
                  token_sha256=hashlib.sha256('\n'.join(tokens).encode()).hexdigest())
    return record, files, doc


def zip_cache(out, i, batch):
    names = list(batch)
    name = f'CMT-L-{i:03d}-{names[0]}-to-{names[-1]}.zip'
    path = out/name
    tmp = path.with_suffix('.zip.tmp')
    expected = {}
    with ZipFile(tmp, 'w') as z:
        for scene, entries in batch.items():
            for src, digest in entries:
                key = scene+'/'+src.name
                expected[key] = digest
                z.write(src, key)
    with ZipFile(tmp) as z:
        require(z.namelist() == list(expected) and all(hashlib.sha256(z.read(k)).hexdigest() == v
                for k,v in expected.items()), 'Corrupt cache ZIP')
    tmp.replace(path)
    return dict(file=name, scenes=names, **describe(path))


def bundle(base, max_mib=192):
    out = base/'delivery'
    if (base/'delivery.ready.json').exists():
        items = inventory(base)
        require(all(describe(out/k) == v for k,v in items.items()), 'Damaged release')
        print('Verified existing release')
        return
    validate_gate(read(base/'gate.json'))
    meta = base.parent.parent/'data/nuscenes/v1.0-trainval'
    root = base/'results'
    if not (out/'manifest.json').exists():
        run(root, meta, out, 4, max_mib)
    gt = read(out/'manifest.json')
    require(gt['verified_sha256'] == fingerprint(root/'verified.json') == fingerprint(out/'verified.json')
            and gt['gate_sha256'] == fingerprint(base/'gate.json')
            and gt['commit'] == (base/'revision.txt').read_text().strip(), 'Changed production run')
    header = dict(commit=gt['commit'], backend=BACKEND, **COUNTS)
    cache = dict(**header, parts=[], records={})
    checks = {r['scene']: r for r in read(out/'verified.json')['checks']}
    names = sorted(checks)
    seen, batch, size = set(), {}, 0
    with (out/'execution.jsonl').open('w') as log:
        for i, name in enumerate(names, 1):
            info = checks[name]
            with np.load(root/name/'B.npz', allow_pickle=False) as npz:
                tokens = npz['source_tokens'].tolist()
            require(not seen.intersection(tokens) and len(tokens)==len(set(tokens)), 'Duplicate scan')
            seen.update(tokens)
            record, files, mark = cache_scene(base/'cache'/name, info, tokens)
            cache['records'][name] = record
            if i == 1:
                cache['classes'] = mark['classes']
            require(mark['classes']==cache['classes'], 'Mixed classes')
            add = sum(p.stat().st_size for p,_ in files)
            if batch and size+add > max_mib*2**20:
                cache['parts'].append(zip_cache(out, len(cache['parts'])+1, batch))
                batch, size = {}, 0
            batch[name] = files
            size += add
            print(json.dumps(dict(scene=name, gpu=mark['gpu'], detect_seconds=mark['seconds'],
                  post_seconds=info['seconds'], sources=len(tokens), targets=info['targets'],
                  counts=info['counts'])), file=log)
            if i%50 == 0:
                print('Checked cache', i, len(seen), flush=True)
    require(len(seen) == COUNTS['sources'], 'Incomplete cache')
    cache['parts'].append(zip_cache(out, len(cache['parts'])+1, batch))
    save(out/'cache-manifest.json', cache)
    shutil.copyfile(base/'gate.json', out/'gpu-preflight.json')
    shutil.copyfile(Path(__file__).resolve().parents[1]/'docs/B-delivery.md', out/'README.md')
    cfg = SCAN_CONFIG
    jobs = {n:(base/(n+'.id')).read_text().strip() for n in ('data','probe','detect','post','verify','pack')}
    save(out/'run-config.json', dict(**header, jobs=jobs, grid=cfg['grid'], mapping=cfg['mapping'],
         mode='B', motion='off', margin=.4, min_free=2, reject_ratio=2., history=10,
         checkpoint=CHECKPOINT, packaging=(base/'delivery-code/revision.txt').read_text().strip()))
    allowed = set(EXTRAS)
    for n in (names[0],names[len(names)//2],names[-1]):
        key = n+'.png'
        shutil.copyfile(out/'renders'/key, out/key)
        allowed.add(key)
    for part in gt['parts'] + cache['parts']:
        allowed.add(part['file'])
    index = dict(**header, files={k:describe(out/k) for k in sorted(allowed)})
    coverage(out,index)
    save(out/INDEX,index)
    save(base/'delivery.ready.json',describe(out/INDEX))
    print('Ready',len(allowed)+1,'files',len(seen),'scans')


if __name__ == '__main__':
    bundle(Path(sys.argv[1]))
