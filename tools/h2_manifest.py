"""Shared release checks. Keep compatible with DTN Python 3.6."""
import hashlib
import json
import os
from pathlib import Path
import re

COUNTS = {'scenes': 850, 'targets': 34149, 'sources': 331886}
INDEX = 'delivery-index.json'
EXTRAS = {'manifest.json', 'verified.json', 'cache-manifest.json', 'gpu-preflight.json',
          'run-config.json', 'execution.jsonl', 'README.md'}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', encoding='utf8') as out:
        json.dump(obj, out, sort_keys=True, indent=2, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


def describe(path):
    require(path.is_file() and not path.is_symlink(), 'Missing or linked '+path.name)
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            md5.update(block)
            sha.update(block)
    return dict(size=path.stat().st_size, md5=md5.hexdigest(), sha256=sha.hexdigest())


def coverage(out, index):
    files = index['files']
    gt, cache, report = [read(out/n) for n in ('manifest.json', 'cache-manifest.json', 'verified.json')]
    for doc in (index, gt, cache, report):
        require(all(doc[k] == v for k, v in COUNTS.items()), 'Wrong trainval coverage')
        require(doc['backend'] == 'cuda-spconv', 'Wrong detection backend')
    names = sorted(gt['records'])
    require(len(names) == COUNTS['scenes'] and names == sorted(cache['records'])
            and all(re.fullmatch('scene-[0-9]{4}', n) for n in names), 'Scene mismatch')
    checks = {r['scene']: r for r in report['checks']}
    require(report['method'] == 'B' and sorted(checks) == names and len(report['checks']) == len(names),
            'Wrong checks')
    require(files['verified.json']['sha256'] == gt['verified_sha256']
            and files['gpu-preflight.json']['sha256'] == gt['gate_sha256']
            and gt['commit'] == cache['commit'] == index['commit'], 'Wrong release')
    for n in names:
        c, g, r = cache['records'][n], gt['records'][n], checks[n]
        require(c['complete_sha256'] == r['cache_sha256'] and c['sources'] == r['sources']
                and g['targets'] == r['targets'] and g['sha256'] == r['sha256']
                and r['commit'] == gt['commit'] and r['gate_sha256'] == gt['gate_sha256']
                and len(c['chunks']) == (c['sources']+39)//40, 'Scene provenance '+n)
    require(all(sum(r[k] for r in checks.values()) == COUNTS[k] for k in ('targets', 'sources')),
            'Coverage totals')
    expected = set(EXTRAS)
    for doc, prefix in ((gt,'B'), (cache,'CMT-L')):
        packed = []
        for i, part in enumerate(doc['parts'], 1):
            group = part['scenes']
            key = '{}-{:03d}-{}-to-{}.zip'.format(prefix, i, group[0], group[-1])
            require(key == part['file'] and all(part[k] == files[key][k] for k in ('sha256','size')),
                    'Bad part '+key)
            expected.add(key)
            packed.extend(group)
        require(packed == names, 'Non-exhaustive parts')
    for n in (names[0], names[len(names)//2], names[-1]):
        name = n+'.png'
        require(files[name]['sha256'] == gt['records'][n]['render_sha256'], 'Preview digest')
        expected.add(name)
    require(set(files) == expected, 'Missing or unexpected delivery file')


def inventory(base):
    out = base/'delivery'
    path = out/INDEX
    require(not out.is_symlink(), 'Linked output')
    stamp = read(base/'delivery.ready.json')
    index = read(path)
    spec = describe(path)
    require(stamp == spec, 'Changed index')
    coverage(out, index)
    items = dict(index['files'])
    items[INDEX] = spec
    return items
