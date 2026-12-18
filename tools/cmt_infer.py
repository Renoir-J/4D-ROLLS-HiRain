"""Run CMT-L on one scene or an inclusive range of keyframe indices (and every sweep between)."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from rolls.cmt.model import Detector, SHA256
from rolls.common import digest, file_hash, write, read_json
from rolls.multiframe.boxes import Index


def inputs(book, root, frames, i):
    target = frames[i]
    ref = np.linalg.inv(book.world(target))
    points, history = [], []
    for j in range(i, max(-1, i-11), -1):
        d = frames[j]
        mat = ref @ book.world(d)
        path = root/d["filename"]
        raw = np.fromfile(path, "<f4").reshape(-1, 5)
        if i != j:
            raw[:, :3] = raw[:, :3] @ mat[:3, :3].T + mat[:3, 3]
        raw[:, 4] = (target["timestamp"]-d["timestamp"])/1e6
        points.append(raw)
        history.append((d['token'], d['timestamp'], file_hash(path), mat.tolist()))
    return np.concatenate(points), history


def indices(frames, begin, end):
    keys = [i for i, d in enumerate(frames) if d['is_key_frame']]
    last = len(keys)-1 if end is None else end
    if not 0 <= begin < last < len(keys):
        raise ValueError("Need at least two ordered keyframes")
    return keys[begin:last+1]


def run(a):
    book = Index(a.root/a.version, {a.scene})
    frames = book.by_scene[a.scene]
    keys = indices(frames, a.begin, a.end)
    model = Detector(a.weights, a.device)
    signature = dict(model=SHA256, backend=a.device, torch=str(torch.__version__),
                     code={str(p): file_hash(p) for p in [Path(__file__), *Path('rolls/cmt').glob('*.py')]})
    # Use portable paths across clones.
    signature['code'] = {Path(k).name: v for k, v in signature['code'].items()}
    dst = a.out/a.scene/digest(signature)[:16]
    dst.mkdir(parents=True, exist_ok=True)
    write(dst/'model.json', dict(**signature, classes=model.classes))
    print(dst, flush=True)
    start = time.monotonic()
    for i in range(keys[0], keys[-1]+1):
        d = frames[i]
        points, history = inputs(book, a.root, frames, i)
        path = dst/(d['token']+'.json')
        key = digest([signature, history, book.world(d).tolist()])
        if path.exists():
            record = read_json(path)
            if record['key'] != key or digest(record['raw']) != record['hash']:
                raise ValueError(f"Stale detections {path}")
            continue
        raw = model(points).tolist()
        write(path, dict(key=key, token=d['token'], timestamp=d['timestamp'], history=history,
                         raw=raw, hash=digest(raw)))
        print(i, len(points), sum(r[9] >= .35 for r in raw), round(time.monotonic()-start, 1), flush=True)


def args(p):
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--version', default='v1.0-mini')
    p.add_argument('--scene', required=True)
    p.add_argument('--begin', type=int, default=0)
    p.add_argument('--end', type=int)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    args(parser)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu','mps','cuda'], default='cpu')
    run(parser.parse_args())
