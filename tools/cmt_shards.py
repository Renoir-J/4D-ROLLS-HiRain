"""Partition trainval metadata once to keep cluster tasks off the large global JSON tables."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from rolls.common import read_json, write, file_hash
from rolls.data.nuscenes import flat_records
from rolls.multiframe.boxes import records


def partition(meta, out, shards):
    scenes = sorted(read_json(meta/'scene.json'), key=lambda s:s['name'])
    groups = {s['token']: i%shards for i,s in enumerate(scenes)}
    samples = read_json(meta/'sample.json')
    by_sample = {s['token']:groups[s['scene_token']] for s in samples}
    folders = [out/f'{i:03d}' for i in range(shards)]
    for i,folder in enumerate(folders):
        write(folder/'scene.json',scenes[i::shards])
        write(folder/'sample.json',[s for s in samples if by_sample[s['token']]==i])
        for name in ('calibrated_sensor','category','sensor','instance'):
            dest = folder/(name+'.json')
            if not dest.exists():
                dest.symlink_to((meta/dest.name).resolve())

    def scatter(name, rows, assign):
        count = [0]*shards
        with ExitStack() as stack:
            files = [stack.enter_context((folder/(name+'.tmp')).open('w')) for folder in folders]
            for f in files:
                f.write('[')
            for row in rows:
                i = assign(row)
                f = files[i]
                if count[i]:
                    f.write(',\n')
                f.write(json.dumps(row,separators=(',',':')))
                count[i] += 1
            for f in files:
                f.write(']')
        for folder in folders:
            (folder/(name+'.tmp')).replace(folder/(name+'.json'))
        print(name,sum(count),flush=True)
        return sum(count)

    poses = {}
    def scan_shard(d):
        i = by_sample[d['sample_token']]
        poses[d['ego_pose_token']] = i
        return i

    scans = scatter('sample_data',records(meta/'sample_data.json',b'LIDAR_TOP/'),scan_shard)
    n = scatter('ego_pose',flat_records(meta/'ego_pose.json',{t.encode() for t in poses}),lambda d:poses[d['token']])
    if n != len(poses):
        raise ValueError('Missing LiDAR poses')
    scatter('sample_annotation',records(meta/'sample_annotation.json'),lambda d:by_sample[d['sample_token']])
    for folder in folders:
        write(folder/'hashes.json',{p.name:file_hash(p) for p in folder.glob('*.json') if p.name!='hashes.json'})
    write(out/'ready.json',dict(shards=shards,scenes=len(scenes),samples=len(samples),sources=scans))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('meta',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--shards',type=int,default=85)
    a = p.parse_args()
    partition(a.meta,a.out,a.shards)
