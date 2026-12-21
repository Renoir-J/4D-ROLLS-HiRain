"""Build dual-resolution mini LOS labels, with an audit against LIDAR_TOP."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
from rolls.data.nuscenes import index
from rolls.multiframe.nucraft import (NMIN, LOW, MAP, CHANNELS, STEP, SHAPE, decode_file,
                                       generate)


def alignment(root, row, seg, volume):
    r = row['sensors']['LIDAR_TOP']
    p = np.fromfile(root/r['path'],'<f4').reshape(-1,5)[:,:3].astype(float)
    y = np.fromfile(seg/'lidarseg/v1.0-mini'/(r['token']+'_lidarseg.bin'),np.uint8)
    valid = (y>0)&(y<31)&(np.linalg.norm(p[:,:2],axis=1)>=1.)&np.isfinite(p).all(1)
    p,y = p[valid],y[valid]
    T = np.asarray(r['to_ref'])
    ego = p@T[:3,:3].T+T[:3,3]
    ijk = np.floor((p-NMIN)/STEP).astype(np.int32)
    support = ((ijk>=0)&(ijk<volume.shape[::-1])).all(1)
    p,y,ego,ijk = p[support],y[support],ego[support],ijk[support]
    def score(q):
        ok = ((q>=0)&(q<volume.shape[::-1])).all(1)
        match = volume[tuple(q[ok,::-1].T)]
        return [int(np.count_nonzero(match)),int(np.count_nonzero(match==y[ok]+1))]
    return dict(n=len(p), lidar=score(ijk), swap_xy=score(ijk[:,[1,0,2]]),
                ego=score(np.floor((ego-NMIN)/STEP).astype(int)),
                ego_z32=score(np.floor((ego-[-51.2,-51.2,-3.2])/STEP).astype(int)),
                z_minus=score(ijk-[0,0,1]), z_plus=score(ijk+[0,0,1]),
                half_shift=score(np.floor((p-NMIN)/STEP+.5).astype(int)))


def histogram(gt, los):
    def hist(v):
        h=np.bincount(v,minlength=256)
        return h[[0,1,2,3,255]].tolist()
    return dict(full=hist(gt.ravel()),lidar=hist(gt[los&1!=0]),radar=hist(gt[los&62!=0]),
                any=hist(gt[los!=0]),per_sensor=[int(np.count_nonzero(los&(1<<i))) for i in range(6)])


def save_json(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)


def source_meta(a):
    paths={p.stem:p for p in a.source.glob('*.bin')}
    compact={p.stem:p for p in a.source.glob('*.xz')}
    if paths and compact:
        raise ValueError('Use one source format at a time')
    hashes={}
    if compact:
        for line in (a.source.parent/'compress.log').read_text().splitlines():
            token,n,raw,grid,size=line.split()
            hashes[token]=(raw,grid)
        if not a.partial:
            if set(compact)!=set(hashes):
                raise ValueError('Missing compact hashes')
            root=a.source.parent
            if (root/'complete').read_text().strip()!='7f1323f9d7f25dee4d499791bc31c242a2b7640faf880480aa3efa311469b564':
                raise ValueError('Wrong archive')
            raw={Path(p).stem:sha for sha,p in (l.split() for l in (root/'mini.sha').read_text().splitlines())}
            if raw!={k:v[0] for k,v in hashes.items()}:
                raise ValueError('Raw file checksums differ')
        paths={k:v for k,v in compact.items() if k in hashes}
    return paths,hashes


def frame(a,row,src,digests,version):
    token=src.stem
    dst=a.out/row['scene']/token
    dst.parent.mkdir(exist_ok=True)
    path=dst.with_suffix('.npz')
    report=dst.with_suffix('.json')
    if report.is_file() and path.is_file() and digests:
        r=json.loads(report.read_text())
        if (r['version']==version and r['native_grid_sha256']==digests[1] and r['raw_sha256']==digests[0]
                and r['sample']==row['id'] and r['lidar']==token
                and r['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()):
            return r
    volume,ijk,ids,digest=decode_file(src,digests[1] if digests else None)
    rawsha=digests[0] if digests else hashlib.sha256(src.read_bytes()).hexdigest()
    cal=np.asarray([row['sensors'][ch]['to_ref'] for ch in CHANNELS])
    audit=alignment(a.root,row,a.seg,volume)
    data=dict(lidar=token,sample=row['id'],scene=row['scene'],channels=CHANNELS,
              to_ego=cal,lower=LOW,radar_fov=a.fov,step=np.array([.2,.4]),
              sensor_tokens=[row['sensors'][s]['token'] for s in CHANNELS],
              sensor_ts_us=[row['sensors'][s]['ts_us'] for s in CHANNELS])
    report_data=dict(scene=row['scene'],lidar=token,sample=row['id'],version=version,
                     native_grid_sha256=digest,raw_sha256=rawsha,alignment=audit,
                     source_points=len(ids),sensor_origins=cal[:,:3,3].tolist())
    valid,pair=generate(ijk,ids,cal,a.lib,a.fov)
    data['origin_valid']=valid
    report_data['origin_valid']=valid.tolist()
    for tag,(gt,bits,mask) in zip(('02','04'),pair,strict=True):
        if np.any((mask!=0)&(gt==255)) or not np.isin(gt,[0,1,2,3,255]).all():
            raise ValueError('Label or visibility contract')
        data['gt'+tag]=gt
        data['los'+tag]=mask
        data['semantic_bits'+tag]=bits
        report_data[tag]=histogram(gt,mask)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data)
    with np.load(tmp,allow_pickle=False) as f:
        if not all(np.array_equal(f[k],v) for k,v in data.items()):
            raise ValueError('NPZ verification failed')
    tmp.replace(path)
    report_data['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    save_json(report,report_data)
    print(row['scene'],token,report_data['02']['per_sensor'],flush=True)
    return report_data


def build(a):
    rows=list(index(a.root,'v1.0-mini',a.splits))
    rows.sort(key=lambda r:(r['scene'],r['ref_ns']))
    paths,hashes=source_meta(a)
    expected={r['sensors']['LIDAR_TOP']['token'] for r in rows}
    if len(expected)!=404 or len(rows)!=404 or len({r['id'] for r in rows})!=404:
        raise ValueError('Expected mini split')
    if not paths or not set(paths)<=expected or (not a.partial and set(paths)!=expected):
        raise ValueError('LIDAR_TOP token coverage')
    a.out.mkdir(parents=True,exist_ok=True)
    version=hashlib.sha256(Path(__file__).read_bytes()+Path('rolls/multiframe/nucraft.py').read_bytes()
                +a.lib.read_bytes()+str(a.fov).encode()).hexdigest()
    def worker(r):
        t=r['sensors']['LIDAR_TOP']['token']
        return frame(a,r,paths[t],hashes.get(t),version)
    with ThreadPoolExecutor(a.workers) as pool:
        records=list(pool.map(worker,[r for r in rows if r['sensors']['LIDAR_TOP']['token'] in paths]))
    doc=dict(status='partial' if a.partial else 'complete',frames=len(records),version=version,
             native='occupancy_0.2.tar.gz',lower=LOW.tolist(),shape=SHAPE,step=STEP,channels=CHANNELS,
             radar_horizontal_fov=a.fov,native_to_gt=MAP.tolist(),priority=[3,1,2],
             counts_order=[0,1,2,3,255],records=records)
    for tag in ('02','04','alignment'):
        doc[tag]={k:np.sum([r[tag][k] for r in records],axis=0).tolist() for k in records[0][tag]}
    if not a.partial:
        score=doc['alignment']
        if any(score['lidar'][0] <= v[0] for k,v in score.items() if k not in ('lidar','n')):
            raise ValueError('Review source frame against measured LiDAR')
    save_json(a.out/('partial.json' if a.partial else 'manifest.json'),doc)
    print(json.dumps({k:v for k,v in doc.items() if k in ['alignment','02','04','frames']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','seg','splits','source','lib','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--fov',type=float,default=120.)
    p.add_argument('--partial',action='store_true')
    build(p.parse_args())
