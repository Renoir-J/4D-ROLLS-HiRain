"""Real trainval CUDA gate. Compare independent CPU and spconv encoders and detections."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from rolls.cmt.cuda import CudaDetector
from rolls.cmt.encoder import encode
from rolls.cmt.model import Detector, SHA256
from rolls.common import file_hash, digest, write
from rolls.multiframe.boxes import Index
from tools.cmt_infer import inputs


def model_id():
    return digest({f.name:file_hash(f) for f in Path('rolls/cmt').glob('*.py')})


def compare(cpu, gpu):
    a = cpu[cpu[:,9]>=.35]
    b = gpu[gpu[:,9]>=.30]
    if not len(a) or len(b)<len(a):
        raise ValueError('Insufficient detections')
    dist = np.linalg.norm(a[:,None,:3]-b[None,:,:3],axis=2)
    i,j = linear_sum_assignment(dist+1e4*(a[:,None,10]!=b[None,:,10]))
    delta = np.abs(a[i]-b[j])
    yaw = np.abs(np.arctan2(np.sin(delta[:,6]),np.cos(delta[:,6])))
    out = dict(matched=len(i), max_center_m=float(dist[i,j].max()), max_score=float(delta[:,9].max()),
               max_dim_m=float(delta[:,3:6].max()), max_yaw_rad=float(yaw.max()),
               max_vel=float(delta[:,7:9].max()))
    if (np.any(delta[:,10]) or out['max_center_m']>.05 or out['max_score']>.03 or
            out['max_dim_m']>.08 or out['max_yaw_rad']>.08 or out['max_vel']>.15 or
            len(set(np.flatnonzero(b[:,9]>=.40))-set(j))):
        raise ValueError(f'Detection mismatch {out}')
    return out


@torch.inference_mode()
def run(a):
    from rolls.cmt.toolkit import check_toolkit
    check_toolkit()
    import spconv
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Expect one visible CUDA device per Slurm task')
    book = Index(a.root/'v1.0-trainval',{a.scene})
    frames = book.by_scene[a.scene]
    m = len(frames)//2
    which = [m-1,m,m+1]
    batch = [inputs(book,a.root,frames,i)[0] for i in which]
    cpu = Detector(a.weights,'cpu')
    gpu = CudaDetector(a.weights)
    print('Device',torch.cuda.get_device_name(),torch.version.cuda,spconv.__version__,flush=True)
    gpu(batch[0])
    torch.cuda.synchronize()
    rows = []
    for i,pts in zip(which,batch):
        start = perf_counter()
        ref = cpu(pts)
        cpu_elapsed = perf_counter()-start
        pred = gpu(pts)
        torch.cuda.synchronize()
        cpu_bev = encode(cpu.w,pts)
        gpu_bev = gpu.sparse(pts).cpu().numpy()
        rel = float(np.linalg.norm(cpu_bev-gpu_bev)/max(1e-8,np.linalg.norm(cpu_bev)))
        print('BEV',i,rel,flush=True)
        if not np.isfinite(rel) or rel > .005:
            raise ValueError('Sparse encoder disagreement')
        row = dict(lidar=frames[i]['token'], bev_relative_l2=rel, cpu_seconds=cpu_elapsed,
                   **compare(ref,pred))
        print(row,flush=True)
        rows.append(row)
    before = gpu.calls
    torch.cuda.synchronize()
    t = perf_counter()
    for pts in batch*3:
        gpu(pts)
    torch.cuda.synchronize()
    elapsed = perf_counter()-t
    if gpu.calls-before != 21*9:
        raise RuntimeError('Expected 189 CUDA sparse convolutions')
    result = dict(checkpoint=SHA256, code=model_id(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), spconv=spconv.__version__, checks=rows, scene=a.scene,
                  peak_bytes=torch.cuda.max_memory_allocated(), gpu_fps=9/elapsed,
                  cpu_fps=3/sum(r['cpu_seconds'] for r in rows), cuda_convs=gpu.calls-before, passed=True)
    print('CUDA verified',result,flush=True)
    write(a.out,result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('root','out','weights'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--scene',default='scene-0001')
    run(p.parse_args())
