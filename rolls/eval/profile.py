import time

import numpy as np
import torch

from rolls.data.hirain import batch_points
from rolls.engine.train import amp, sync


def measure(fn, device, warmup=20, steps=100):
    for i in range(warmup):
        fn(i)
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    ms = []
    for i in range(steps):
        start = time.perf_counter()
        fn(i)
        sync(device)
        ms.append(1000*(time.perf_counter()-start))
    return dict(p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                fps=1000/np.mean(ms), steps=steps, warmup=warmup,
                peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else None,
                raw_ms=ms)


@torch.inference_mode()
def profile(model, dataset, device, read_raw=None):
    rows = dataset.splits["val"]
    cfg = dataset.cfg
    chunk = cfg["chunk"]
    prepared = [batch_points([dataset.radar(r["id"])], device) for r in rows[:100]]
    def network(i):
        with amp(device, cfg["amp"]):
            return model.predict(*prepared[i % len(prepared)], chunk)
    def end_to_end(i):
        token = rows[i % len(rows)]["id"]
        xyz = read_raw(token) if read_raw else dataset.radar(token)
        with amp(device, cfg["amp"]):
            p = model.predict(*batch_points([xyz], device), chunk)
        return p.argmax(1).byte().cpu().numpy()
    return dict(network=measure(network, device), end_to_end=measure(end_to_end, device),
                input="raw radar PCD + extrinsics + pose" if read_raw else "aligned radar .npy",
                precision="AMP FP16" if device.type == "cuda" and cfg["amp"] else "FP32", batch=1,
                chunk=chunk, shape=dataset.grid.shape, device=str(device))
