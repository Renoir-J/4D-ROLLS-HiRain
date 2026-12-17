"""G3 train-only checks. No validation labels are used to select diagnostic frames."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rolls.common import environment, read_json
from rolls.data.prepared import Prepared
from rolls.engine.checkpoint import load
from rolls.engine.sampling import batch
from rolls.engine.train import amp, load_network, train
from rolls.eval.ssc import counts, summarize
from rolls.models.heads import probabilities
from rolls.report import report, table


def run(root, device):
    ds = Prepared(root)
    training = ds.splits["train"]
    if len(training) < 16:
        raise ValueError("G3 needs at least 16 training frames")
    # Select a frame with support in all classes without consulting held-out data.
    support = [min(r["counts"][:4]) if r["radar"] else 0 for r in training]
    if max(support) < 1:
        raise ValueError("No training frame has four observed classes")
    j = int(np.argmax(support))
    ds.splits["train"] = [training[j]] + training[:j] + training[j+1:]
    root = Path(root)
    original = ds.cfg["queries"]
    ds.cfg["queries"] = min(2048, 4*support[j])
    ck = root/"g3_one"
    def experiment(path, steps, n, lr, stop=None):
        state = path/"last.pt"
        kw = dict(output=path, steps=steps, batch_size=1, accumulate=1, overfit=n, lr=lr, validate=False)
        if not state.exists() and stop:
            train(ds, "conditional", device, stop=stop, **kw)
        if not state.exists() or load(state)["step"] < steps:
            train(ds, "conditional", device, resume=state.exists(), **kw)
        return [json.loads(s) for s in (path/"steps.jsonl").read_text().splitlines()]
    one = experiment(ck, 240, 1, .004, stop=40)
    net, state = load_network(ck/"last.pt", device)
    with torch.no_grad(), amp(torch.device(device), ds.cfg["amp"]):
        data, q, y, _ = batch(ds, ds.splits["train"][:1], "conditional",
                               np.random.default_rng(1), device, fixed=True)
        pred = probabilities(net(*data, q)[0], "conditional").argmax(-1)
    result = summarize(counts(y.cpu().numpy(), pred.cpu().numpy(), 4))
    unique = int(torch.unique(q[0], dim=0).shape[0])
    ds.cfg["queries"] = original
    sixteen = experiment(root/"g3_sixteen", 320, 16, .003)
    ds.splits["train"] = training
    pilot = root/"g3_pilot"
    if not (pilot/"last.pt").exists() or load(pilot/"last.pt")["step"] < 120:
        train(ds, "stage1", device, output=pilot, steps=120, batch_size=1, accumulate=1,
              timing=True, save_every=120, validate=False, resume=(pilot/"last.pt").exists())
    rows = [json.loads(s) for s in (pilot/"steps.jsonl").read_text().splitlines()][20:]
    msec = np.array([r["seconds"]*1000 for r in rows])
    peak = max(r["peak_mib"] or 0. for r in rows)
    loss1 = float(np.mean([r["loss"] for r in sixteen[:16]]))
    loss2 = float(np.mean([r["loss"] for r in sixteen[-16:]]))
    drop = 1-loss2/loss1
    resumed = read_json(ck/"summary.json")["resumed"]
    ok = (resumed == 40 and result["accuracy"] >= .95 and min(result["recall"]) > 0 and drop >= .5
          and unique == y.numel() and len(rows) == 100 and np.isfinite(msec).all())
    result.update(token=ds.splits["train"][j]["id"], unique_queries=unique, resumed_at=resumed,
                  first_loss=loss1, final_loss=loss2, drop=drop, timing_steps=len(rows), peak_mib=peak,
                  it_s=1000/msec.mean(), p50_ms=float(np.median(msec)), p95_ms=float(np.percentile(msec, 95)),
                  split=ds.hash, environment=environment(device))
    text = f"""数据 {ds.cfg.get('dataset', 'synthetic' if ds.cfg.get('synthetic') else 'manifest')}，仅用训练划分。单帧 {result['token']}，无重复的固定分层查询 {unique} 个。第 {resumed} 步保存后恢复模型、AdamW、混合精度、采样器和随机数状态，训练至第 {len(one)} 步。

{table(["项目", "结果", "条件"], [
    ["单帧准确率", f"{result['accuracy']:.2%}", "≥95%"],
    ["各类召回率", " / ".join(f"{n:.2%}" for n in result['recall']), "全部非零"],
    ["16 帧损失", f"{loss1:.5f} → {loss2:.5f}", "首尾各 16 次更新均值"],
    ["16 帧降幅", f"{drop:.2%}", "≥50%"],
    ["Stage 1 吞吐量", f"{result['it_s']:.2f} 步/秒", "batch 1，预热 20 步，实测 100 步"],
    ["训练步 P50 / P95", f"{result['p50_ms']:.2f} / {result['p95_ms']:.2f} ms", "含缓存读取、采样和更新"],
    ["峰值显存", f"{peak:.1f} MiB", "PyTorch allocated"]])}

仅用于检查梯度、恢复与单卡连通性。独立验证见 G4 至 G6。"""
    report(root, "G3", "单卡过拟合、续训与资源", "通过" if ok else "未通过", text, result)
    if not ok:
        raise RuntimeError("G3 diagnostics failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    run(args.root, args.device)
