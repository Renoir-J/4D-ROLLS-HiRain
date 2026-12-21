"""One end-to-end radar model, supervised at offline OCC query locations."""
import math
from pathlib import Path

import numpy as np
import torch

from rolls.common import digest, write
from rolls.engine import checkpoint
from rolls.engine.losses import terms
from rolls.engine.sampling import batch
from rolls.models.tpv import TPV
from rolls.runtime import amp
from rolls.supervision.labels import CLASSES, SCHEMA


def forward_loss(model, data):
    points, mask, xyz, labels = data
    return terms(model(points, mask, xyz), labels)


def train(ds, device, *, output=None, resume=False):
    from rolls.eval.validate import evaluate

    cfg = ds.cfg
    rows = [row for row in ds.splits["train"] if sum(row["counts"])]
    if not rows or not any(sum(row["counts"][1:]) for row in rows):
        raise ValueError("Need valid occupied training voxels")
    root = Path(output or ds.root/"conditional")
    root.mkdir(exist_ok=True, parents=True)
    last = root/"last.pt"
    if not resume and (last.exists() or (root/"best.pt").exists()):
        raise FileExistsError("Use --resume or a new output directory")
    device = torch.device(device)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model = TPV(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    enabled = cfg["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=enabled)
    run_hash = digest([SCHEMA, ds.hash, cfg])
    start, best = 0, float("-inf")
    if resume:
        start, best = checkpoint.restore(checkpoint.load(last), model, opt, scaler, rng, run_hash)
    write(root/"settings.json", dict(schema=SCHEMA, classes=CLASSES, config=cfg, split_hash=ds.hash))
    micro = cfg["batch"]
    effective = micro * cfg["accumulate"]
    for epoch in range(start, cfg["epochs"]):
        model.train()
        order = rng.permutation(len(rows))
        total = 0.
        for pos in range(0, len(order), effective):
            group = order[pos:pos+effective]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(group), micro):
                selection = [rows[i] for i in group[j:j+micro]]
                data = batch(ds, selection, rng, device)
                with amp(device, enabled):
                    losses = forward_loss(model, data)
                    loss = (losses["geometry"] + losses["semantic"]) * (len(selection)/len(group))
                scaler.scale(loss).backward()
                total += loss.detach().float().item() * len(group)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=not enabled)
            scaler.step(opt)
            scaler.update()
        average = total / len(rows)
        if not math.isfinite(average):
            raise FloatingPointError("Non-finite occupancy loss")
        dev = evaluate(model, ds, device, "dev") if ds.splits["dev"] else None
        score = dev["full"]["semantic"]["miou"] if dev else -average
        if score is None:
            raise ValueError("No occupied classes for development selection")
        improved = score > best
        best = max(best, score)
        state = dict(schema=SCHEMA, classes=CLASSES, config=cfg, model=model.state_dict(),
                     run_hash=run_hash, split_hash=ds.hash, epoch=epoch+1, best=best)
        if improved:
            checkpoint.save(root/"best.pt", state)
        checkpoint.save(last, dict(**state, optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                                   sampler=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                                   cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
        write(root/f"epoch-{epoch+1:03d}.json", dict(epoch=epoch+1, loss=average, dev=dev, best=best))
        print(f"Epoch {epoch+1}/{cfg['epochs']} loss={average:.6f} selection={score:.6f}", flush=True)
