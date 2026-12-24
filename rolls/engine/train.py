"""Geometry pretraining and conditional GT fine-tuning with separate run states."""
import math
from pathlib import Path

import numpy as np
import torch

from rolls.common import digest, file_hash, write
from rolls.engine import checkpoint
from rolls.engine.losses import geometry_terms, terms
from rolls.engine.sampling import batch
from rolls.models.geometry import GeometryTPV
from rolls.models.tpv import TPV
from rolls.runtime import amp
from rolls.supervision.labels import CLASSES


def forward_loss(model, data):
    points, mask, xyz, labels, *height = data
    outputs = model(points, mask, xyz)
    if height:
        return geometry_terms(outputs, labels, *height)
    return terms(outputs, labels)


def objective(losses, cfg):
    if "semantic" in losses:
        return losses["geometry"] + losses["semantic"]
    return (losses["geometry"] + cfg["height_pre"] * losses["height_pre"]
            + cfg["height_post"] * losses["height_post"])


def usable_pairs(rows):
    return [r for r in rows if r["pairs"] and r["radar"]]


@torch.inference_mode()
def geometry_dev(model, ds, device):
    model.eval()
    rng = np.random.default_rng(ds.cfg["seed"])
    rows = usable_pairs(ds.splits["dev"])
    if not rows:
        raise ValueError("No usable development surface pairs")
    total = 0.
    for row in rows:
        data = batch(ds, [row], rng, device)
        total += objective(forward_loss(model, data), ds.cfg).item()
    return {"loss": total / len(rows), "frames": len(rows)}


def train(ds, device, *, output=None, resume=False, init_backbone=None):
    from rolls.eval.validate import evaluate

    cfg = ds.cfg
    if init_backbone is not None and (resume or ds.pretrain):
        raise ValueError("Backbone initialization is only for a new Stage 2 run")
    if ds.pretrain:
        rows = usable_pairs(ds.splits["train"])
        if not rows:
            raise ValueError("Need training frames with radar and surface pairs")
    else:
        rows = [row for row in ds.splits["train"] if sum(row["counts"])]
        if not rows or not any(sum(row["counts"][1:]) for row in rows):
            raise ValueError("Need valid occupied training voxels")
    root = Path(output or ds.root/("stage1" if ds.pretrain else "conditional"))
    root.mkdir(exist_ok=True, parents=True)
    last = root/"last.pt"
    if not resume and (last.exists() or (root/"best.pt").exists()):
        raise FileExistsError("Use --resume or a new output directory")
    device = torch.device(device)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model = GeometryTPV(cfg) if ds.pretrain else TPV(cfg)
    source = None
    if init_backbone is not None:
        checkpoint.init_backbone(model, init_backbone)
        source = file_hash(init_backbone)
        print("Initialized backbone.* from Stage 1", source, flush=True)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    enabled = cfg["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=enabled)
    run_hash = digest([ds.schema, ds.hash, cfg])
    start, best = 0, float("-inf")
    if resume:
        previous = checkpoint.load(last)
        start, best = checkpoint.restore(previous, model, opt, scaler, rng, run_hash)
        source = previous.get("backbone_sha256")
        del previous
    settings = dict(stage=ds.stage, schema=ds.schema, config=cfg, split_hash=ds.hash,
                    run_hash=run_hash, backbone_sha256=source)
    if not ds.pretrain:
        settings["classes"] = CLASSES
    write(root/"settings.json", settings)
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
                    loss = objective(losses, cfg) * (len(selection)/len(group))
                scaler.scale(loss).backward()
                total += loss.detach().float().item() * len(group)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=not enabled)
            scaler.step(opt)
            scaler.update()
        average = total / len(rows)
        if not math.isfinite(average):
            raise FloatingPointError("Non-finite occupancy loss")
        dev, score = None, -average
        if ds.splits["dev"]:
            if ds.pretrain:
                dev = geometry_dev(model, ds, device)
                score = -dev["loss"]
            else:
                dev = evaluate(model, ds, device, "dev")
                score = dev["full"]["semantic"]["miou"]
        if score is None or not math.isfinite(score):
            raise ValueError("Invalid development score")
        improved = score > best
        best = max(best, score)
        state = dict(**settings, model=model.state_dict(), epoch=epoch+1, best=best)
        if improved:
            checkpoint.save(root/"best.pt", state)
        checkpoint.save(last, dict(**state, optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                                   sampler=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                                   cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
        write(root/f"epoch-{epoch+1:03d}.json", dict(epoch=epoch+1, loss=average, dev=dev, best=best))
        print(f"Epoch {epoch+1}/{cfg['epochs']} loss={average:.6f} selection={score:.6f}", flush=True)
