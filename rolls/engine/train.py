"""Single-device AdamW with deterministic frame sampling and resumable updates."""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from rolls.common import digest, environment, file_hash, write
from rolls.data.hirain import batch_points
from rolls.data.prepared import Prepared
from rolls.engine import checkpoint
from rolls.engine.losses import mean_valid, terms
from rolls.engine.sampling import batch
from rolls.models.heads import probabilities
from rolls.models.tpv import TPV
from rolls.supervision.teacher import fingerprint, freeze, soft_targets

MODES = dict(stage1="binary", stage2="binary", teacher="binary", binary="binary", direct="direct",
             conditional="conditional", probe="conditional", joint="conditional")


def amp(device, enabled):
    return torch.autocast(device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_network(path, device):
    state = checkpoint.load(path)
    model = TPV(state["config"], state["mode"], state["stage"] == "teacher")
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


@torch.no_grad()
def dev_loss(model, ds, device, enabled):
    """Development negative log likelihood on all observed voxels, no class oversampling."""
    model.eval()
    total = 0.
    count = 0
    for row in ds.splits["dev"]:
        f = ds.training(row["id"])
        if not len(f["labels"]):
            continue
        ids = torch.from_numpy(f["linear"].astype(np.int64)).to(device)
        y = torch.from_numpy(f["labels"].astype(np.int64)).to(device)[None]
        with amp(device, enabled):
            planes = model.encode(*batch_points([f["radar"]], device))
            x = torch.cat([model.decode(planes, ds.grid.centres(chunk)[None]) for chunk in ids.split(ds.cfg["chunk"])], 1)
            p = probabilities(x, model.mode)
            g = 1-p[..., 0]
            if model.mode == "binary":
                v = torch.where(y > 0, g, 1-g)
            else:
                v = p.gather(-1, y.clamp_max(3)[..., None]).squeeze(-1)
                v = torch.where(y == 4, p[..., 1]+p[..., 3], torch.where(y == 5, g, v))
            total -= float(v.clamp_min(1e-8).log().sum())
            count += y.numel()
    model.train()
    return total / count if count else None


def forward_loss(model, teacher, data, stage):
    inputs, xyz, y, aux = data
    if stage == "stage2":
        q = torch.cat((xyz, aux["map_xyz"]), 1)
        all_logits, heights = model(*inputs, q)
        soft = soft_targets(teacher, *aux["lidar"], q)
        logits = all_logits[:, :y.shape[1]]
        mask = torch.cat([y != 255, aux["map_labels"] != 255], 1)
        # Soft supervision on both the observed map and continuous queries.
        kd = mean_valid(torch.nn.functional.binary_cross_entropy_with_logits(
            all_logits[..., 0].float(), soft.float(), reduction="none"), mask)
    else:
        logits, heights = model(*inputs, xyz)
    args = (heights, aux["height"], aux["hmask"]) if "height" in aux else ()
    losses = terms(logits, y, model.mode, *args)
    if stage == "stage2":
        losses["distill"] = kd
    return losses, logits.detach(), y


def train(ds, stage, device, *, output=None, initial=None, teacher_file=None, resume=False,
          steps=None, stop=None, lr=None, batch_size=None, accumulate=None, overfit=None,
          save_every=None, validate=True, timing=False):
    cfg = ds.cfg
    spec = cfg["schedule"][stage]
    mode = MODES[stage]
    root = Path(output or ds.root / stage)
    root.mkdir(exist_ok=True, parents=True)
    rows = ds.splits["train"][:overfit]
    if stage in ("teacher", "stage1", "stage2") and not any(r["pairs"]["accepted"] for r in rows):
        raise ValueError("No ray pairs. Use explicit direct geometry supervision if available")
    if stage in ("teacher", "stage2") and not all(r["lidar"] for r in rows):
        raise ValueError("Teacher requires aligned nonempty training LiDAR scans")
    if stage not in ("teacher", "stage1", "stage2") and not any(sum(r["counts"]) for r in rows):
        raise ValueError("No voxel supervision")
    if mode != "binary" and not any(sum(r["counts"][1:5]) for r in rows):
        raise ValueError("Geometry-only targets cannot train semantic heads")
    bs = batch_size or spec.get("batch", cfg["batch"])
    acc = accumulate or spec.get("accumulate", cfg["accumulate"])
    total = steps or spec.get("steps") or math.ceil(len(rows)*spec["epochs"]/(bs*acc))
    interval = save_every or (max(1, total // 4) if overfit else max(
        1, math.ceil(len(rows)/(bs*acc)) if "epochs" in spec else total//4))
    actual_lr = lr or spec["lr"]
    device = torch.device(device)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model = TPV(cfg, mode, stage == "teacher").to(device)
    if stage in ("probe", "joint", "stage2") and not initial:
        raise ValueError("Pretrained checkpoint required")
    if initial:
        state = checkpoint.load(initial)
        if state["split_hash"] != ds.hash or state["stage"] == "teacher":
            raise ValueError("Invalid or incompatible radar checkpoint")
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        if unexpected or any(not k.startswith("head.semantic.") for k in missing):
            raise ValueError((missing, unexpected))
    if stage == "probe":
        model.requires_grad_(False)
        model.head.semantic.requires_grad_(True)
    teacher, teacher_sha = None, None
    if stage == "stage2":
        teacher = TPV(cfg, "binary", True).to(device)
        teacher_sha = freeze(teacher, checkpoint.load(teacher_file), ds.hash)
    enabled = cfg["amp"] and device.type == "cuda"
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=actual_lr,
                            weight_decay=cfg["weight_decay"], fused=device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=enabled, init_scale=1024.)
    setup = dict(stage=stage, mode=mode, split_hash=ds.hash, frames=len(rows), steps=total, lr=actual_lr,
                 batch=bs, accumulation=acc, amp=enabled, initial=file_hash(initial) if initial else None,
                 teacher=teacher_sha, overfit=overfit, split="train", queries=cfg["queries"], pairs=cfg["pairs"],
                 sampling="fixed stratified" if overfit else "half uniform + half equal nonempty strata",
                 seed=cfg["seed"], validation=validate)
    run_hash = digest(setup)
    start, best = 0, float("inf")
    last = root / "last.pt"
    if resume:
        start, best = checkpoint.restore(checkpoint.load(last), model, opt, scaler, rng, run_hash)
    elif last.exists():
        raise FileExistsError(f"{last} exists. Pass --resume or choose a new output")
    write(root / "settings.json", dict(**setup, config=cfg, environment=environment(device)))
    log_file = root / "steps.jsonl"
    history = []
    if start:
        history = [json.loads(s) for s in log_file.read_text().splitlines() if s.strip() and json.loads(s)["step"] <= start]
    if len(history) != start:
        raise RuntimeError("Log and checkpoint disagree")
    write(log_file, "".join(json.dumps(h) + "\n" for h in history))
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    epoch_n = len(rows)
    order = {}
    step = start
    retries = 0
    with log_file.open("a", encoding="utf8") as log:
        while step < min(total, stop or total):
            step += 1
            sampler_before = copy.deepcopy(rng.bit_generator.state)
            if timing and step == 21 and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            sums = {}
            hist = torch.zeros(6, dtype=torch.long, device=device)
            for micro in range(acc):
                indices = []
                for j in range(bs):
                    epoch, pos = divmod(((step-1)*acc+micro)*bs+j, epoch_n)
                    if epoch not in order:
                        order = {epoch: np.random.default_rng(cfg["seed"]+epoch).permutation(epoch_n)}
                    indices.append(order[epoch][pos])
                selected = [rows[i] for i in indices]
                data = batch(ds, selected, stage, rng, device, fixed=bool(overfit))
                with amp(device, enabled):
                    losses, logits, y = forward_loss(model, teacher, data, stage)
                    loss = sum(v * cfg["loss"][k] for k, v in losses.items())/acc
                scaler.scale(loss).backward()
                for k, v in losses.items():
                    sums[k] = sums.get(k, 0.) + v.detach()/acc
                hist.scatter_add_(0, y.flatten().clamp_max(5), (y != 255).long().flatten())
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=not enabled)
            if not torch.isfinite(norm).item():
                # Reuse exactly the same samples and do not count a failed update.
                retries += 1
                if not enabled or retries > 8:
                    raise FloatingPointError(f"Repeated nonfinite gradients at update {step}")
                scaler.update(new_scale=scaler.get_scale()/2)
                rng.bit_generator.state = sampler_before
                step -= 1
                continue
            scaler.step(opt)
            scaler.update()
            sync(device)
            elapsed = time.perf_counter()-t0
            vals = {k: float(v) for k, v in sums.items()}
            row = dict(step=step, loss=sum(cfg["loss"][k]*v for k, v in vals.items()), components=vals,
                       samples=hist.tolist(), grad_norm=float(norm), seconds=elapsed, overflow_retries=retries,
                       peak_mib=torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else None)
            if overfit:
                yhat = probabilities(logits, mode).argmax(-1)
                row["accuracy"] = float((yhat == y).float().mean())
            retries = 0
            history.append(row)
            check = step % interval == 0 or step in (total, stop)
            if check:
                dev = dev_loss(model, ds, device, enabled) if validate and stage != "teacher" and not overfit else None
                row["dev_nll"] = dev
                score = dev if dev is not None else float(np.mean([h["loss"] for h in history[-min(interval, 40):]]))
                improve = score < best
                best = min(best, score)
            save_now = check or step % 500 == 0
            if save_now:
                if teacher is not None and fingerprint(teacher) != teacher_sha:
                    raise RuntimeError("Teacher changed")
                state = dict(model=model.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                             torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None,
                             sampler=rng.bit_generator.state, step=step, best=best, run_hash=run_hash, split_hash=ds.hash,
                             config=cfg, stage=stage, mode=mode, training_split="train", teacher_sha=teacher_sha)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if save_now:
                checkpoint.save(last, state)
                if check and improve:
                    checkpoint.save(root / "best.pt", state)
            if check or step == 1 or step % 100 == 0:
                print(stage, step, "/", total, "loss", round(row["loss"], 5), "time", round(elapsed, 3),
                      "acc", row.get("accuracy"), "dev", row.get("dev_nll"), flush=True)
    write(root / "summary.json", dict(completed=len(history), planned=total, best=best,
          teacher_frozen=teacher_sha is not None and fingerprint(teacher) == teacher_sha,
          resumed=start, checkpoint=file_hash(last), sha=fingerprint(model)))
    return model, history


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=MODES)
    p.add_argument("--device", default="cuda")
    for name in ("initial", "teacher_file", "output"):
        p.add_argument("--" + name.replace("_", "-"), type=Path)
    for name in ("steps", "stop", "batch_size", "accumulate", "save_every", "overfit"):
        p.add_argument("--" + name.replace("_", "-"), type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--resume", action="store_true")
    kw = vars(p.parse_args())
    train(Prepared(kw.pop("root")), **kw)
