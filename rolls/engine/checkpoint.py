import os
from pathlib import Path

import torch


def save(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def restore(state, net, optimizer, scaler, rng, run_hash):
    if state["run_hash"] != run_hash:
        raise ValueError("Resume requires the same stage, dataset and settings")
    net.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    rng.bit_generator.state = state["sampler"]
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None and next(net.parameters()).is_cuda:
        torch.cuda.set_rng_state(state["cuda_rng"], next(net.parameters()).device)
    return state["epoch"], state["best"]


def init_backbone(model, path):
    """Warm start only the three PlaneNets. Never restore grid, heads, RNG or optimizer."""
    from rolls.supervision.labels import GEOMETRY_SCHEMA

    state = load(path)
    if state.get("schema") != GEOMETRY_SCHEMA or state.get("stage") != "stage1":
        raise ValueError("Expected a Stage 1 geometry checkpoint")
    prefix = "backbone."
    weights = {k.removeprefix(prefix): v for k, v in state["model"].items() if k.startswith(prefix)}
    expected = model.backbone.state_dict()
    if weights.keys() != expected.keys():
        raise ValueError("Backbone checkpoint keys do not match")
    for k, v in weights.items():
        if v.shape != expected[k].shape or not torch.isfinite(v).all():
            raise ValueError(f"Incompatible backbone tensor {k}. Check channels and checkpoint integrity")
    model.backbone.load_state_dict(weights, strict=True)
