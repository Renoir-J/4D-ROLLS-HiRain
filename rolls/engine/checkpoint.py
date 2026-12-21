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
        raise ValueError("Resume requires the same conditional dataset and settings")
    net.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    rng.bit_generator.state = state["sampler"]
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None and next(net.parameters()).is_cuda:
        torch.cuda.set_rng_state(state["cuda_rng"], next(net.parameters()).device)
    return state["epoch"], state["best"]
