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
        raise ValueError("Resume requires the same split, settings, initial weights and stage")
    net.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    rng.bit_generator.state = state["sampler"]
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"], state["best"]
