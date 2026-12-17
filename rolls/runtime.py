"""Deployment-only model loading. No trainer or teacher dependency."""
import torch

from rolls.engine.checkpoint import load
from rolls.models.tpv import TPV


def amp(device, enabled):
    return torch.autocast(device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


def load_network(path, device):
    state = load(path)
    if state["stage"] == "teacher":
        raise ValueError("LiDAR teacher is not a deployable radar model")
    model = TPV(state["config"], state["mode"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state
