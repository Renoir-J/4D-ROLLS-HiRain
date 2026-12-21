"""Shared inference runtime for radar-only conditional occupancy."""
import torch

from rolls.engine.checkpoint import load
from rolls.models.tpv import TPV
from rolls.supervision.labels import CLASSES, SCHEMA


def amp(device, enabled):
    return torch.autocast(device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_network(path, device):
    state = load(path)
    if state.get("schema") != SCHEMA or tuple(state.get("classes", ())) != CLASSES:
        raise ValueError("Incompatible model or class order")
    model = TPV(state["config"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), state
