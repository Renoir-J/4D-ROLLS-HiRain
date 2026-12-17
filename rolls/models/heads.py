import torch
from torch import nn


def probabilities(logits, mode):
    """Return (...,2) for binary or (...,4) for joint class probabilities."""
    logits = logits.float()
    if mode == "direct":
        return logits.softmax(-1)
    g = logits[..., :1].sigmoid()
    if mode == "binary":
        return torch.cat((1-g, g), -1)
    return torch.cat((1-g, g * logits[..., 1:].softmax(-1)), -1)


class Heads(nn.Module):
    def __init__(self, channels, mode):
        super().__init__()
        if mode not in {"binary", "direct", "conditional"}:
            raise ValueError("Unknown decoder")
        self.mode = mode
        if mode == "direct":
            self.direct = nn.Linear(channels, 4)
        else:
            self.geometry = nn.Linear(channels, 1)
            if mode == "conditional":
                self.semantic = nn.Linear(channels, 3)

    def forward(self, h):
        if self.mode == "direct":
            return self.direct(h)
        geom = self.geometry(h)
        return geom if self.mode == "binary" else torch.cat((geom, self.semantic(h)), -1)
