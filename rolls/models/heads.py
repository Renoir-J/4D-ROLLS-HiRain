"""One occupancy logit and three class logits conditional on occupancy."""
import torch
from torch import nn


def probabilities(logits):
    logits = logits.float()
    occupied = logits[..., :1].sigmoid()
    return torch.cat((1 - occupied, occupied * logits[..., 1:].softmax(-1)), -1)


class Heads(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.geometry = nn.Linear(channels, 1)
        self.semantic = nn.Linear(channels, 3)

    def forward(self, h):
        return torch.cat((self.geometry(h), self.semantic(h)), -1)
