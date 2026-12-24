"""Conditional supervision at the output, in production label order."""
import torch
from torch.nn import functional as F

from rolls.supervision.labels import IGNORE


def mean_valid(values, mask):
    return torch.where(mask, values, 0.).sum() / mask.sum().clamp_min(1)


def terms(logits, labels):
    if logits.shape != (*labels.shape, 4):
        raise ValueError("Expected four logits per target")
    y = labels.long()
    valid = y != IGNORE
    occupied = valid & (y != 0)
    x = logits.float()
    geom = F.binary_cross_entropy_with_logits(x[..., 0], occupied.float(), reduction="none")
    # Give ignored targets a valid placeholder before CE. They have zero weight.
    classes = torch.where(occupied, y - 1, 0)
    semantic = F.cross_entropy(x[..., 1:].reshape(-1, 3), classes.flatten(),
                               reduction="none").reshape_as(y)
    return {"geometry": mean_valid(geom, valid), "semantic": mean_valid(semantic, occupied)}


def geometry_terms(outputs, labels, height, hmask):
    logits, before, after = (x.float() for x in outputs)
    valid = labels != IGNORE
    bce = F.binary_cross_entropy_with_logits(logits, (labels == 1).float(), reduction="none")
    return dict(geometry=mean_valid(bce, valid),
                height_pre=mean_valid((before - height).square(), hmask),
                height_post=mean_valid((after - height).square(), hmask))
