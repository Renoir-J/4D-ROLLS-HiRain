import torch
from torch.nn import functional as F

from rolls.supervision.labels import BG, IGNORE, OCC


def mean_valid(loss, mask):
    return torch.where(mask, loss.float(), 0.).sum() / mask.sum().clamp_min(1)


def terms(logits, y, mode, heights=None, target_height=None, height_mask=None, soft=None):
    valid = y != IGNORE
    occ = (y > 0) & valid
    x = logits.float()
    result = {}
    if mode == "direct":
        logp = x.log_softmax(-1)
        known = -logp.gather(-1, y.clamp(0, 3)[..., None]).squeeze(-1)
        bg = -torch.logsumexp(logp[..., [1, 3]], -1)
        occupied = -torch.logsumexp(logp[..., 1:], -1)
        result["semantic"] = mean_valid(torch.where(y == OCC, occupied, torch.where(y == BG, bg, known)), valid)
        return result
    result["geometry"] = mean_valid(F.binary_cross_entropy_with_logits(
        x[..., 0], occ.float(), reduction="none"), valid)
    if mode == "conditional":
        logp = x[..., 1:].log_softmax(-1)
        known = -logp.gather(-1, (y.long()-1).clamp(0, 2)[..., None]).squeeze(-1)
        bg = -torch.logsumexp(logp[..., [0, 2]], -1)
        result["semantic"] = mean_valid(torch.where(y == BG, bg, known), occ & (y != OCC))
    if heights is not None:
        for name, pred in zip(("height_pre", "height_post"), heights):
            result[name] = mean_valid((pred.float()-target_height.float()).square(), height_mask)
    if soft is not None:
        result["distill"] = mean_valid(F.binary_cross_entropy_with_logits(
            x[..., 0], soft.detach().float(), reduction="none"), valid)
    return result
