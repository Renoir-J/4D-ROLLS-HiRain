import torch
from torch import nn
from torch.nn import functional as F

AXES = ((0, 1), (0, 2), (1, 2))


def sample(plane, coords, axes):
    # grid_sample expects width first; arrays are [batch,channels,axis0,axis1].
    a, b = axes
    uv = torch.stack((coords[..., b], coords[..., a]), dim=-1)
    return F.grid_sample(plane.float(), uv[:, None].float(), mode="bilinear",
                         padding_mode="border", align_corners=False).squeeze(2).transpose(1, 2)


class Query(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(3))
        self.mlp = nn.Sequential(nn.Linear(c+3, 2*c), nn.SiLU(), nn.Linear(2*c, c), nn.SiLU())

    def forward(self, planes, normalized):
        weights = self.weight.softmax(0).unbind()
        fused = sum(w * sample(plane, normalized, axes) for w, plane, axes in zip(weights, planes, AXES))
        return self.mlp(torch.cat((fused, normalized.float()), -1))
