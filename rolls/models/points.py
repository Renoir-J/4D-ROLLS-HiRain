import torch
from torch import nn


class Points(nn.Module):
    def __init__(self, channels, extra):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(6 + extra, channels), nn.SiLU(),
                                 nn.Linear(channels, channels), nn.Softplus())

    def forward(self, points, mask, lower, shape, size):
        fractional = (points[..., :3].float() - lower) / size
        cells = fractional.floor()
        features = torch.cat((2*fractional/shape - 1, fractional - cells - .5, points[..., 3:]), -1)
        valid = mask & ((cells >= 0) & (cells < shape)).all(-1)
        embedding = self.mlp(features)
        return embedding.masked_fill(~valid[..., None], 0), cells.long().masked_fill(~valid[..., None], 0)


def pool(features, ijk, axes, shape):
    # max over points within voxels and then across a column equals one scatter maximum.
    a, b = axes
    idx = ijk[..., a]*shape[b] + ijk[..., b]
    batch, _, channels = features.shape
    plane = features.new_zeros(batch, shape[a]*shape[b], channels)
    plane.scatter_reduce_(1, idx[..., None].expand_as(features), features, reduce="amax")
    return plane.view(batch, shape[a], shape[b], channels).permute(0, 3, 1, 2)
