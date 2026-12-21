import torch
from torch import nn

from rolls.data.transforms import Grid
from rolls.models.heads import Heads, probabilities
from rolls.models.planes import PlaneNet
from rolls.models.points import Points, pool
from rolls.models.query import AXES, Query


class TPV(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.grid = Grid(**cfg["grid"])
        self.register_buffer("lower", torch.tensor(self.grid.lower, dtype=torch.float32))
        self.register_buffer("shape", torch.tensor(self.grid.shape, dtype=torch.float32))
        c = cfg["channels"]
        self.points = Points(c, len(cfg["features"]))
        self.backbone = nn.ModuleList(PlaneNet(c) for _ in AXES)
        self.query = Query(c)
        self.head = Heads(c)

    def encode(self, points, mask):
        h, ijk = self.points(points, mask, self.lower, self.shape, self.grid.size)
        return [net(pool(h, ijk, axes, self.grid.shape)) for net, axes in zip(self.backbone, AXES)]

    def decode(self, planes, xyz):
        normalized = 2*(xyz.float()-self.lower)/(self.shape*self.grid.size) - 1
        return self.head(self.query(planes, normalized))

    def forward(self, points, mask, xyz):
        return self.decode(self.encode(points, mask), xyz)

    def predict(self, points, mask, chunk=32768):
        """Radar-only interface, B x 4 x X x Y x Z."""
        planes = self.encode(points, mask)
        parts = []
        for ids in torch.arange(self.grid.count, device=points.device).split(chunk):
            xyz = self.grid.centres(ids)[None].expand(len(points), -1, -1)
            parts.append(probabilities(self.decode(planes, xyz)))
        return torch.cat(parts, 1).transpose(1, 2).reshape(len(points), -1, *self.grid.shape)
