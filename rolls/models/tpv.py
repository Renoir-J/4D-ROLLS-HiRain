import torch
from torch import nn

from rolls.data.transforms import Grid
from rolls.models.heads import Heads, probabilities
from rolls.models.planes import PlaneNet
from rolls.models.points import Points, pool
from rolls.models.query import AXES, Query


class RadarField(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.grid = Grid(**cfg["grid"])
        self.register_buffer("lower", torch.tensor(self.grid.lower, dtype=torch.float32))
        self.register_buffer("shape", torch.tensor(self.grid.shape, dtype=torch.float32))
        c = cfg["channels"]
        self.points = Points(c, len(cfg["features"]))
        self.backbone = nn.ModuleList(PlaneNet(c) for _ in AXES)
        self.query = Query(c)

    def project(self, points, mask):
        h, ijk = self.points(points, mask, self.lower, self.shape, self.grid.size)
        return [pool(h, ijk, axes, self.grid.shape) for axes in AXES]

    def refine(self, raw):
        return [net(x) for net, x in zip(self.backbone, raw)]

    def encode(self, points, mask):
        return self.refine(self.project(points, mask))

    def decode(self, planes, xyz):
        normalized = 2*(xyz.float()-self.lower)/(self.shape*self.grid.size) - 1
        return self.head(self.query(planes, normalized))


class TPV(RadarField):
    """Conditional occupancy. Keep the existing inference state dict unchanged."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.head = Heads(cfg["channels"])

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
