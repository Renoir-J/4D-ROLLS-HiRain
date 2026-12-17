import torch
from torch import nn

from rolls.data.transforms import Grid
from rolls.models.heads import Heads, probabilities
from rolls.models.planes import PlaneNet
from rolls.models.points import Points, pool
from rolls.models.query import AXES, Query


class TPV(nn.Module):
    def __init__(self, cfg, mode="binary", lidar=False):
        super().__init__()
        self.grid, self.mode = Grid(**cfg["grid"]), mode
        self.register_buffer("lower", torch.tensor(self.grid.lower, dtype=torch.float32))
        self.register_buffer("shape", torch.tensor(self.grid.shape, dtype=torch.float32))
        c = cfg["channels"]
        self.points = Points(c, 0 if lidar else len(cfg["features"]))
        self.backbone = nn.ModuleList(PlaneNet(c) for _ in AXES)
        self.query = Query(c)
        self.head = Heads(c, mode)
        self.height = nn.ModuleList(nn.Sequential(nn.Conv2d(c, 1, 1), nn.ReLU()) for _ in range(2))
        for layer in self.height:
            nn.init.constant_(layer[0].bias, 1.)

    def encode(self, points, mask, heights=False):
        h, ijk = self.points(points, mask, self.lower, self.shape, self.grid.size)
        raw = [pool(h, ijk, axes, self.grid.shape) for axes in AXES]
        planes = [net(x) for net, x in zip(self.backbone, raw)]
        if heights:
            return planes, [net(x).squeeze(1) for net, x in zip(self.height, (raw[0], planes[0]))]
        return planes

    def decode(self, planes, xyz):
        normalized = 2*(xyz.float()-self.lower)/(self.shape*self.grid.size) - 1
        return self.head(self.query(planes, normalized))

    def forward(self, points, mask, xyz):
        planes, heights = self.encode(points, mask, True)
        return self.decode(planes, xyz), heights

    def predict(self, points, mask, chunk=32768):
        """Radar-only interface, B x (2 or 4) x X x Y x Z."""
        planes = self.encode(points, mask)
        parts = []
        for ids in torch.arange(self.grid.count, device=points.device).split(chunk):
            xyz = self.grid.centres(ids)[None].expand(len(points), -1, -1)
            parts.append(probabilities(self.decode(planes, xyz), self.mode))
        return torch.cat(parts, 1).transpose(1, 2).reshape(len(points), -1, *self.grid.shape)
