"""Training-only geometry head and two XY height predictions."""
from torch import nn

from rolls.models.tpv import RadarField


class GeometryTPV(RadarField):
    def __init__(self, cfg):
        super().__init__(cfg)
        c = cfg["channels"]
        self.head = nn.Linear(c, 1)
        self.height = nn.ModuleList(nn.Sequential(nn.Conv2d(c, 1, 1), nn.ReLU()) for _ in range(2))
        for layer in self.height:
            nn.init.constant_(layer[0].bias, 1.)

    def forward(self, points, mask, xyz):
        raw = self.project(points, mask)
        planes = self.refine(raw)
        before, after = (net(x).squeeze(1) for net, x in zip(self.height, (raw[0], planes[0])))
        return self.decode(planes, xyz).squeeze(-1), before, after
