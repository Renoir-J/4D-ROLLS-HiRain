import torch
from torch import nn
from torch.nn import functional as F


def block(ci, co, stride=1):
    return nn.Sequential(nn.Conv2d(ci, co, 3, stride, 1, bias=False), nn.GroupNorm(4, co), nn.SiLU())


class PlaneNet(nn.Module):
    """Preserve exact input sizes for both odd and even vertical extents."""
    def __init__(self, c):
        super().__init__()
        self.local = block(c, c)
        self.down = block(c, 2*c, 2)
        self.context = nn.Sequential(block(2*c, 2*c, 2), block(2*c, 2*c))
        self.middle = block(4*c, c)
        self.out = block(2*c, c)

    @staticmethod
    def concat(a, b):
        return torch.cat((a, F.interpolate(b, size=a.shape[-2:], mode="bilinear", align_corners=False)), 1)

    def forward(self, plane):
        x = self.local(plane)
        mid = self.down(x)
        y = self.middle(self.concat(mid, self.context(mid)))
        return self.out(self.concat(x, y))
