from dataclasses import dataclass
from math import prod

import numpy as np
import torch


@dataclass(frozen=True)
class Grid:
    lower: tuple
    shape: tuple
    size: float

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(self.shape))
        object.__setattr__(self, "lower", tuple(self.lower))
        if (len(self.shape) != 3 or len(self.lower) != 3
                or any(not isinstance(n, (int, np.integer)) or n <= 0 for n in self.shape)
                or not np.isfinite(self.lower).all() or not np.isfinite(self.size) or self.size <= 0):
            raise ValueError("Invalid XYZ grid")

    @property
    def count(self):
        return prod(self.shape)

    def xyz(self, index):
        return np.asarray(self.lower) + (np.asarray(index) + .5) * self.size

    def index(self, xyz):
        return np.floor((np.asarray(xyz, dtype=np.float64) - self.lower) / self.size).astype(np.int64)

    def valid(self, idx):
        return ((idx >= 0) & (idx < self.shape)).all(axis=-1)

    def centres(self, linear):
        _, y, z = self.shape
        ijk = torch.stack((linear // (y*z), (linear // z) % y, linear % z), -1)
        return (ijk.float() + .5) * self.size + ijk.new_tensor(self.lower, dtype=torch.float32)


def transform(matrix):
    t = np.asarray(matrix, dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-4)):
        raise ValueError("Expected a rigid transform in SE(3)")
    return t


def aligned(record, sensor):
    # Sensor -> ego at acquisition -> world -> ego at reference time.
    t = transform(record[sensor + "_to_ego"])
    if "world_from_ref" in record:
        t = np.linalg.solve(transform(record["world_from_ref"]),
                            transform(record["world_from_" + sensor])) @ t
    elif record[sensor + "_ns"] != record["ref_ns"]:
        raise ValueError("Asynchronous scans require poses, or prealign them to ref_ns")
    return t


def apply(xyz, matrix):
    return (xyz @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32)


def rae(r, az, el, unit):
    if unit == "deg":
        az, el = np.deg2rad(az), np.deg2rad(el)
    elif unit != "rad":
        raise ValueError("Explicit deg/rad required")
    return np.column_stack([r*np.cos(el)*np.cos(az), r*np.cos(el)*np.sin(az), r*np.sin(el)])
