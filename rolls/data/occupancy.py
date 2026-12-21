"""Join nuCraft occupancy to radar keyframes by sensor and sample identity."""
import numpy as np

from rolls.data.nuscenes import RADARS
from rolls.supervision.labels import FREE, IGNORE, validate_labels

CHANNELS = ("LIDAR_TOP", *RADARS)
LOS_BITS = {"lidar": 1, "radar": 62, "any": 63, "completion": 63}


def grid_config(size):
    if size not in (.2, .4):
        raise ValueError("nuCraft resolution must be 0.2 or 0.4 metres")
    return dict(lower=[0, -25.6, -1.8], shape=[256, 256, 28] if size == .2 else [128, 128, 14],
                size=size)


def masked_target(gt, los, visibility, *, allowed=63):
    """Unknown is never supervised. Completion keeps hidden solids but no unseen free."""
    gt = validate_labels(gt)
    if los.shape != gt.shape or los.dtype != np.uint8 or np.any(los > 63):
        raise ValueError("Expected six LOS bits per voxel")
    seen = (los & (LOS_BITS[visibility] & allowed)) != 0
    if visibility == "completion":
        seen |= (gt != FREE) & (gt != IGNORE)
    return np.where(seen, gt, IGNORE).astype(np.uint8)


def read_target(path, row, grid, visibility):
    expected = grid_config(grid.size)
    if tuple(expected["shape"]) != grid.shape or tuple(expected["lower"]) != grid.lower:
        raise ValueError("Wrong nuCraft grid")
    tag = "02" if grid.size == .2 else "04"
    with np.load(path, allow_pickle=False) as a:
        if (a["lidar"].item() != row["sensors"]["LIDAR_TOP"]["token"]
                or a["sample"].item() != row["id"] or a["scene"].item() != row["scene"]):
            raise ValueError("GT and radar identities differ")
        sensors = [row["sensors"][name] for name in CHANNELS]
        if (a["channels"].tolist() != list(CHANNELS)
                or a["sensor_tokens"].tolist() != [s["token"] for s in sensors]
                or a["sensor_ts_us"].tolist() != [s["ts_us"] for s in sensors]
                or not np.allclose(a["to_ego"], [s["to_ref"] for s in sensors], atol=1e-6, rtol=0)):
            raise ValueError("LOS sensor order, pose or timestamp mismatch")
        gt, los = a["gt"+tag], a["los"+tag]
        if (gt.shape != grid.shape or not np.allclose(a["lower"], grid.lower)
                or not np.allclose(a["step"], [.2, .4])):
            raise ValueError("GT dimensions or coordinates differ")
        allowed = 63
        if "origin_valid" in a:
            valid = a["origin_valid"]
            if valid.shape != (6,) or valid.dtype != bool:
                raise ValueError("Expected six origin flags")
            allowed = sum(1 << i for i, ok in enumerate(valid) if ok)
        return masked_target(gt, los, visibility, allowed=allowed)
