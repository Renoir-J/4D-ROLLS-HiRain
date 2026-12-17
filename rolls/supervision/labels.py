"""Internal supervision codes 4 and 5 never appear as predicted classes."""
import numpy as np

FREE, OBS, FG, GROUND, BG, OCC, IGNORE = 0, 1, 2, 3, 4, 5, 255
CODES = dict(free=FREE, obstacle=OBS, foreground=FG, ground=GROUND,
             bg_only=BG, occupied=OCC, ignore=IGNORE)


def remap(raw, mapping):
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("GT must be integer raw IDs")
    if mapping.get("255", "ignore") != "ignore":
        raise ValueError("255 is always unknown")
    out = np.full(raw.shape, IGNORE, np.uint8)
    for k in np.unique(raw):
        if k != IGNORE:
            if str(k) not in mapping:
                raise ValueError(f"Unmapped raw ID {k}. Audit the original vocabulary first")
            out[raw == k] = CODES[mapping[str(k)]]
    return out


def ground_votes(target, xyz, votes, grid, threshold=.9):
    """Split only coarse BG with validated non-foreground point votes.

    votes columns are ground bit, confidence, foreground bit. Keep disagreement
    as coarse evidence. Never fill unknown voxels or replace fine labels.
    """
    if votes.shape != (len(xyz), 3) or not np.isfinite(votes).all():
        raise ValueError("Need one finite [ground,confidence,foreground] per aligned LiDAR point")
    if not np.isin(votes[:, [0, 2]], [0, 1]).all() or ((votes[:, 1] < 0) | (votes[:, 1] > 1)).any():
        raise ValueError("Invalid point votes")
    idx = grid.index(xyz)
    valid = grid.valid(idx) & (votes[:, 1] >= threshold)
    pos = tuple(idx[valid].T)
    score = np.zeros((2, *grid.shape), np.float32)
    flag = np.zeros(grid.shape, bool)
    np.logical_or.at(flag, pos, votes[valid, 2].astype(bool))
    np.maximum.at(score, (votes[valid, 0].astype(int), *pos), votes[valid, 1])
    conflict = (score > 0).all(axis=0) | flag
    confidence = score.max(axis=0)
    pseudo = (target == BG) & (confidence > 0) & ~conflict
    target[pseudo] = np.where(score[1][pseudo] > 0, GROUND, OBS)
    return dict(pseudo=pseudo, conflict=conflict, confidence=confidence, source="patchwork++")


def export_ids(pred):
    if not np.isin(pred, [0, 1, 2, 3, IGNORE]).all():
        raise ValueError("Invalid predicted ID")
    legacy = np.where(pred == GROUND, OBS, pred).astype(np.uint8)
    binary = np.where(legacy == IGNORE, IGNORE, legacy > 0).astype(np.uint8)
    return legacy, binary
