"""Shared contract for offline targets, model predictions and evaluation."""
import numpy as np

FREE, GROUND, OBS, FG, IGNORE = 0, 1, 2, 3, 255
CLASSES = ("free", "ground", "obstacle", "foreground")
GEOMETRY_SCHEMA = "radar-surface-height-v1"
SCHEMA = "radar-conditional-occ-v1"


def validate_labels(raw):
    if not np.issubdtype(raw.dtype, np.integer) or not np.isin(raw, [0, 1, 2, 3, IGNORE]).all():
        raise ValueError("Expected production labels 0,1,2,3,255")
    return raw.astype(np.uint8, copy=False)


def remap(raw, mapping):
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("Expected integer class IDs")
    codes = {name: i for i, name in enumerate(CLASSES)}
    codes["ignore"] = IGNORE
    if mapping.get("255", "ignore") != "ignore":
        raise ValueError("255 is reserved for ignore")
    out = np.full(raw.shape, IGNORE, np.uint8)
    for value in np.unique(raw):
        if value != IGNORE:
            name = mapping.get(str(value))
            if name not in codes:
                raise ValueError(f"Unmapped class {value}")
            out[raw == value] = codes[name]
    return out
