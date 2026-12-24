"""Accumulate counts across the split first. Undefined ratios remain JSON null."""
import numpy as np

from rolls.supervision.labels import CLASSES, IGNORE


def counts(gt, pred, n):
    gt, pred = gt.ravel().astype(np.int64), pred.ravel().astype(np.int64)
    if gt.shape != pred.shape:
        raise ValueError("Prediction and GT must align")
    valid = gt != IGNORE
    a, b = gt[valid], pred[valid]
    if np.any((a < 0) | (a >= n) | (b < 0) | (b >= n)):
        raise ValueError("Class outside confusion matrix")
    return np.bincount(n*a+b, minlength=n*n).reshape(n, n)


def ratio(num, den):
    return float(num / den) if den else None


def summarize(cm):
    tp, gt, pred = np.diag(cm), cm.sum(1), cm.sum(0)
    iou = [ratio(t, a+b-t) for t, a, b in zip(tp, gt, pred)]
    active = [v for v in iou[1:] if v is not None]
    return dict(matrix=cm.tolist(), support=gt.tolist(), iou=iou, mean_classes=len(active),
                miou=float(np.mean(active)) if active else None,
                precision=[ratio(t, p) for t, p in zip(tp, pred)],
                recall=[ratio(t, a) for t, a in zip(tp, gt)],
                accuracy=ratio(tp.sum(), gt.sum()))


def windows(grid, regions=None):
    """Optional named XYZ index boxes, upper bounds exclusive."""
    out = {"full": np.s_[:, :, :]}
    for name, bounds in (regions or {}).items():
        if (name == "full" or len(bounds) != 3 or
                any(not (0 <= lo < hi <= n) for (lo, hi), n in zip(bounds, grid.shape))):
            raise ValueError(f"Invalid evaluation region: {name}")
        out[name] = tuple(slice(lo, hi) for lo, hi in bounds)
    return out


class Metrics:
    """Accumulate the same valid voxels for semantic and occupancy scores."""

    def __init__(self, grid, regions=None):
        self.shape = grid.shape
        self.slices = windows(grid, regions)
        self.cms = {key: np.zeros((4, 4), np.int64) for key in self.slices}

    def update(self, gt, prediction):
        if gt.shape != self.shape or prediction.shape != self.shape:
            raise ValueError("XYZ shape mismatch")
        for key, sl in self.slices.items():
            self.cms[key] += counts(gt[sl], prediction[sl], 4)

    def result(self):
        out = {}
        for key, cm in self.cms.items():
            occ = np.array([[cm[0, 0], cm[0, 1:].sum()], [cm[1:, 0].sum(), cm[1:, 1:].sum()]])
            out[key] = dict(classes=CLASSES, valid=int(cm.sum()), semantic=summarize(cm),
                            occupancy=summarize(occ))
        return out
