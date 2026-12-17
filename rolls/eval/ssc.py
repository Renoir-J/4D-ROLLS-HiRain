"""Accumulate counts across the split first. Undefined ratios remain JSON null."""
import numpy as np

from rolls.supervision.labels import BG, IGNORE, OCC, export_ids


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


def windows(grid):
    x, y, _ = grid.shape
    out = {"full": np.s_[:, :, :]}
    for width in (12.8, 25.6, 51.2):
        n = int(round(width/grid.size))
        if n <= x and n <= y:
            lo = (y-n)//2
            out[f"{width:g}"] = np.s_[:n, lo:lo+n, :]
    mid = int(round(25.6 / grid.size))
    if mid < x:
        out["near"] = np.s_[:mid, :, :]
        out["far"] = np.s_[mid:, :, :]
    return out


class Metrics:
    def __init__(self, grid, binary=False):
        self.slices, self.binary = windows(grid), binary
        self.cms = {}
        self.coverage = {}
        for name in self.slices:
            sizes = {"sc": 2, "threshold": 2, "native_sc": 2}
            if not binary:
                sizes.update(legacy=3, native=4, pseudo=4)
            self.cms[name] = {key: np.zeros((n, n), np.int64) for key, n in sizes.items()}
            self.coverage[name] = np.zeros(5, np.int64)

    def update(self, gt, pred, threshold, legacy=None, pseudo=None):
        if gt.shape != pred.shape or threshold.shape != gt.shape:
            raise ValueError("XYZ shape mismatch")
        if legacy is None:
            legacy = np.ones_like(gt, dtype=bool)
        if pseudo is None:
            pseudo = np.zeros_like(gt, dtype=bool)
        for name, sl in self.slices.items():
            cms = self.cms[name]
            known = gt[sl] != IGNORE
            y, h, g = gt[sl][known], pred[sl][known], threshold[sl][known]
            old, ps = legacy[sl][known], pseudo[sl][known]
            fine = (y <= 3) & ~ps
            sem = old & (y != OCC)
            self.coverage[name] += [len(y), int(old.sum()), int(fine.sum()), int((y == 3).sum()),
                                    int(((y == 3) & old).sum())]
            cms["sc"] += counts(y[old] > 0, h[old] > 0, 2)
            cms["native_sc"] += counts(y > 0, h > 0, 2)
            cms["threshold"] += counts(y[old] > 0, g[old], 2)
            if not self.binary:
                yh = np.array([0, 1, 2, 1, 1, IGNORE], np.uint8)[y]
                yh[ps] = 1
                cms["legacy"] += counts(yh[sem], export_ids(h[sem])[0], 3)
                cms["native"] += counts(y[fine], h[fine], 4)
                cms["pseudo"] += counts(y[ps], h[ps], 4)

    def result(self):
        out = {}
        for key, cms in self.cms.items():
            row = {k: summarize(v) for k, v in cms.items()}
            total, old, fine, ground, old_ground = self.coverage[key]
            row["coverage"] = dict(total=int(total), legacy=int(old), fine=int(fine),
                                   fine_fraction=ratio(fine, total), ground_legacy_fraction=ratio(old_ground, ground))
            if "native" in cms:
                m = cms["native"]
                row["ground_as_obstacle"] = ratio(m[3, 1], m[3].sum())
                row["obstacle_as_ground"] = ratio(m[1, 3], m[1].sum())
            out[key] = row
        return out

    def excluding(self, subset):
        """Remove a true subset at count level, never subtract IoUs."""
        import copy
        remainder = copy.deepcopy(self)
        for key, matrices in remainder.cms.items():
            for name, cm in matrices.items():
                cm -= subset.cms[key][name]
                if (cm < 0).any():
                    raise ValueError("Not a subset of this evaluation")
            remainder.coverage[key] -= subset.coverage[key]
        return remainder
