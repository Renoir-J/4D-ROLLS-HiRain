"""Descriptive stage comparison. Resample paired scenes, never individual voxels."""
import numpy as np


def scene_comparison(first, second, *, draws=10000, seed=230):
    """Recompute pooled occupied IoU from matched scene counts on each draw."""
    a, b = first["scene_sc"], second["scene_sc"]
    if (not a or a.keys() != b.keys() or first["val_hash"] != second["val_hash"]
            or first["frames"] != second["frames"] or draws < 1):
        raise ValueError("Expected the same nonempty validation split and positive draw count")
    names = sorted(a)
    cm = np.array([[scenes[k]["matrix"] for scenes in (a, b)] for k in names], dtype=np.int64)
    if (cm.shape != (len(names), 2, 2, 2) or np.any(cm < 0)
            or not np.array_equal(cm[:, 0].sum(-1), cm[:, 1].sum(-1))):
        raise ValueError("Different per-scene GT support or malformed confusion counts")
    totals = [r["metrics"]["full"]["threshold"]["matrix"] for r in (first, second)]
    if not np.array_equal(cm.sum(0), totals):
        raise ValueError("Scene totals do not match full threshold metrics")
    tp = cm[..., 1, 1]
    union = tp + cm[..., 0, 1] + cm[..., 1, 0]
    counts = np.stack((tp, union), axis=-1)

    def delta(data):
        i, u = data[..., 0], data[..., 1]
        score = np.divide(i, u, out=np.full(i.shape, np.nan), where=u > 0)
        return score[..., 1] - score[..., 0]

    scene = delta(counts)
    pooled = float(delta(counts.sum(0)))
    if not np.isfinite(pooled):
        raise ValueError("Undefined occupied IoU on the validation split")
    rng = np.random.default_rng(seed)
    # Cap peak memory. Use identical indices for both checkpoints.
    samples = np.empty(draws)
    for start in range(0, draws, 256):
        batch = samples[start:start+256]
        indices = rng.integers(len(names), size=(len(batch), len(names)))
        batch[:] = delta(counts[indices].sum(1))
    valid = samples[np.isfinite(samples)]
    interval = np.quantile(valid, [0.025, 0.975]).tolist() if len(names) >= 2 and len(valid) else None
    return dict(scenes=len(names), improved=int((scene > 0).sum()), tied=int((scene == 0).sum()),
                declined=int((scene < 0).sum()), undefined=int(np.isnan(scene).sum()),
                delta=pooled, seed=seed, draws=draws, valid_draws=len(valid), interval95=interval,
                by_scene={k: float(d) if np.isfinite(d) else None for k, d in zip(names, scene)})
