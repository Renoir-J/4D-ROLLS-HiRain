"""On-disk split manifest. Radar artifacts and training-only arrays never share a file."""
from collections import OrderedDict
from pathlib import Path

import numpy as np

from rolls.common import digest, read_json, validate_pair_limit
from rolls.data.transforms import Grid
from rolls.supervision.labels import CLASSES, GEOMETRY_SCHEMA, IGNORE, SCHEMA


class Prepared:
    def __init__(self, root):
        self.root = Path(root)
        meta = read_json(self.root / "prepared.json")
        self.cfg, self.rows = meta["config"], meta["rows"]
        self.stage = self.cfg.get("stage", "stage2")
        self.pretrain = self.stage == "stage1"
        if self.pretrain:
            validate_pair_limit(self.cfg)
        self.schema = GEOMETRY_SCHEMA if self.pretrain else SCHEMA
        if (self.stage not in ("stage1", "stage2") or meta.get("schema") != self.schema
                or (not self.pretrain and meta.get("classes") != list(CLASSES))):
            raise ValueError("Incompatible prepared data for " + self.stage)
        self.grid = Grid(**self.cfg["grid"])
        self.hash = digest(meta)
        self.splits = {k: [] for k in ("train", "dev", "val", "test")}
        seen, ids = {}, set()
        for row in self.rows:
            if self.pretrain:
                if min(row["pairs"], row["heights"]) < 0:
                    raise ValueError("Invalid geometry counts")
            elif len(row["counts"]) != 4 or sum(row["counts"]) + row["ignore"] != self.grid.count:
                raise ValueError("Invalid occupancy counts")
            key = row["split"]
            if (seen.setdefault(("clip", row["clip"]), key) != key or row["id"] in ids
                    or ("scene" in row and seen.setdefault(("scene", row["scene"]), key) != key)):
                raise ValueError("Split overlap")
            ids.add(row["id"])
            self.splits[key].append(row)
        self.hashes = {k: digest(sorted(r["id"] for r in v)) for k, v in self.splits.items()}
        self.offsets = {}
        self._frames = OrderedDict()
        header = self.root / "cache.json"
        if header.exists():
            meta = read_json(header)
            if meta["hash"] != self.hash:
                raise ValueError("Stale packed files. Repack for the new dataset")
            # Copy-on-write mappings can reserve the entire cache in the Windows commit limit.
            self.cache = np.memmap(self.root/"cache.bin", dtype=np.uint8, mode="r")
            if len(self.cache) != meta["size"]:
                raise ValueError("Incomplete cache")
            self.offsets = meta["offsets"]

    def radar(self, token):
        return np.load(self.root / "radar" / (token + ".npy"), allow_pickle=False)

    def training(self, token):
        if token in self.offsets:
            return {k: np.ndarray(shape, dtype, buffer=self.cache, offset=offset)
                    for k, (shape, dtype, offset) in self.offsets[token].items()}
        if token not in self._frames:
            self._frames[token] = self.unpacked(token)
            if len(self._frames) > 96:
                self._frames.popitem(last=False)
        self._frames.move_to_end(token)
        return self._frames[token]

    def unpacked(self, token):
        with np.load(self.root / "labels" / (token + ".npz"), allow_pickle=False) as d:
            return dict(radar=self.radar(token), **{k: d[k] for k in d.files})

    def frame(self, token):
        if self.pretrain:
            raise ValueError("Dense semantic evaluation requires Stage 2 GT")
        f = self.training(token)
        target = np.full(self.grid.count, IGNORE, np.uint8)
        target[f["linear"]] = f["labels"]
        return dict(**f, target=target.reshape(self.grid.shape))
