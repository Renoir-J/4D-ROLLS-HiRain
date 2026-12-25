"""Shared run provenance. All paths are local unless explicitly committed."""
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import torch


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _read_config(path):
    cfg = read_json(path)
    if "extends" in cfg:
        base = _read_config(Path(path).parent / cfg.pop("extends"))
        cfg = {**base, **cfg}
    return cfg


def validate_pair_limit(cfg):
    if "pairs" in cfg:
        raise ValueError("Replace Stage 1 config 'pairs' with 'max_pairs' and prepare a new run")
    limit = cfg.get("max_pairs")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("max_pairs must be null or a positive integer")


def config(path):
    from rolls.data.transforms import Grid
    cfg = _read_config(path)
    stage = cfg.get("stage")
    if stage not in ("stage1", "stage2"):
        raise ValueError("Set stage to stage1 or stage2")
    grid = cfg.get("grid") or {}
    keys = ["batch", "accumulate", "epochs", "channels"]
    if stage == "stage1":
        validate_pair_limit(cfg)
        cfg.setdefault("max_pairs", None)
    else:
        keys += ["queries", "chunk"]
    params = ["lr", "weight_decay", "max_dt_ms"]
    params += ["ray_offset", "height_pre", "height_post"] if stage == "stage1" else []
    missing = ["grid."+k for k in ("lower", "shape", "size") if grid.get(k) is None]
    missing += [k for k in keys+params+["seed", "amp", "features"] if cfg.get(k) is None]
    if missing:
        raise ValueError("Configure these fields before preparing data: " + ", ".join(missing))
    Grid(**grid)
    for k in keys:
        if type(cfg[k]) is not int or cfg[k] <= 0:
            raise ValueError(f"Expected positive integer {k}")
    for k in params:
        v = cfg[k]
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0 or (k in ("lr", "ray_offset") and not v):
            raise ValueError(f"Invalid {k}")
    if cfg["channels"] % 4 or type(cfg["seed"]) is not int or cfg["seed"] < 0:
        raise ValueError("Need channels divisible by 4 and a nonnegative integer seed")
    if not isinstance(cfg["features"], list) or not isinstance(cfg["amp"], bool):
        raise ValueError("Expected feature list and boolean amp")
    if stage == "stage2" and not isinstance(cfg.get("mapping"), dict):
        raise ValueError("Configure the GT label mapping")
    return cfg


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if not isinstance(data, str):
        data = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


def command(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment(device):
    return {
        "os": platform.platform(), "python": sys.version, "executable": sys.executable,
        "packages": {k: version(k) for k in ("torch", "numpy", "scipy", "Pillow")},
        "cuda": torch.version.cuda, "device": str(device),
        "gpu": command("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"),
        "git": command("git", "rev-parse", "HEAD"), "changes": command("git", "status", "--porcelain"),
        "image_digest": os.environ.get("ROLLS_IMAGE_DIGEST"),
        "source": digest({p.as_posix(): file_hash(p) for root in ("rolls", "tools")
                          for p in sorted(Path(root).rglob("*.py"))}),
    }
