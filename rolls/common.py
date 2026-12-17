"""Shared run provenance. All paths are local unless explicitly committed."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import torch


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def config(path):
    cfg = read_json(path)
    if "extends" in cfg:
        cfg = {**config(Path(path).parent / cfg.pop("extends")), **cfg}
    if cfg["legacy_ground"] not in {"include", "mask", "unverified"}:
        raise ValueError("legacy_ground must be include, mask or unverified")
    if cfg["queries"] < 6 or min(cfg["batch"], cfg["accumulate"], cfg["chunk"], cfg["pairs"]) < 1:
        raise ValueError("Invalid sampling configuration")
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
