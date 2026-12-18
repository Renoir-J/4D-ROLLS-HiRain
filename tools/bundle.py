"""Create a local inference archive from a deliberately small list of files."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from rolls.common import command, file_hash, read_json, write
from rolls.engine.checkpoint import load

SOURCE = [
    "rolls/__init__.py", "rolls/common.py", "rolls/infer.py", "rolls/runtime.py",
    "rolls/data/__init__.py", "rolls/data/hirain.py", "rolls/data/transforms.py",
    "rolls/engine/__init__.py", "rolls/engine/checkpoint.py",
    "rolls/supervision/__init__.py", "rolls/supervision/labels.py",
    "rolls/models/__init__.py", "rolls/models/points.py", "rolls/models/tpv.py",
    "rolls/models/planes.py", "rolls/models/query.py", "rolls/models/heads.py",
]


def bundle(root):
    import json
    root = Path(root)
    version = read_json(root/"protocol.json")["version"]
    dest = root/("4D-ROLLS-"+version+"-radar.zip")
    weights = {"geometry.pt": root/"stage2"/"radar.pt", "four_classes.pt": root/"joint_dev"/"radar.pt"}
    models = {}
    for name, p in weights.items():
        state = load(p)
        if set(state) != {"model", "config", "stage", "split_hash", "mode", "threshold"}:
            raise ValueError("Expected a stripped inference checkpoint")
        models[name] = dict(sha256=file_hash(p), stage=state["stage"], threshold=state["threshold"],
                            split=state["split_hash"], mode=state["mode"], grid=state["config"]["grid"])
    if len({m["split"] for m in models.values()}) != 1:
        raise ValueError("Weights originated from different runs")
    manifest = dict(dataset=version, weights=models, sources={name:file_hash(name) for name in SOURCE},
                    git=command("git", "rev-parse", "HEAD"))
    with ZipFile(dest.with_suffix(".tmp"), "w", compression=ZIP_DEFLATED) as z:
        for src in SOURCE:
            z.write(src, src)
        for name, p in weights.items():
            z.write(p, name)
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
        z.writestr("requirements.txt", "torch>=2.3\nnumpy>=1.23\n")
        z.writestr("README.md", f"""# 4D-ROLLS radar inference on nuScenes {version}

Run these commands in the extracted folder with Python 3.11, PyTorch and NumPy.
CUDA is the default. Append `--device cpu` for CPU inference. Load only trusted checkpoints.

~~~powershell
python -m rolls.infer geometry.pt aligned.npy --out output/geometry
python -m rolls.infer four_classes.pt aligned.npy --out output/semantic
~~~

`aligned.npy` contains N × 3 radar points in meters, with X forward, Y left and Z up.
Align the five radar scans to the same vehicle pose using timestamps and extrinsics.
Raw nuScenes radar points lack independent elevation measurements.

Each output is a 128 × 128 × 15 uint8 grid in XYZ order with 0.4 m voxels starting at (0, -25.6, -3) m.
`native` uses 0 for free, 1 for obstacle, 2 for foreground and 3 for ground.
`legacy` maps 3 to 1. `binary` merges occupied classes. `geometry` applies a separate occupancy threshold.
See `manifest.json` for thresholds and checksums. Research use only.
""")
    dest.with_suffix(".tmp").replace(dest)
    with ZipFile(dest) as z:
        if z.testzip() is not None:
            raise IOError("Invalid archive")
    write(root/"bundle.json", dict(**manifest, archive=dest.name, sha256=file_hash(dest)))
    print(dest, dest.stat().st_size, file_hash(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    bundle(p.parse_args().root)
