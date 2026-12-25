"""Create a local inference archive from a deliberately small list of files."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from rolls.common import file_hash
from rolls.runtime import load_network

SOURCE = [
    "rolls/__init__.py", "rolls/common.py", "rolls/infer.py", "rolls/runtime.py",
    "rolls/data/__init__.py", "rolls/data/hirain.py", "rolls/data/pcd.py", "rolls/data/transforms.py",
    "rolls/engine/__init__.py", "rolls/engine/checkpoint.py",
    "rolls/supervision/__init__.py", "rolls/supervision/labels.py",
    "rolls/models/__init__.py", "rolls/models/points.py", "rolls/models/tpv.py",
    "rolls/models/planes.py", "rolls/models/query.py", "rolls/models/heads.py",
]


def bundle(root):
    import io
    import json
    import torch

    path = Path(root)/"conditional"/"best.pt"
    _, state = load_network(path, torch.device("cpu"))
    export = {k: state[k] for k in ("schema", "classes", "config", "model", "split_hash")}
    data = io.BytesIO()
    torch.save(export, data)
    dest = path.parent/"radar.zip"
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for src in SOURCE:
            z.write(src, src)
        z.writestr("radar.pt", data.getvalue())
        z.writestr("manifest.json", json.dumps(dict(classes=state["classes"], grid=state["config"]["grid"],
                                                   checkpoint=file_hash(path), schema=state["schema"])))
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    bundle(p.parse_args().root)
