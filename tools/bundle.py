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
        z.writestr("README.md", f"""# 4D-ROLLS · nuScenes {version} 雷达推理

使用 Python 3.11、PyTorch 和 NumPy。在解压目录运行，使用本机 CUDA 或追加 --device cpu。只加载本地可信权重。包内无数据或教师网络。

~~~powershell
python -m rolls.infer geometry.pt aligned.npy --out output/geometry
python -m rolls.infer four_classes.pt aligned.npy --out output/semantic
~~~

输入为 N×3、以米为单位的 XYZ。车辆原点，X 朝前，Y 朝左，Z 朝上。每帧合并五路雷达并按时间和外参对齐。nuScenes 原始雷达不含独立测高信息。部署到不同传感器前须重新核对输入分布和标定。

输出为 128×128×15 的 uint8 数组，XYZ 轴序，网格下界 (0,−25.6,−3) m，体素边长 0.4 m。四类 native 为 0 空闲、1 障碍物、2 前景、3 地面。legacy 合并 3 到 1，binary 将所有非空合并到 1，geometry 单独阈值化几何概率。模型阈值、来源与校验值见 manifest.json。研究用途，未验证实际驾驶部署。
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
