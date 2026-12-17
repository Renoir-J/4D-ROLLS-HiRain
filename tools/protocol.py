import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from rolls.common import config, digest, environment, file_hash, write
from rolls.data.nuscenes import RADARS, index
from rolls.report import report, table


def build(root, version, split_file, out, cfg, cached=None):
    path = out / "index.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    if cached is None:
        with path.open("w", encoding="utf8") as f:
            for row in index(root, version, split_file):
                print(json.dumps(row, separators=(",", ":")), file=f)
    else:
        path = cached
    names = {k: set() for k in ("train", "dev", "val")}
    counts, tokens = Counter(), set()
    sources = {k: [] for k in names}
    dt, motion = [], []
    with path.open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            key = row["split"]
            if row["version"] != version or row["id"] in tokens:
                raise ValueError("Wrong version or repeated frame")
            names[key].add(row["scene"])
            counts[key] += 1
            tokens.add(row["id"])
            sources[key].append(row["id"])
            for ch in RADARS:
                dt.append(abs(row["sensors"][ch]["dt_ms"]))
                motion.append(row["sensors"][ch]["ego_shift_m"])
    splits = [names[k] for k in names]
    expected = (7, 1, 2, 404) if version == "v1.0-mini" else (690, 10, 150, 34149)
    if (len(set.union(*splits)) != sum(map(len, splits))
            or tuple([len(x) for x in splits] + [len(tokens)]) != expected):
        raise ValueError("Incomplete or overlapping nuScenes splits")
    hashes = {k: digest(sorted(sources[k])) for k in names}
    stats = dict(environment=environment("cuda"), version=version, config=cfg, config_hash=digest(cfg),
                 frames=counts, scenes={k: sorted(v) for k, v in names.items()}, hash=hashes,
                 index=str(path.resolve()), index_sha256=file_hash(path), split_source_sha256=file_hash(split_file),
                 dt_abs_ms=np.percentile(dt, [0, 50, 95, 100]).tolist(),
                 motion_m=np.percentile(motion, [0, 50, 95, 100]).tolist(),
                 rejected_channels=int((np.array(dt) > cfg["max_dt_ms"]).sum()))
    write(out / "protocol.json", stats)
    env = stats["environment"]
    body = f"""数据版本 **nuScenes {version}**。场景交集为零。按官方训练场景名称排序，末尾 {len(names['dev'])} 个仅用于开发与阈值选择，官方验证集全部保留。

{table(["划分", "场景", "关键帧", "样本 ID 哈希"], [[k, len(v), counts[k], hashes[k]] for k, v in names.items()])}

- 本机 {env['gpu']}，PyTorch {env['packages']['torch']}，CUDA {env['cuda']}。本机 d2l 运行，容器摘要不适用。
- 代码 {env['git']}，配置 {stats['config_hash']}。完整环境、源码指纹和清单校验值见 JSON。
- 五部雷达各取一个关键帧，先按标定和位姿转换到 LiDAR 关键帧时刻的车辆坐标。时间差绝对值的最小值、中位数、P95 和最大值为 {stats['dt_abs_ms']} ms。丢弃 {stats['rejected_channels']} 个超时通道。
- XYZ 顺序，原点 {cfg['grid']['lower']} m，尺寸 {cfg['grid']['shape']}，间隔 {cfg['grid']['size']} m。只用雷达 XYZ 推理。
- 稀疏标注范围为可见射线与首个回波。内部编号 0 空闲、1 障碍物、2 前景、3 地面、4 合并背景、5 仅占用、255 忽略。地面计入占用。公司旧口径未核实。
- 本关核验元数据与划分。传感器文件校验、叠图和可用点数另见 G1。"""
    report(out, "G0", "实验协议与环境", "元数据通过", body, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("local/nuscenes"))
    p.add_argument("--version", choices=["v1.0-mini", "v1.0-trainval"], default="v1.0-trainval")
    p.add_argument("--splits", type=Path, default=Path("local/downloads/splits.py"))
    p.add_argument("--out", type=Path, default=Path("runs/trainval"))
    p.add_argument("--config", default="configs/nuscenes.json")
    p.add_argument("--cached", type=Path)
    a = p.parse_args()
    build(a.root, a.version, a.splits, a.out, config(a.config), a.cached)
