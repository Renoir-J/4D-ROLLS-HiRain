"""Measure available elevation information in the raw keyframes, before ego transforms."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from rolls.common import file_hash, read_json, write
from rolls.data.hirain import pcd
from rolls.data.nuscenes import RADARS


def inspect(out, root):
    protocol = read_json(out/"protocol.json")
    path = Path(protocol["index"])
    if file_hash(path) != protocol["index_sha256"]:
        raise ValueError("G0 index changed")
    stats = {channel: dict(files=0, finite=0, nonfinite=0, nonzero=0, min=None, max=None) for channel in RADARS}
    with path.open(encoding="utf8") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            for channel, s in stats.items():
                z = pcd(root / row["sensors"][channel]["path"])["z"]
                finite = z[np.isfinite(z)]
                s["files"] += 1
                s["finite"] += len(finite)
                s["nonfinite"] += len(z) - len(finite)
                s["nonzero"] += int(np.count_nonzero(finite))
                if len(finite):
                    lo, hi = float(finite.min()), float(finite.max())
                    s["min"] = lo if s["min"] is None else min(s["min"], lo)
                    s["max"] = hi if s["max"] is None else max(s["max"], hi)
            if (i+1) % 2000 == 0:
                print("Raw radar", i+1, flush=True)
    totals = {k: sum(s[k] for s in stats.values()) for k in ("files", "finite", "nonfinite", "nonzero")}
    if totals["files"] != sum(protocol["frames"].values()) * len(RADARS):
        raise ValueError("Incomplete radar scan coverage")
    note = (f"按帧核查了 {totals['files']:,} 次原始雷达 PCD 引用。{totals['finite']:,} 个有限 z 值中有 "
            f"{totals['nonzero']:,} 个非零，另有 {totals['nonfinite']:,} 个非有限值。")
    if totals["finite"] and not totals["nonzero"]:
        note += "原始 z 均为零。对齐后高度来自外参和姿态。该实验可检验雷达几何学习，无法检验独立测高信息的增益。"
    dest = out/"reports"
    write(dest/"radar.json", dict(summary=totals, channels=stats, index=protocol["index_sha256"], note=note))
    md = dest/"G1.md"
    mark = "## 雷达高度字段核查"
    content = md.read_text(encoding="utf8").split(mark)[0].rstrip()
    write(md, content+"\n\n"+mark+"\n\n"+note+" [通道统计](radar.json)\n")
    print(note, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/trainval"))
    p.add_argument("--root", type=Path, default=Path("local/nuscenes"))
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    while a.wait and not (a.out/"reports/G1.md").exists():
        time.sleep(30)
    inspect(a.out, a.root)
