"""Check raw file coverage by unique path and reject scan reuse across partitions."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from rolls.common import file_hash, read_json, write


def audit(root, out):
    protocol = read_json(out/"protocol.json")
    index = Path(protocol["index"])
    if protocol["index_sha256"] != file_hash(index):
        raise ValueError("Changed index")
    seen = defaultdict(list)
    with index.open(encoding="utf8") as fh:
        for line in fh:
            row = json.loads(line)
            for sensor, entry in row["sensors"].items():
                seen[Path(entry["path"]).as_posix()].append((row["split"], row["scene"], sensor, row["id"]))
    actual = {p.relative_to(root).as_posix() for p in (root/"samples").glob("*/*") if p.is_file()}
    reused = {p: items for p, items in seen.items() if len(items) > 1}
    leaks = [p for p, items in reused.items() if len({r[0] for r in items}) > 1]
    missing = sorted(set(seen) - actual)
    references = sum(len(v) for v in seen.values())
    description = (f"{references:,} 次传感器引用对应 {len(seen):,} 份文件。重复引用的路径 {len(reused)} 个，"
                   f"跨划分复用 {len(leaks)} 个，缺失 {len(missing)} 个。")
    report = dict(references=references, unique=len(seen), reused=reused, leakage=leaks, missing=missing,
                  note=description, archive_etags={m.name:m.read_text() for m in root.glob("*.verified")})
    write(out/"reports/coverage.json", report)
    if leaks or missing:
        raise ValueError(description)
    md = out/"reports/G0.md"
    mark = "## 原始扫描覆盖"
    write(md, md.read_text(encoding="utf8").split(mark)[0].rstrip()+"\n\n"+mark+"\n\n"+description+
          " [重复引用与归档校验值](coverage.json)\n")
    print(description)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("local/nuscenes"))
    p.add_argument("--out", type=Path, default=Path("runs/trainval"))
    a = p.parse_args()
    audit(a.root, a.out)
