"""Restartable local G2–G6 run. All subprocesses use the active Python environment."""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from rolls.common import digest, file_hash, read_json, write


def execute(out, name, *args):
    cmd = [sys.executable, "-u", "-m", *map(str, args)]
    print(datetime.now().isoformat(timespec="seconds"), name, *cmd[2:], flush=True)
    write(out/"progress.json", dict(phase=name, started=datetime.now().isoformat(), command=cmd))
    with (out/"logs"/(name+".log")).open("a", encoding="utf8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env={
            **os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})


def reproduce(out, raw, wait, batch):
    (out/"logs").mkdir(exist_ok=True, parents=True)
    policy = dict(geometry="best development NLL; g threshold chosen on development SC IoU over 0.01:0.01:0.99",
                  semantic="best dev occupied-class mIoU from minimum NLL and last epoch, ties favor NLL",
                  stage1_batch=16, stage2_batch=2, semantic_batch=batch, raw=str(raw), seed=230,
                  metric="single scan first-return visible voxels and matched beams")
    if (out/"experiment.json").exists() and read_json(out/"experiment.json") != policy:
        raise ValueError("Experiment protocol changed. Choose a new run directory")
    write(out/"experiment.json", policy)
    while not (out/"reports/G1.json").is_file():
        if not wait:
            raise FileNotFoundError("Prepare all input frames first or use --wait")
        time.sleep(30)
    g1 = read_json(out/"reports/G1.json")["results"]
    g0 = read_json(out/"protocol.json")
    if g1["frames"] != sum(g0["frames"].values()) or any(
            g1["split_hash"][k] != h for k, h in g0["hash"].items()):
        raise ValueError("Incomplete input or changed split")
    execute(out, "coverage", "tools.coverage", "--out", out, "--root", raw)
    execute(out, "g2", "tools.regress", out)
    if not (out/"reports/radar.json").exists():
        execute(out, "radar", "tools.radar_audit", "--out", out, "--root", raw)
    execute(out, "pack", "tools.pack", out)
    execute(out, "g3", "tools.connectivity", out)

    def fit(stage):
        summary = out/stage/"summary.json"
        if summary.exists():
            info = read_json(summary)
            if (info["completed"] == info["planned"] and file_hash(out/stage/"last.pt") == info["checkpoint"]
                    and read_json(out/stage/"settings.json")["split_hash"] == g1["hash"]):
                return
        execute(out, "fit_"+stage, "tools.fit", out, "--stages", stage, "--supervised-batch", batch)

    def evaluate(stage):
        folder = out/stage
        existing = folder/"evaluation.json"
        if existing.exists():
            e = read_json(existing)
            if e["data_hash"] == g1["hash"] and e["checkpoint"] == file_hash(folder/"best.pt"):
                return
        flags = []
        if stage in ("joint_dev", "stage2"):
            flags.append("--bench")
        if stage == "joint_dev":
            flags.append("--exports")
        execute(out, "val_"+stage, "rolls.eval.validate", out, stage, "--raw-root", raw, *flags)

    for stage in ("stage1", "teacher", "stage2"):
        fit(stage)
    for stage in ("stage1", "stage2"):
        evaluate(stage)
    execute(out, "geometry_replay", "tools.verify_geometry", out, "--raw-root", raw)
    execute(out, "g4", "tools.accept", out, "--gate", "G4")
    for stage in ("probe", "joint", "binary", "direct", "conditional"):
        fit(stage)
    execute(out, "select", "tools.semantics", out, "joint", "direct", "conditional")
    for stage in ("joint_dev", "joint", "direct_dev", "conditional_dev", "probe", "binary", "direct", "conditional"):
        evaluate(stage)
    execute(out, "verify", "tools.verify_export", out, "joint_dev", "--raw-root", raw)
    execute(out, "g5", "tools.accept", out, "--gate", "G5")
    execute(out, "bundle", "tools.bundle", out)
    execute(out, "g6", "tools.accept", out, "--gate", "G6")
    write(out/"progress.json", dict(phase="complete", completed=datetime.now().isoformat(), data=g1["hash"]))
    print("Complete", out/"reports/G6.md", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/trainval"))
    p.add_argument("--root", type=Path, default=Path("local/nuscenes"))
    p.add_argument("--wait", action="store_true")
    p.add_argument("--supervised-batch", type=int, default=16)
    a = p.parse_args()
    reproduce(a.out, a.root, a.wait, a.supervised_batch)
