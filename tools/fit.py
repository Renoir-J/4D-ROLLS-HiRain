"""Run independent radar baselines, two-stage geometry and the semantic extension."""
import argparse
from pathlib import Path

from rolls.common import read_json
from rolls.data.prepared import Prepared
from rolls.engine.train import train


def fit(root, device, stages, batch, supervised_batch):
    data = Prepared(root)
    for stage in stages:
        output = root / stage
        opts = {}
        if stage in ("stage1", "teacher"):
            if 16 % batch != 0:
                raise ValueError("Stage 1 microbatch must divide 16")
            opts.update(batch_size=batch, accumulate=16//batch)
        elif stage == "stage2":
            opts.update(initial=root/"stage1"/"best.pt", teacher_file=root/"teacher"/"best.pt")
        else:
            opts.update(batch_size=supervised_batch, accumulate=1)
            if stage in ("probe", "joint"):
                opts.update(initial=root/("stage2" if stage == "probe" else "probe")/"best.pt")
        resume = (output/"last.pt").is_file()
        train(data, stage, device, resume=resume, **opts)
        info = read_json(output/"summary.json")
        if info["completed"] != info["planned"]:
            raise RuntimeError(f"Incomplete {stage}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--supervised-batch", type=int, default=4)
    p.add_argument("--stages", nargs="+", default=["stage1", "teacher", "stage2", "probe", "joint",
                                                   "binary", "direct", "conditional"])
    a = p.parse_args()
    fit(a.root, a.device, a.stages, a.batch, a.supervised_batch)
