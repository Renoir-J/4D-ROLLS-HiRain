"""Train the conditional radar model from scratch, or resume the same run."""
import argparse
from pathlib import Path

from rolls.data.prepared import Prepared
from rolls.engine.train import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    train(Prepared(a.root), a.device, output=a.output, resume=a.resume)


if __name__ == "__main__":
    main()
