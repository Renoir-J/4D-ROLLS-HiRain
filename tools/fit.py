"""Train the prepared stage. Optionally warm start only Stage 2 backbone weights."""
import argparse
from pathlib import Path

from rolls.data.prepared import Prepared
from rolls.engine.train import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path)
    start = p.add_mutually_exclusive_group()
    start.add_argument("--init-backbone", type=Path, help="Stage 1 checkpoint for a fresh GT run")
    start.add_argument("--resume", action="store_true", help="Restore this run's full last.pt")
    a = p.parse_args()
    train(Prepared(a.root), a.device, output=a.output, resume=a.resume, init_backbone=a.init_backbone)


if __name__ == "__main__":
    main()
