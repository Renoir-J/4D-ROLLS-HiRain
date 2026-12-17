import argparse
import io
import unittest
from pathlib import Path

from rolls.common import environment
from rolls.report import report


def run(root):
    buf = io.StringIO()
    suite = unittest.defaultTestLoader.discover("tests")
    result = unittest.TextTestRunner(stream=buf, verbosity=2).run(suite)
    ok = result.wasSuccessful() and result.testsRun > 0
    report(root, "G2", "标签、射线与指标回归", "通过" if ok else "未通过",
           f"共 {result.testsRun} 项。Ground 与 Obstacle 对调时，原生占用类均值应为 1/3，兼容和二值均为 1。\n\n"
           + "```text\n" + buf.getvalue() + "```", dict(environment=environment("cpu"),
            tests=result.testsRun, failures=len(result.failures), errors=len(result.errors), log=buf.getvalue()))
    print(buf.getvalue())
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
