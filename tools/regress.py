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
    report(root, "G2", "条件分类与数据回归", "通过" if ok else "未通过",
           f"共 {result.testsRun} 项。\n\n"
           + "```text\n" + buf.getvalue() + "```", dict(environment=environment("cpu"),
            tests=result.testsRun, failures=len(result.failures), errors=len(result.errors), log=buf.getvalue()))
    print(buf.getvalue())
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
