"""Build a versioned training source ZIP exclusively from allowlisted Git blobs."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCES = """
requirements.txt
configs/base.json configs/stage1.json configs/stage2.json
manifests/example.jsonl manifests/stage1.example.jsonl
rolls/__init__.py rolls/common.py rolls/runtime.py rolls/infer.py
rolls/data/__init__.py rolls/data/hirain.py rolls/data/pcd.py
rolls/msc/__init__.py rolls/msc/match.py rolls/msc/deskew.py rolls/msc/motion.py rolls/msc/stage0.py
docs/msc-stage0.md tests/test_msc.py
rolls/data/prepared.py rolls/data/transforms.py
rolls/supervision/rays.py rolls/supervision/height.py
rolls/supervision/__init__.py rolls/supervision/labels.py
rolls/models/__init__.py rolls/models/points.py rolls/models/heads.py
rolls/models/planes.py rolls/models/query.py rolls/models/tpv.py rolls/models/geometry.py
rolls/engine/__init__.py rolls/engine/checkpoint.py rolls/engine/losses.py
rolls/engine/sampling.py rolls/engine/train.py
rolls/eval/__init__.py rolls/eval/profile.py rolls/eval/ssc.py rolls/eval/validate.py
tools/__init__.py tools/prepare.py tools/pack.py tools/fit.py
tools/bundle.py tools/check_training_data.py tools/verify_export.py
tests/__init__.py tests/test_pipeline.py tests/test_stages.py tests/test_protocol.py tests/test_paired.py
rolls/eval/geometry.py rolls/eval/paired.py
""".split()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def package(out):
    rev = git("rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    files = {name: git("show", rev+":"+name) for name in SOURCES}
    files["README.md"] = git("show", rev+":docs/conditional-training.md")
    files["REVISION"] = (rev+"\n").encode()
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                                   for name, data in sorted(files.items())).encode()
    out.mkdir(parents=True, exist_ok=True)
    stem = f"4D-ROLLS-Training-{rev[:12]}"
    path = out/(stem+".zip")
    tmp = path.with_suffix(".tmp")
    with ZipFile(tmp, "w") as archive:
        for name, data in sorted(files.items()):
            info = ZipInfo(stem+"/"+name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(tmp) as archive:
        if archive.testzip() or len(archive.namelist()) != len(files):
            raise ValueError("Corrupt ZIP")
        for name, data in files.items():
            if archive.read(stem+"/"+name) != data:
                raise ValueError(name)
    tmp.replace(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".zip.sha256").write_text(f"{sha}  {path.name}\n")
    print(path, len(files), "files", path.stat().st_size, "bytes", sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    package(parser.parse_args().out)
