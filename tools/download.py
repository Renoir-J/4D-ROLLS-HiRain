"""Resumable download of nuScenes keyframes or full LiDAR and radar shards."""
import argparse
import hashlib
import shutil
import tarfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

BUCKET = "https://motional-nuscenes.s3.amazonaws.com/"
BLOCK = 8 << 20


def listing():
    with urllib.request.urlopen(BUCKET + "?list-type=2&prefix=public/v1.0/", timeout=60) as f:
        tree = ET.parse(f)
    return {o.findtext("{*}Key").split("/")[-1]:
            (int(o.findtext("{*}Size")), o.findtext("{*}ETag").strip('"'))
            for o in tree.findall(".//{*}Contents")}


def download(path, size, etag, workers):
    # Write disjoint ranges through separate handles. Journal only completed ranges.
    tmp = path.with_suffix(".partial")
    progress = path.with_suffix(".ranges")
    step = BLOCK * 4
    n = (size + step - 1) // step
    if not tmp.exists() and not path.exists():
        tmp.touch()
        progress.write_text("")
    def fetch(i):
        lo, hi = i * step, min(size, (i+1)*step) - 1
        req = urllib.request.Request(BUCKET + "public/v1.0/" + path.name, headers={
            "Range": f"bytes={lo}-{hi}", "If-Match": '"' + etag + '"'})
        for attempt in range(20):
            try:
                with urllib.request.urlopen(req, timeout=75) as res:
                    if res.status != 206 or res.headers["Content-Range"] != f"bytes {lo}-{hi}/{size}":
                        raise ValueError("Server did not honor byte range")
                    data = res.read()
                if len(data) != hi - lo + 1:
                    raise IOError("Truncated response")
                with open(tmp, "r+b") as f:
                    f.seek(lo)
                    f.write(data)
                return i
            except Exception as exc:
                print(path.name, i, type(exc).__name__, str(exc)[:120], flush=True)
                if attempt == 19:
                    raise
                time.sleep(min(2**attempt, 45))
    if not path.exists():
        done = set(map(int, progress.read_text().split())) if progress.exists() else set()
        start, count = time.monotonic(), 0
        failures = []
        with ThreadPoolExecutor(workers) as pool, progress.open("a") as journal:
            for fut in as_completed([pool.submit(fetch, i) for i in range(n) if i not in done]):
                try:
                    i = fut.result()
                except Exception as exc:
                    failures.append(exc)
                    continue
                print(i, file=journal, flush=True)
                done.add(i)
                count += min(step, size - step*i)
                if len(done) % 10 == 0 or len(done) == n:
                    print(path.name, len(done), "/", n, round(count/1e6/(time.monotonic()-start), 2), "MB/s", flush=True)
        if failures:
            raise failures[0]
    p = path if path.exists() else tmp
    verify(p, size, etag)
    if p == tmp:
        tmp.replace(path)


def verify(path, size, etag):
    with path.open("rb") as f:
        checks = [hashlib.md5(block).digest() for block in iter(lambda: f.read(BLOCK), b"")]
    actual = hashlib.md5(b"".join(checks)).hexdigest() + "-" + str(len(checks))
    if path.stat().st_size != size or actual != etag:
        raise ValueError(f"Invalid archive {path}, expected {etag}, got {actual}")
    print("Verified", path.name, actual, flush=True)


def trainval_archives(parts, lidar_sweeps):
    yield "v1.0-trainval_meta.tgz"
    for part in parts:
        for suffix in (("blobs_lidar", "blobs_radar") if lidar_sweeps else ("keyframes",)):
            yield f"v1.0-trainval{part:02d}_{suffix}.tgz"


def extract(path, root, version, stop_at_sweeps=False, lidar_sweeps=False):
    count = 0
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            rel = PurePosixPath(member.name)
            if stop_at_sweeps and rel.parts and rel.parts[0] == "sweeps":
                break
            if not member.isfile() or rel.is_absolute() or ".." in rel.parts or "\\" in member.name or ":" in member.name:
                continue
            if not ((lidar_sweeps and len(rel.parts) == 3 and rel.parts[:2] == ("sweeps", "LIDAR_TOP")
                     and rel.name.endswith(".pcd.bin")) or (rel.parts[0] == version and rel.suffix == ".json") or
                    (len(rel.parts) == 3 and rel.parts[0] == "samples" and
                     rel.parts[1].startswith(("RADAR_", "LIDAR_TOP")) and rel.suffix in (".bin", ".pcd"))):
                continue
            dst = root / rel
            if not dst.resolve().is_relative_to(root.resolve()):
                raise ValueError("Path escaped dataset")
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, dst.with_suffix(".tmp").open("wb") as out:
                shutil.copyfileobj(src, out)
            dst.with_suffix(".tmp").replace(dst)
            count += 1
    if not count:
        raise ValueError("No keyframes or metadata extracted")
    print("Extracted", path.name, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("local/downloads"))
    p.add_argument("--root", type=Path, default=Path("local/nuscenes"))
    p.add_argument("--mini", action="store_true", help="Verify the www.nuscenes.org/data/v1.0-mini.tgz archive")
    p.add_argument("--lidar-sweeps", action="store_true", help="Also extract LIDAR_TOP sweeps")
    p.add_argument("--parts", type=int, nargs="+", default=list(range(1, 11)))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    if a.mini:
        src = a.cache / "v1.0-mini.tgz"
        verify(src, 4167696325, "0e429041111a03d43ec0419e1eb02d5f-497")
        extract(src, a.root, "v1.0-mini", lidar_sweeps=a.lidar_sweeps)
    else:
        objects = listing()
        for name in trainval_archives(a.parts, a.lidar_sweeps):
            src = a.cache / name
            marker = a.root / (name + ".verified")
            if marker.exists() and marker.read_text() == objects[name][1]:
                continue
            download(src, *objects[name], a.workers)
            extract(src, a.root, "v1.0-trainval", lidar_sweeps=a.lidar_sweeps)
            marker.write_text(objects[name][1])
