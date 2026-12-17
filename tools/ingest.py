"""Process verified trainval shards once, then publish the full manifest atomically."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rolls.common import digest, file_hash, read_json, write
from rolls.data.prepared import Prepared
from tools.prepare import alignment, process


def ingest(out, root, segroot, workers, wait):
    protocol = read_json(out/"protocol.json")
    path = Path(protocol["index"])
    if protocol["version"] != "v1.0-trainval" or file_hash(path) != protocol["index_sha256"]:
        raise ValueError("Expected a verified trainval protocol")
    cfg = protocol["config"]
    for sub in ("radar", "labels", "records"):
        (out/sub).mkdir(exist_ok=True, parents=True)
    key = digest([cfg, str(segroot), "first_returns_v1"])
    ids = []
    with path.open(encoding="utf8") as stream:
        for line in stream:
            ids.append(json.loads(line)["id"])
    done = {}
    last_markers = set()
    while len(done) < len(ids):
        markers = {f.name for f in root.glob("v1.0-trainval??_keyframes.tgz.verified")}
        if not (markers-last_markers):
            if not wait:
                print("Incomplete. Waiting for verified archives", len(markers), len(done))
                return
            time.sleep(30)
            continue
        print("Verified shards", len(markers), flush=True)
        last_markers = markers
        # Never ingest a file until extraction of its archive is complete.
        verified_paths = set()
        for marker in markers:
            shard = out/(marker + ".paths.json")
            if not shard.exists():
                source = root.parent/"downloads"/marker.removesuffix(".verified")
                # Include only files belonging to the shard manifest emitted by the downloader.
                listing = root/(marker+".files")
                if listing.exists():
                    items = listing.read_text(encoding="utf8").splitlines()
                else:
                    import tarfile
                    with tarfile.open(source, "r|gz", bufsize=1 << 20) as f:
                        items = [str(Path(m.name).as_posix()) for m in f if m.isfile()
                                 and "/LIDAR_TOP/" in m.name]
                write(shard, items)
            verified_paths.update(read_json(shard))
        def tasks():
            with path.open(encoding="utf8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["id"] in done or row["sensors"]["LIDAR_TOP"]["path"] not in verified_paths:
                        continue
                    yield root, row, cfg, segroot, out, digest([key, row, None])
        with ProcessPoolExecutor(workers) as pool:
            for record in pool.map(process, tasks(), chunksize=16):
                done[record["id"]] = record
                if len(done) % 500 == 0:
                    print("Processed", len(done), "/", len(ids), flush=True)
        write(out/"ingest.json", dict(shards=sorted(markers), ready=len(done), expected=len(ids)))
        print("Shard round complete", len(done), flush=True)
        if len(markers) == 10 and len(done) != len(ids):
            raise ValueError(f"Full dataset missing {len(ids)-len(done)} frames")
    write(out/"prepared.json", dict(config=cfg, rows=[done[k] for k in ids], subset=False))
    ds = Prepared(out)
    if ds.hashes != {**protocol["hash"], "test": digest([])}:
        raise ValueError("Training and validation IDs changed after ingestion")
    alignment(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/trainval"))
    p.add_argument("--root", type=Path, default=Path("local/nuscenes"))
    p.add_argument("--segroot", type=Path, default=Path("local/seg"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    ingest(a.out, a.root, a.segroot, a.workers, a.wait)
