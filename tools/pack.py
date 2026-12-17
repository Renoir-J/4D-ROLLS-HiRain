"""Optional memory-mapped training cache, bitwise identical to the audited arrays."""
import argparse
from pathlib import Path

import numpy as np

from rolls.common import file_hash, write
from rolls.data.prepared import Prepared


def pack(root):
    ds = Prepared(root)
    binary = root/"cache.bin"
    index = root/"cache.json"
    if ds.offsets:
        print("Reusing", len(ds.offsets), "records", flush=True)
        return
    offsets = {}
    tmp = binary.with_suffix(".tmp")
    with tmp.open("wb") as f:
        for i, row in enumerate(ds.rows):
            token = row["id"]
            paths = [root/"radar"/(token+".npy"), root/"labels"/(token+".npz")]
            if [file_hash(p) for p in paths] != row["files"]:
                raise ValueError("Frame changed after G1: " + token)
            record = {}
            for k, a in ds.unpacked(token).items():
                f.write(bytes((-f.tell()) % 64))
                record[k] = [a.shape, a.dtype.str, f.tell()]
                f.write(np.ascontiguousarray(a).tobytes())
            offsets[token] = record
            if (i+1) % 2000 == 0:
                print("Packed", i+1, "/", len(ds.rows), flush=True)
    tmp.replace(binary)
    write(index, dict(hash=ds.hash, offsets=offsets, size=binary.stat().st_size))
    mapped = Prepared(root)
    for row in ds.rows[::max(1, len(ds.rows)//128)]:
        token = row["id"]
        source = ds.unpacked(token)
        for k, a in mapped.training(token).items():
            np.testing.assert_array_equal(source[k], a)
    print("Verified", len(offsets), "records", binary.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    pack(parser.parse_args().root)
