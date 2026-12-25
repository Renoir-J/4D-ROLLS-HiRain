import struct

import numpy as np


def pcd(path):
    with open(path, "rb") as f:
        header = {}
        while "DATA" not in header:
            line = f.readline()
            if not line:
                raise ValueError("Missing PCD DATA")
            fields = line.decode("ascii").split()
            if fields and not fields[0].startswith("#"):
                header[fields[0].upper()] = fields[1:]
        names = header["FIELDS"]
        counts = list(map(int, header.get("COUNT", ["1"] * len(names))))
        n = int(header["POINTS"][0]) if "POINTS" in header else int(header["WIDTH"][0])*int(header["HEIGHT"][0])
        mode = header["DATA"][0]
        if mode == "ascii":
            a = np.loadtxt(f, ndmin=2) if n else np.empty((0, sum(counts)))
            if a.shape != (n, sum(counts)):
                raise ValueError("Bad PCD shape")
            return {name: a[:, i] for name, i, count in zip(names, np.cumsum([0]+counts), counts) if count == 1}
        dtype = [(name, "<" + typ.lower() + size, (count,))
                 for name, typ, size, count in zip(names, header["TYPE"], header["SIZE"], counts, strict=True)]
        if n < 0 or any(c <= 0 for c in counts):
            raise ValueError("Bad PCD dimension")
        if mode == "binary_compressed":
            import lzf
            lengths = f.read(8)
            body = f.read()
            if len(lengths) != 8:
                raise ValueError("Truncated compressed PCD")
            compressed, expected = struct.unpack("<II", lengths)
            if (compressed != len(body) or expected != n * np.dtype(dtype).itemsize
                    or expected > 512 * 1024**2):
                raise ValueError("Invalid compressed PCD size")
            raw = lzf.decompress(body, expected) if expected else b""
            if raw is None or len(raw) != expected:
                raise ValueError("PCD decompression failed")
            # PCL stores a contiguous block per field, including multi-count fields.
            fields, offset = {}, 0
            for (key, typ, _), count in zip(dtype, counts):
                if count == 1:
                    fields[key] = np.frombuffer(raw, typ, n, offset)
                offset += n * count * np.dtype(typ).itemsize
            return fields
        if mode != "binary":
            raise ValueError(f"Unsupported PCD DATA {mode}")
        a = np.fromfile(f, dtype=dtype, count=n)
        if len(a) != n:
            raise ValueError("Truncated PCD")
        return {name: a[name][:, 0] for name, count in zip(names, counts) if count == 1}
