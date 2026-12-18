"""Render paired BEV frames and count changes on verified compact exports."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rolls.common import file_hash, read_json, write


COLORS = ["#152638", "#b9c9d4", "#ff924d", "#4479a1", "#80aaba", "#6dd4c6", "#081421"]
NAMES = ["Free", "Obstacle", "Foreground", "Ground", "Background", "Geometry only", "Unknown"]


def font(size):
    for path in ("DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def project(labels):
    # Topmost occupied cell. Free indicates at least one free voxel if the column has no hit.
    occ = (labels != 255) & (labels > 0)
    highest = np.argmax(occ[:, :, ::-1], axis=2)
    top = np.take_along_axis(labels[:, :, ::-1], highest[:, :, None], axis=2)[:, :, 0]
    return np.where(occ.any(2), top, np.where((labels == 0).any(2), 0, 6))[::-1, ::-1]


def render(name, row, single, gt, rejected, spacing):
    canvas = Image.new("RGB", (1664, 778), "#081421")
    draw = ImageDraw.Draw(canvas)
    large, normal, small = font(28), font(20), font(17)

    def label(x, y, string, face=normal, color="#dbeaf4"):
        draw.text((x, y), string, font=face, fill=color)

    label(32, 20, f"{name}   /   {row['sample'][:12]}    +X forward, +Y left", large)
    label(1052, 25, f"{spacing:.2f} m voxels    |    Geometry proxy, no CMT or MapMOS", normal, "#89c8db")
    pal = np.array([bytes.fromhex(h[1:]) for h in COLORS], dtype="S3").view(np.uint8).reshape(-1, 3)
    base, merged = project(single), project(gt)
    delta = np.zeros((*base.shape, 3), np.uint8)
    delta[:] = [15, 31, 45]
    occupied = (gt > 0) & (gt < 255)
    new = occupied & (single == 255)
    conflict = occupied & (single == 0)
    delta[((gt != 255) & (gt > 0)).any(2)[::-1, ::-1]] = [83, 105, 123]
    delta[new.any(2)[::-1, ::-1]] = [99, 219, 189]
    delta[conflict.any(2)[::-1, ::-1]] = [255, 166, 75]
    delta[rejected.any(2)[::-1, ::-1]] = [231, 98, 156]
    panels = [
        ("Single scan", pal[base], f"{row['single_occupied']:,} occupied voxels"),
        (f"Full scene   /   {row['sweeps']} scans", pal[merged], f"{row['occupied']:,} occupied voxels"),
        ("Changes by column", delta, "Priority from high to low"),
    ]
    for i, (title, image, subtitle) in enumerate(panels):
        x = 32+544*i
        label(x, 77, title, large)
        label(x, 114, subtitle, small, "#91acbf")
        canvas.paste(Image.fromarray(image).resize((512, 512), Image.Resampling.NEAREST), (x, 147))
        draw.rectangle((x-1, 146, x+512, 659), outline="#547084")
    for i, (name, color) in enumerate(zip(NAMES, COLORS)):
        x, y = 32+(i%4)*247, 687+34*(i//4)
        draw.rectangle((x, y, x+16, y+16), fill=color, outline="#587185")
        label(x+25, y-3, name, small)
    for i, (key, title, col) in enumerate([("rejected", "Ray rejected to unknown", "#e7629c"),
                                          ("conflict", "Free to occupied", "#ffa64b"),
                                          ("added_in_unknown", "Unknown to occupied", "#63dbbd")]):
        y = 678+28*i
        draw.rectangle((1120, y, 1136, y+16), fill=col)
        label(1146, y-3, f"{title}    {row[key]:,} voxels", small)
    return canvas


def run(root, out):
    totals = Counter()
    protocol = None
    scenes = {}
    for stamp in sorted(root.glob("scene-*/summary.json")):
        info = read_json(stamp)
        name = info["scene"]
        path = stamp.parent/(name+".npz")
        if file_hash(path) != info["sha256"]:
            raise ValueError(f"Corrupt archive {path}")
        if protocol is not None and protocol != info["protocol"]:
            raise ValueError("Mixed protocols")
        protocol = info["protocol"]
        dst = out/name
        dst.mkdir(exist_ok=True, parents=True)
        with np.load(path, allow_pickle=False) as data:
            gt, single, bits = data["gt"], data["single"], data["rejected"]
            if list(data["samples"]) != [r["sample"] for r in info["frames"]]:
                raise ValueError("Mismatched sample order")
            for i, row in enumerate(info["frames"]):
                mask = np.unpackbits(bits[i], count=gt[i].size).reshape(gt[i].shape).astype(bool)
                if mask.sum() != row["rejected"] or (gt[i][mask] != 255).any():
                    raise ValueError("Inconsistent rejected voxels")
                pic = render(name, row, single[i], gt[i], mask, protocol["grid"]["size"])
                pic.save(dst/f"{i:03d}.png", compress_level=3)
                totals.update({k: row[k] for k in ("single_occupied", "occupied", "single_known", "known",
                                                   "added_in_unknown", "conflict", "rejected")})
        scenes[name] = dict(targets=len(gt), sources=info["sources"], sha256=info["sha256"])
        totals.update(targets=len(gt), sources=info["sources"])
        print(name, len(gt), flush=True)
    if not scenes:
        raise ValueError("No verified scenes")
    write(out/"report.json", dict(protocol=protocol, scenes=scenes, totals=dict(totals)))
    print(json.dumps(totals))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
