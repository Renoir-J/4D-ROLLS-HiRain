"""Pair raw MSC scans before navigation filtering. All comparisons are in integer ns."""
import argparse
import csv
from bisect import bisect_left
from pathlib import Path

MID = 50_000_000
LIMIT = 30_000_000
HEADER = ['lidar_pcd', 'radar_pcd', 'start_ns', 'radar_ns', 'radar_minus_mid_ns']


def stamps(folder, sensor):
    path = folder / sensor / ('timestamp_' + sensor[2:].lower() + '.txt')
    seen, rows = set(), []
    for line in path.read_text().splitlines():
        index, sec, ns = line.split()
        if not index.isdecimal() or index in seen or not 0 <= int(ns) < 10**9:
            raise ValueError(f'Invalid timestamp row in {path}')
        seen.add(index)
        rows.append((int(sec)*10**9 + int(ns), f'{folder.name}/{sensor}/PCD/{index}.pcd'))
    if not rows:
        raise ValueError(f'No timestamps in {path}')
    return sorted(rows)


def nearest(lidar, radar):
    times = [t for t, _ in radar]
    for start, lp in lidar:
        mid = start + MID
        j = bisect_left(times, mid)
        t, rp = min(radar[max(0, j-1):j+1], key=lambda v: (abs(v[0]-mid), v))
        if abs(t-mid) <= LIMIT:
            yield lp, rp, start, t, t-mid


def build(timestamps, catalog, output):
    with catalog.open() as f:
        sizes = {p: (g, int(n)) for p, g, n in csv.reader(f, delimiter='\t')}
    selected, complete, pairs = {}, set(), []
    for folder in sorted(timestamps.iterdir()):
        if not folder.is_dir():
            continue
        lidar, radar = stamps(folder, '2_LIDAR'), stamps(folder, '3_RADAR')
        complete.update(p for _, p in lidar + radar)
        for row in nearest(lidar, radar):
            pairs.append(row)
            for p in row[:2]:
                selected[p] = sizes[p]
    if not pairs or complete != set(sizes) or len(selected) != len(pairs)*2:
        raise ValueError('Incomplete catalog, no pairs, or duplicated scans')
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in [('pairs.tsv', [HEADER, *pairs]),
                           ('pcds.tsv', [(p, *v) for p, v in selected.items()])]:
        with (output / filename).open('w') as f:
            csv.writer(f, delimiter='\t', lineterminator='\n').writerows(rows)
    print(len(pairs), 'pairs', len(selected), 'PCDs', sum(v[1] for v in selected.values()), 'bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('timestamps', 'catalog', 'output'):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))
