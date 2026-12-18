"""Offline, GT-anchored bidirectional association of CMT-L detections."""
from dataclasses import dataclass, replace
from collections import Counter
import copy

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from rolls.multiframe.boxes import Box, Index, interpolate


@dataclass
class Detection:
    box: Box
    velocity: np.ndarray
    score: float


def decode(raw, classes, world):
    result = []
    for x, y, z, dx, dy, dz, yaw, vx, vy, score, label in raw:
        center = world[:3, :3] @ [x, y, z] + world[:3, 3]
        rot = world[:3, :3] @ Rotation.from_euler("z", yaw).as_matrix()
        box = Box(center, rot, np.array([dy, dx, dz]), classes[int(label)], "cmt-l")
        result.append(Detection(box, world[:3, :3] @ [vx, vy, 0], score))
    return result


def category(name):
    from nuscenes.eval.detection.utils import category_to_detection_name
    return category_to_detection_name(name)


def angle(a, b):
    v = a.rotation.T @ b.rotation
    return np.arctan2(v[1, 0], v[0, 0])


def match(pred, candidates, threshold=.35):
    """One-to-one assignment with dummy misses. Reject close alternatives on either axis."""
    tracks = list(pred)
    costs = np.full((len(tracks), len(candidates)+len(tracks)), 1.5)
    for i, track in enumerate(tracks):
        box, velocity = pred[track]
        label = category(box.name)
        width = .7 if label in ('bicycle', 'pedestrian', 'motorcycle') else 1.35
        for j, det in enumerate(candidates):
            if det.score < threshold or label != det.box.name:
                continue
            delta = det.box.center-box.center
            dist = np.linalg.norm(delta[:2])
            if dist > width or abs(delta[2]) > 1.25:
                continue
            size = np.abs(np.log(box.size/det.box.size)).mean()
            heading = abs(angle(box, det.box)) if label != 'pedestrian' else 0.
            if size > .65 or heading > 1.2:
                continue
            speed = np.linalg.norm((det.velocity-velocity)[:2]) if velocity is not None else 0.
            costs[i, j] = dist/width+.3*size+.15*heading+.15*(1-det.score)+.05*min(speed, 6.)
    assigned = {}
    for i, j in zip(*linear_sum_assignment(costs)):
        if costs[i, j] >= 1.4:
            continue
        alternate = min(np.delete(costs[i], j).min(initial=1.5),
                        np.delete(costs[:, j], i).min(initial=1.5))
        if alternate-costs[i, j] >= .12:
            assigned[tracks[i]] = j
    return assigned


def hidden_interval(book, frames):
    """An isolated two-sample Devkit view. No original tracks, gaps, speed or middle labels."""
    start, end = frames[0]['sample_token'], frames[-1]['sample_token']
    view = object.__new__(Index)
    samples = {k: copy.deepcopy(book.get('sample', k)) for k in (start, end)}
    samples[start].update(prev='', next=end)
    samples[end].update(prev=start, next='')
    anns = {t: book.get('sample_annotation', t) for s in samples.values() for t in s['anns']}
    data = {f['token']: dict(f, sample_token=end, is_key_frame=False) for f in frames[1:-1]}
    view.tables = dict(sample=samples, sample_annotation=anns, sample_data=data)
    return [book.baseline(frames[0]), *(view.baseline(d) for d in data.values()), book.baseline(frames[-1])]


def track(times, baseline, detections, bridges=None):
    """One interval. The only manual inputs are the two endpoint dictionaries."""
    if len(times) != len(baseline) or len(times) != len(detections) or np.any(np.diff(times) <= 0):
        raise ValueError("Unaligned interval")
    times = (np.asarray(times)-times[0])/1e6
    first, last = baseline[0], baseline[-1]
    velocities = {k: (last[k].center-first[k].center)/times[-1] for k in first.keys() & last.keys()}
    priors = [dict(row) for row in baseline]
    for i in range(1, len(times)-1):
        if bridges:
            priors[i].update(bridges[i])
        # A previous-only instance can return only with detection support near the anchor.
        if times[i] <= .25:
            for k in first.keys()-last.keys():
                priors[i].setdefault(k, first[k])

    def direction(order):
        found = {}
        state = {}
        for i in order:
            prediction = {}
            for k, box in priors[i].items():
                velocity = velocities.get(k)
                if k in state and i not in (0, len(times)-1):
                    t, det = state[k]
                    dt = times[i]-t
                    if abs(dt) <= .16:
                        pred = det.box.center+dt*det.velocity
                        box = replace(box, center=.55*box.center+.45*pred)
                        velocity = det.velocity
                prediction[k] = (box, velocity)
            found[i] = match(prediction, detections[i])
            for k, j in found[i].items():
                state[k] = (times[i], detections[i][j])
        return found

    fw = direction(range(len(times)))
    bw = direction(reversed(range(len(times))))
    result = [dict(row) for row in baseline]
    audit = [dict() for _ in times]
    for i in range(1, len(times)-1):
        a = times[i]/times[-1]
        for k, box in priors[i].items():
            left, right = fw[i].get(k), bw[i].get(k)
            if left is None or right is None or left != right:
                audit[i][k] = "miss_or_ambiguous" if left == right else "direction_disagreement"
                continue
            det = detections[i][left]
            if k not in velocities:
                time_to_edge = times[i] if k in first else times[-1]-times[i]
                bridge = bridges and k in bridges[i]
                if det.score < .55 or (not bridge and time_to_edge > .25):
                    audit[i][k] = 'edge_fallback'
                    continue
                weight = .45
                residual = det.box.center-box.center
                theta = angle(box, det.box)
                status = 'gap' if bridge else 'edge'
            else:
                if np.linalg.norm(velocities[k][:2]) < .5:
                    audit[i][k] = 'stationary'
                    continue
                # Cancel endpoint detector biases. Never move the anchors themselves.
                residual = det.box.center-box.center
                theta = angle(box, det.box)
                for t, frac in [(0, 1-a), (len(times)-1, a)]:
                    j = fw[t].get(k)
                    if j is not None and j == bw[t].get(k):
                        endpoint = detections[t][j].box
                        residual -= frac*(endpoint.center-priors[t][k].center)
                        theta -= frac*angle(priors[t][k], endpoint)
                weight = .55*det.score*4*a*(1-a)
                status = 'corrected'
            offset = weight*residual[:2]
            center = box.center.copy()
            center[:2] += offset/max(1., np.linalg.norm(offset)/.35)
            yaw = 0. if category(box.name) == 'pedestrian' else np.clip(weight*theta, -.12, .12)
            rot = Rotation.from_euler('z', yaw).as_matrix() @ box.rotation
            result[i][k] = Box(center, rot, box.size, box.name, status)
            audit[i][k] = status
    return result, audit


def bridge_priors(book, frames, baseline):
    """Only bridge one missing key with the same visible instance ID on both sides."""
    out = [{} for _ in frames]
    for i, d in enumerate(frames[1:-1], 1):
        for k, t0, t1, before, after, missed in book.gaps[d['sample_token']]:
            if missed == 1 and t0 < d['timestamp'] < t1:
                out[i][k] = interpolate(before, after, (d['timestamp']-t0)/(t1-t0))
    return out


def counts(baseline, corrected, audit):
    result = Counter()
    for a, b, why in zip(baseline, corrected, audit):
        for k in a:
            result["baseline"] += 1
            if b[k] is not a[k]:
                result["changed"] += 1
            else:
                result["fallback"] += 1
            result[why[k]+"_reason"] += 1
        result['added'] += len(b.keys()-a.keys())
    return result
