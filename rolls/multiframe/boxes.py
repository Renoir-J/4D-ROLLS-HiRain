"""Scene-local nuScenes metadata and optional corrections in world coordinates."""
from collections import defaultdict
from dataclasses import dataclass
import json
import mmap
import re

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from rolls.data.nuscenes import flat_records, rigid, table


def records(path, needle=None):
    # These two nuScenes tables consist of flat objects (array-valued fields are OK).
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for match in re.finditer(rb'\{[^{}]+\}', mm):
            block = match.group()
            if needle is None or needle in block:
                yield json.loads(block)


@dataclass(frozen=True)
class Box:
    center: np.ndarray
    rotation: np.ndarray  # local -> world
    size: np.ndarray      # w, l, h (nuScenes)
    name: str
    source: str = "devkit"

    @classmethod
    def from_record(cls, row, source):
        c, s = (np.asarray(row[k], float) for k in ("translation", "size"))
        if c.shape != (3,) or s.shape != (3,) or not np.isfinite([c, s]).all() or (s <= 0).any():
            raise ValueError("Invalid box")
        return cls(c, rigid(row)[:3, :3], s, row["category_name"], source)

    def local(self, xyz):
        return (xyz - self.center) @ self.rotation

    def place(self, xyz):
        return xyz @ self.rotation.T + self.center

    def contains(self, local, margin=0.):
        # SurroundOcc expands bottom-centred WLH by 10% and lowers bottom 0.1 m.
        # nuScenes local X is length. No MMCV axis swap is needed in this basis.
        half = self.size[[1, 0, 2]] * .55
        offset = np.array([0., 0., .05*self.size[2] - .1])
        return (np.abs(local - offset) <= half + margin).all(axis=1)


def interpolate(a, b, alpha):
    r = Slerp([0., 1.], Rotation.from_matrix([a.rotation, b.rotation]))(alpha)
    return Box((1-alpha)*a.center + alpha*b.center, r.as_matrix(), b.size, b.name, "bridge")


class Index:
    """Supply only the official get_boxes/get_box tables, without loading cameras."""
    def __init__(self, meta, scenes):
        scene_names = {k: v["name"] for k, v in table(meta/"scene.json").items() if v["name"] in scenes}
        if set(scene_names.values()) != set(scenes):
            raise ValueError("Unknown scene")
        samples = {k: dict(v, anns=[]) for k, v in table(meta/"sample.json").items()
                   if v["scene_token"] in scene_names}
        self.cal = table(meta/"calibrated_sensor.json")
        sensor = table(meta/"sensor.json")
        scans = {}
        self.by_scene = defaultdict(list)
        for d in records(meta/"sample_data.json", b"LIDAR_TOP/"):
            if d["sample_token"] not in samples:
                continue
            if sensor[self.cal[d["calibrated_sensor_token"]]["sensor_token"]]["channel"] != "LIDAR_TOP":
                continue
            name = scene_names[samples[d["sample_token"]]["scene_token"]]
            self.by_scene[name].append(d)
            scans[d["token"]] = d
        self.poses = {x["token"]: x for x in flat_records(meta/"ego_pose.json",
                      {d["ego_pose_token"].encode() for d in scans.values()})}
        categories = table(meta/"category.json")
        names = {k: categories[v["category_token"]]["name"] for k, v in table(meta/"instance.json").items()}
        anns = {}
        for ann in records(meta/"sample_annotation.json"):
            if ann["sample_token"] in samples:
                ann["category_name"] = names[ann["instance_token"]]
                samples[ann["sample_token"]]["anns"].append(ann["token"])
                anns[ann["token"]] = ann
        self.tables = {"sample": samples, "sample_data": scans, "sample_annotation": anns}
        self.edges = defaultdict(list)
        self.gaps = defaultdict(list)
        self.motion_speed = defaultdict(dict)
        self.holdouts = defaultdict(list)
        for name in scenes:
            frames = self.by_scene[name]
            frames.sort(key=lambda d: d["timestamp"])
            if not frames or not any(not d["is_key_frame"] for d in frames):
                raise ValueError(f"{name}: need original non-key LIDAR_TOP sweeps")
            for a, b in zip(frames, frames[1:]):
                if (a["timestamp"] >= b["timestamp"] or a["next"] != b["token"]
                        or b["prev"] != a["token"]):
                    raise ValueError(f"{name}: broken LiDAR chain")
            keys = [samples[d["sample_token"]] for d in frames if d["is_key_frame"]]
            expected = {k for k, s in samples.items() if scene_names[s["scene_token"]] == name}
            if len(keys) != len(expected) or {s["token"] for s in keys} != expected:
                raise ValueError("Missing or repeated LiDAR keyframe")
            tracks = defaultdict(list)
            for i, sample in enumerate(keys):
                if sample["prev"] != (keys[i-1]["token"] if i else ""):
                    raise ValueError("Broken sample chain or scene crossing")
                for token in sample["anns"]:
                    ann = anns[token]
                    tracks[ann["instance_token"]].append(
                        (i, sample["timestamp"], Box.from_record(ann, "annotation")))
            for track, observations in tracks.items():
                for (i, t0, a), (j, t1, b) in zip(observations, observations[1:]):
                    if j <= i or t1 <= t0:
                        raise ValueError("Non-increasing track time or duplicate instance")
                    speed = np.linalg.norm(b.center-a.center)*1e6/(t1-t0)
                    for k in range(i, j+1):
                        speeds = self.motion_speed[keys[k]["token"]]
                        speeds[track] = max(speeds.get(track, 0.), float(speed))
                    if j > i+1:
                        for k in range(i+1, j+1):
                            self.gaps[keys[k]["token"]].append((track, t0, t1, a, b, j-i-1))
                # Do not reconnect unrelated IDs. Only extrapolate at an actual track end,
                # using two consecutive annotations, never across an internal gap.
                if len(observations) >= 2:
                    for anchor, neighbor, offset in [(observations[0], observations[1], 0),
                                                     (observations[-1], observations[-2], 1)]:
                        i, t, box = anchor
                        j, other_t, other_box = neighbor
                        if abs(j-i) == 1 and 0 < i+offset < len(keys):
                            velocity = (box.center-other_box.center)*1e6/(t-other_t)
                            self.edges[keys[i+offset]["token"]].append((track, t, box, velocity))
                for left, mid, right in zip(observations, observations[1:], observations[2:]):
                    if right[0] == left[0]+2:
                        estimate = interpolate(left[2], right[2], (mid[1]-left[1])/(right[1]-left[1]))
                        self.holdouts[keys[mid[0]]["token"]].append((track, estimate, mid[2]))

    def get(self, kind, token):
        return self.tables[kind][token]

    def get_box(self, token):
        from nuscenes.nuscenes import NuScenes
        return NuScenes.get_box(self, token)

    def baseline(self, d):
        from nuscenes.nuscenes import NuScenes
        result = {}
        for b in NuScenes.get_boxes(self, d["token"]):
            track = self.get("sample_annotation", b.token)["instance_token"]
            result[track] = Box(b.center, b.orientation.rotation_matrix, b.wlh, b.name)
        return result

    def corrected(self, d, original, max_gap, detections=None, min_score=.5, edge_seconds=0.):
        key = d["sample_token"]
        t = self.get("sample", key)["timestamp"] if d["is_key_frame"] else d["timestamp"]
        result = dict(original)
        for track, t0, t1, a, b, missing in self.gaps[key]:
            if missing <= max_gap and t0 < t < t1:
                result[track] = interpolate(a, b, (t-t0)/(t1-t0))
        if edge_seconds and not d["is_key_frame"]:
            for track, stamp, box, velocity in self.edges[key]:
                dt = (t-stamp)/1e6
                if 0 < abs(dt) <= edge_seconds:
                    result[track] = Box(box.center+dt*velocity, box.rotation, box.size, box.name, "velocity")
        if detections is not None and not d["is_key_frame"]:
            seen = set()
            for row in detections[d["token"]]:
                track = row["instance_token"]
                score = row["score"]
                if not track or track in seen or not 0 <= score <= 1:
                    raise ValueError("Require unique associated detections and scores in [0,1]")
                seen.add(track)
                if score >= min_score:
                    result[track] = Box.from_record(row, "external")
        return result

    def ego(self, d):
        return rigid(self.poses[d["ego_pose_token"]])

    def world(self, d):
        return self.ego(d) @ rigid(self.cal[d["calibrated_sensor_token"]])
