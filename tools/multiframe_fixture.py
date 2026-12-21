"""Small nuScenes-shaped fixture. The analytic scene, not the fusion code, supplies truth."""
import argparse
from pathlib import Path

import numpy as np

from rolls.multiframe.labels import SCAN_CONFIG

from rolls.common import write
from rolls.data.nuscenes import RADARS
from rolls.data.transforms import Grid


def create(root):
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose a new empty fixture directory")
    version = "v1.0-mini"
    meta = root/version
    q = [1., 0., 0., 0.]
    channels = ["LIDAR_TOP", *RADARS]
    write(meta/"sensor.json", [dict(token=c, channel=c) for c in channels])
    write(meta/"calibrated_sensor.json",
          [dict(token=c, sensor_token=c, rotation=q, translation=[.25, 0., 0.]) for c in channels])
    write(meta/"scene.json", [dict(token="scene", name="scene-0001", description="synthetic")])
    write(root/"splits.py", "mini_train = "+repr([f"scene-{i:04d}" for i in range(1, 9)])+
          "\nmini_val = ['scene-0009','scene-0010']\n")
    write(meta/"category.json", [dict(token="car", name="vehicle.car")])
    write(meta/"instance.json", [dict(token=k, category_token="car") for k in ("lost", "steady")])
    poses, samples, data, annotations = [], [], [], []
    refs, external = {}, {}
    for folder in ["truth/motion", "truth/grids", "scores", "samples/LIDAR_TOP",
                   "sweeps/LIDAR_TOP", "lidarseg/"+version]:
        (root/folder).mkdir(parents=True, exist_ok=True)
    grid = Grid(**SCAN_CONFIG["grid"])
    wall = np.array([15.05, .05, .05])
    extra = np.array([13.25, 4.15, 1.05])  # real static surface only visible between keyframes
    speckle = np.array([5.05, .05, .05])

    def objects(i):
        return [dict(instance_token=name, translation=[x, y, .05], rotation=q, size=[1., 1., 1.],
                     category_name="vehicle.car") for name, x, y in
                [("lost", 6.15+2*i, 2.15), ("steady", 7.15+i+.12*(i%2), -3.05)]]

    def moving(i):
        a, b = [np.array(x["translation"]) for x in objects(i)]
        return [a, b, b+[0., .8, 0.]]

    for i in range(5):
        key = i%2 == 0
        k = (i+1)//2
        stamp = 1000000 + 250000*i
        pose = [.4*i, 0., 0.]
        poses.append(dict(token=f"p{i}", translation=pose, rotation=q, timestamp=stamp))
        sample, token = f"s{k}", f"l{i}"
        if key:
            samples.append(dict(token=sample, timestamp=stamp, scene_token="scene",
                                prev=f"s{k-1}" if k else "", next=f"s{k+1}" if k < 2 else ""))
            for b in objects(i):
                if k != 1 or b["instance_token"] != "lost":
                    annotations.append(dict(b, token=sample+b["instance_token"], sample_token=sample))
            for channel in RADARS:
                path = f"samples/{channel}/{token}.pcd"
                write(root/path, "FIELDS x y z invalid_state ambig_state dyn_prop\nPOINTS 1\n"
                      "DATA ascii\n7 2 0 0 3 0\n")
                data.append(dict(token=channel+token, sample_token=sample, is_key_frame=True,
                                 calibrated_sensor_token=channel, ego_pose_token=f"p{i}",
                                 timestamp=stamp, filename=path))
            truth = np.full(grid.shape, 255, np.uint8)
            # Known empty at past/future locations, a transient spurious return, and the open corridor.
            negatives = [p for j in range(5) for p in moving(j)] + [speckle]
            negatives += [[x, .05, .05] for x in np.arange(2., 14.9, .1)]
            for label, pts in [(0, negatives), (1, [wall, extra, *moving(i)])]:
                truth[tuple(grid.index(np.asarray(pts)-pose).T)] = label
            np.save(root/"truth/grids"/(sample+".npy"), truth)
        else:
            refs[token] = objects(i)
            external[token] = [dict(b, score=.95) for b in objects(i)]
        filename = ("samples" if key else "sweeps")+"/LIDAR_TOP/"+token+".pcd.bin"
        data.append(dict(token=token, sample_token=sample, timestamp=stamp, is_key_frame=key,
                         calibrated_sensor_token="LIDAR_TOP", ego_pose_token=f"p{i}", filename=filename,
                         prev=f"l{i-1}" if i else "", next=f"l{i+1}" if i < 4 else ""))
        pts = [wall, *moving(i)] + ([speckle, extra] if i == 1 else [])
        # Include a rejected self return to check raw-row alignment of external motion scores.
        xyz = np.vstack([np.zeros(3), np.array(pts)-pose-[.25, 0., 0.]])
        np.pad(xyz, ((0, 0), (0, 2))).astype("<f4").tofile(root/filename)
        motion = np.array([0, 0, 1, 1, 1]+([0, 0] if i == 1 else []), np.uint8)
        np.save(root/"truth/motion"/(token+".npy"), motion)
        np.save(root/"scores"/(token+".npy"), np.where(motion, .97, .03))
        if key:
            np.array([31, 28, 17, 17, 17], np.uint8).tofile(root/"lidarseg"/version/(token+"_lidarseg.bin"))
    for name, rows in [("ego_pose", poses), ("sample", samples), ("sample_data", data),
                       ("sample_annotation", annotations)]:
        write(meta/(name+".json"), rows)
    write(root/"detections.json", external)
    write(root/"truth/boxes.json", refs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    create(parser.parse_args().root)
