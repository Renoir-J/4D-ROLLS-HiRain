import hashlib

import torch


def fingerprint(model):
    h = hashlib.sha256()
    for t in model.state_dict().values():
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def freeze(teacher, checkpoint, data_hash):
    if (checkpoint["stage"] != "teacher" or checkpoint["split_hash"] != data_hash
            or checkpoint.get("training_split") != "train"):
        raise ValueError("Require an independent train-only LiDAR teacher with identical splits")
    teacher.load_state_dict(checkpoint["model"])
    teacher.eval().requires_grad_(False)
    return fingerprint(teacher)


@torch.no_grad()
def soft_targets(teacher, lidar, mask, xyz):
    planes = teacher.encode(lidar, mask)
    return teacher.decode(planes, xyz)[..., 0].float().sigmoid()
