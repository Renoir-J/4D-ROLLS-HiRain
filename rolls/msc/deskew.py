"""Apply a Stage 0 pose block in LiDAR coordinates at the Radar time."""
import hashlib
import numpy as np

POSE = np.dtype([('ns', '<u4'), ('matrix', '<f4', (3, 4))])


def groups(fields):
    t = fields['t']
    if len(t) != 128 * 1024 or t.dtype != np.uint32 or t.max() > 150_000_000:
        raise ValueError('Unexpected MSC scan layout or time offsets')
    rows = t.reshape(128, 1024)
    if np.all(rows == rows[0]):
        return rows[0], None
    stamps, indices = np.unique(t, return_inverse=True)
    return stamps, indices


def apply_poses(fields, poses, indices):
    """One transform per column or actual timestamp. Keep original point order."""
    x = np.stack([fields[k] for k in 'xyz'], axis=-1)
    valid = (fields['range'] > 0) & np.isfinite(x).all(1)
    m = poses['matrix']
    if indices is None:
        block = x.reshape(-1, len(m), 3)
        rotated = np.einsum('cij,rcj->rci', m[:, :, :3], block)
        origins = np.broadcast_to(m[:, :, 3], block.shape)
    else:
        rotated = np.einsum('nij,nj->ni', m[indices, :, :3], x)
        origins = m[indices, :, 3]
    points = (rotated + origins).reshape(-1, 3)
    valid &= np.isfinite(points).all(1)
    return points[valid], origins.reshape(-1, 3)[valid], valid


def load(root, rec, fields):
    block = rec['msc_poses']
    stamps, indices = groups(fields)
    with (root / block['path']).open('rb') as f:
        f.seek(block['offset'])
        raw = f.read(len(stamps) * POSE.itemsize)
    if hashlib.sha256(raw).hexdigest() != block['sha256']:
        raise ValueError('Missing or corrupt MSC pose block')
    poses = np.frombuffer(raw, dtype=POSE)
    if not np.array_equal(stamps, poses['ns']):
        raise ValueError('LiDAR offsets differ from Stage 0')
    return apply_poses(fields, poses, indices)
