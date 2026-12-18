"""Batch-one CMT-L CPU sparse encoder. Coordinates are ZYX, spconv weights KRSC."""
from itertools import product

import numpy as np


def voxelize(points):
    xyz = np.floor((points[:, :3] - np.array([-54, -54, -5], 'f')) /
                   np.array([.075, .075, .2], 'f')).astype(np.int32)
    inside = ((xyz >= 0) & (xyz < [1440, 1440, 40])).all(1)
    x, y, z = xyz[inside].T
    flat = (z*1440+y)*1440+x
    order = flat.argsort(kind='stable')
    flat = flat[order]
    start = np.r_[0, 1+np.flatnonzero(np.diff(flat))]
    if not len(flat):
        raise ValueError("No LiDAR points in range")
    lengths = np.diff(np.r_[start, len(flat)])
    keep = np.arange(len(flat))-np.repeat(start, lengths) < 10
    lengths = lengths.clip(max=10)
    features = np.add.reduceat(points[inside][order[keep]], lengths.cumsum()-lengths, axis=0)
    features /= lengths[:, None]
    ids = order[start].argsort()[:160000]
    coords = np.stack(np.unravel_index(flat[start[ids]], (41, 1440, 1440)), axis=1)
    return coords.astype(np.int32), features[ids]


def neighbors(coords, shape, stride=(1, 1, 1), pad=(1, 1, 1), kernel=(3, 3, 3)):
    """Return active output sites and gather/scatter pairs, one per kernel offset."""
    subm = stride == (1, 1, 1)
    size = (np.array(shape)-kernel+2*np.array(pad))//stride+1
    offsets = list(product(*(range(n) for n in kernel)))
    if subm:
        out = coords
    else:
        candidates = []
        for k in offsets:
            pos = coords + (np.array(pad, np.int32)-k)
            row = ((pos % stride == 0) & (pos >= 0) & (pos < size*stride)).all(1)
            candidates.append(np.ravel_multi_index((pos[row]//stride).T, size))
        out = np.stack(np.unravel_index(np.unique(np.concatenate(candidates)), size), 1).astype(np.int32)
    # A one-cell border provides a sentinel for all out-of-range neighbors.
    dim = np.asarray(shape)+2
    table = np.zeros(dim.prod(), np.int32)
    table[np.ravel_multi_index((coords+1).T, dim)] = np.arange(1, len(coords)+1)
    base = np.ravel_multi_index((out*stride+1-pad).T, dim)
    pairs = []
    for z, y, x in offsets:
        src = table[base+(z*dim[1]+y)*dim[2]+x]
        dst = np.flatnonzero(src)
        pairs.append((src[dst]-1, dst))
    return out, tuple(size), pairs


def sparse_conv(features, pairs, weight, count):
    result = np.zeros((count, len(weight)), np.float32)
    for (src, dst), w in zip(pairs, weight.reshape(len(weight), -1, features.shape[1]).transpose(1, 2, 0),
                             strict=True):
        if len(src):
            result[dst] += features[src] @ w
    return result


def encode(state, points):
    coords, x = voxelize(points)
    shape = (41, 1440, 1440)
    def block(features, prefix, conv, bn):
        w = state[prefix+conv+'.weight'].numpy()
        y = sparse_conv(features, pairs, w, len(coords))
        key = prefix+bn+'.'
        norm = lambda name: state[key+name].numpy()
        y -= norm('running_mean')
        y *= norm('weight') / np.sqrt(norm('running_var')+.001)
        y += norm('bias')
        return y

    root = 'pts_middle_encoder.'
    for stage in range(4):
        coords, shape, pairs = neighbors(coords, shape)
        if stage == 0:
            x = block(x, root+'conv_input.', '0', '1').clip(min=0)
        stem = root+f'encoder_layers.encoder_layer{stage+1}.'
        for i in range(2):
            key = stem+str(i)+'.'
            y = block(x, key, 'conv1', 'bn1').clip(min=0)
            x = (x+block(y, key, 'conv2', 'bn2')).clip(min=0)
        if stage < 3:
            coords, shape, pairs = neighbors(coords, shape, (2, 2, 2), (int(stage < 2), 1, 1))
            x = block(x, stem+'2.', '0', '1').clip(min=0)
    coords, shape, pairs = neighbors(coords, shape, (2, 1, 1), (0, 0, 0), (3, 1, 1))
    x = block(x, root+'conv_out.', '0', '1').clip(min=0)
    dense = np.zeros((*shape, 128), np.float32)
    dense[tuple(coords.T)] = x
    return dense.transpose(3, 0, 1, 2).reshape(1, 256, 180, 180)
