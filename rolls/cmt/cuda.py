"""Strict CUDA CMT-L inference. No NumPy sparse convolution fallback."""
import numpy as np
import torch
from torch.nn import functional as F

from rolls.cmt.model import Detector


def voxelize_tensor(points):
    """Keep the same first 10 points per voxel and first 160k voxels as the CPU encoder."""
    bins = torch.floor((points[:, :3]-points.new_tensor([-54, -54, -5])) /
                       points.new_tensor([.075, .075, .2])).int()
    valid = ((bins >= 0) & (bins < bins.new_tensor([1440, 1440, 40]))).all(1)
    xyz = bins[valid]
    flat = (xyz[:, 2]*1440+xyz[:, 1])*1440+xyz[:, 0]
    order = torch.argsort(flat, stable=True)
    if not len(order):
        raise ValueError('No LiDAR points in range')
    _, counts = torch.unique_consecutive(flat[order], return_counts=True)
    first = counts.cumsum(0)-counts
    ids = order[first].argsort()[:160000]
    offs = torch.arange(10, device=points.device)
    n = counts[ids].clamp(max=10)
    take = torch.where(offs < n[:, None], first[ids,None]+offs, 0)
    grouped = points[valid][order[take]]
    means = grouped.masked_fill((offs >= n[:,None]).unsqueeze(-1), 0).sum(1)/n[:,None]
    coords = xyz[order[first[ids]]].flip(1)
    return coords, means


class CudaDetector(Detector):
    def __init__(self, path):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for the production detector')
        from rolls.cmt.toolkit import check_toolkit
        check_toolkit()
        import spconv.pytorch as sp
        from spconv.core import ConvAlgo
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        super().__init__(path, 'cuda')
        self.sp = sp
        self.convs = {}
        self.calls = 0
        for name, tensor in list(self.w.items()):
            if not name.startswith('pts_middle_encoder.'):
                continue
            self.w[name] = tensor.cuda()
            if tensor.ndim != 5:
                continue
            out, z, y, x, channels = tensor.shape
            key = name.removesuffix('.weight')
            if '.conv_out.' in name:
                op = sp.SparseConv3d
                stride, padding, group = (2,1,1), 0, 'down_z'
            elif '.2.0.' in name:
                op = sp.SparseConv3d
                stride = 2
                padding = (0,1,1) if 'encoder_layer3.' in name else 1
                group = 'down'+key.split('encoder_layer')[-1][0]
            else:
                op = sp.SubMConv3d
                stride, padding = 1, 1
                group = 'res'+('1' if 'conv_input' in name else key.split('encoder_layer')[-1][0])
            module = op(channels, out, (z,y,x), stride=stride, padding=padding, bias=False,
                        indice_key=group, algo=ConvAlgo.Native).cuda().eval()
            if module.weight.shape != tensor.shape:
                raise RuntimeError(f'Expected KRSC spconv weights for {key}, got {module.weight.shape}')
            module.weight.requires_grad_(False)
            module.weight.copy_(self.w[name])
            self.convs[key] = module
        if len(self.convs) != 21:
            raise ValueError('Expected 21 spconv layers')

    def block(self, x, stem, conv, bn, skip=None):
        out = self.convs[stem+conv](x)
        if not out.features.is_cuda:
            raise RuntimeError('spconv left CUDA')
        self.calls += 1
        norm = [self.w[stem+bn+'.'+k] for k in ('running_mean','running_var','weight','bias')]
        y = F.batch_norm(out.features, *norm, eps=.001)
        if skip is not None:
            y = y+skip
        return out.replace_feature(y.relu())

    def sparse(self, points):
        coords, features = voxelize_tensor(torch.as_tensor(points, dtype=torch.float32, device='cuda'))
        idx = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1).contiguous()
        x = self.sp.SparseConvTensor(features.contiguous(), idx, [41,1440,1440], 1)
        root = 'pts_middle_encoder.'
        x = self.block(x,root+'conv_input.','0','1')
        for i in range(1,5):
            stem = root+f'encoder_layers.encoder_layer{i}.'
            for j in range(2):
                block = stem+str(j)+'.'
                residual = x.features
                x = self.block(x,block,'conv1','bn1')
                x = self.block(x,block,'conv2','bn2',residual)
            if i < 4:
                x = self.block(x,stem+'2.','0','1')
        x = self.block(x,root+'conv_out.','0','1')
        return x.dense().reshape(1,256,180,180)

    @torch.inference_mode()
    def __call__(self, points):
        before = self.calls
        bev = self.sparse(points)
        if not bev.is_cuda or self.calls-before != 21:
            raise RuntimeError('Incomplete CUDA sparse path')
        raw = self.decode(self.backbone(bev))
        if not np.isfinite(raw).all():
            raise ValueError('Invalid CUDA output')
        return raw[(np.abs(raw[:, :3]) <= [61.2,61.2,10]).all(1)]
