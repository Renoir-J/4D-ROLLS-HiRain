"""Inference-only port of junjie18/CMT lidar_voxel0075 epoch 20, batch size one."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from rolls.common import file_hash
from rolls.cmt.encoder import encode

SHA256 = "e2a82a8b8d8bad911e315db94e19642bf2141e5eb15da5d9ac8041febb1ce74f"
HEAD = 'pts_bbox_head.'
DECODER = HEAD+'transformer.decoder.'


class Detector:
    def __init__(self, path, device):
        if file_hash(path) != SHA256:
            raise ValueError("Expected CMT-L lidar_voxel0075_epoch20.pth")
        ckpt = torch.load(path, weights_only=True, map_location='cpu')
        self.classes = ckpt['meta']['CLASSES']
        self.device = device
        self.w = {k: v.float().to('cpu' if k.startswith('pts_middle_encoder.') else device)
                  for k, v in ckpt['state_dict'].items()}
        p = (torch.arange(180, dtype=torch.float32)+.5)/180
        self.pos = self.position(torch.cartesian_prod(p, p).flip(1).to(device))
        self.ref = self.w[HEAD+'reference_points.weight'].clamp(1e-5, 1-1e-5)
        self.query = self.position(self.ref[:, :2])

    def position(self, xy):
        freq = 1+torch.arange(128, device=self.device)/128
        phase = xy.flip(1).unsqueeze(-1)*(2*math.pi)/freq
        x = torch.stack([phase.sin(), phase.cos()], -1).flatten(1)
        key = HEAD+'bev_embedding.'
        return self.linear(self.linear(x, key+'0').relu(), key+'2')

    def linear(self, x, key):
        return F.linear(x, self.w[key+'.weight'], self.w[key+'.bias'])

    def norm(self, x, key):
        return F.layer_norm(x, (256,), self.w[key+'.weight'], self.w[key+'.bias'])

    def backbone(self, x):
        def bn(x, name, eps=.001):
            vals = [self.w[name+'.'+k] for k in ('running_mean', 'running_var', 'weight', 'bias')]
            return F.batch_norm(x, *vals, eps=eps).relu()

        outs = []
        for i in range(2):
            stem = f'pts_backbone.blocks.{i}.'
            for j in range(0, 18, 3):
                w = self.w[stem+str(j)+'.weight']
                x = bn(F.conv2d(x, w, stride=2 if i and not j else 1, padding=1), stem+str(j+1))
            key = f'pts_neck.deblocks.{i}.'
            w = self.w[key+'0.weight']
            y = F.conv_transpose2d(x, w, stride=2) if i else F.conv2d(x, w)
            outs.append(bn(y, key+'1'))
        key = HEAD+'shared_conv.'
        x = F.conv2d(torch.cat(outs, 1), self.w[key+'conv.weight'], padding=1)
        return bn(x, key+'bn', 1e-5).flatten(2)[0].T.contiguous()

    def attention(self, query, key, value, name):
        weights = self.w[name+'in_proj_weight'].chunk(3)
        bias = self.w[name+'in_proj_bias'].chunk(3)
        q, k, v = [F.linear(t, w, b).view(1, -1, 8, 32).transpose(1, 2)
                   for t, w, b in zip((query, key, value), weights, bias)]
        out = F.scaled_dot_product_attention(q, k, v)
        return self.linear(out.transpose(1, 2).reshape(-1, 256), name+'out_proj')

    def decode(self, memory):
        x = torch.zeros_like(self.query)
        for i in range(6):
            layer = DECODER+f'layers.{i}.'
            key = layer+'attentions.'
            q = x+self.query
            x = self.norm(x+self.attention(q, q, x, key+'0.attn.'), layer+'norms.0')
            y = self.attention(x+self.query, memory+self.pos, memory, key+'1.attn.')
            x = self.norm(x+y, layer+'norms.1')
            key = layer+'ffns.0.layers.'
            y = self.linear(self.linear(x, key+'0.0').relu(), key+'1')
            x = self.norm(x+y, layer+'norms.2')
        x = self.norm(x, DECODER+'post_norm').T[None]

        def head(name):
            # Six independent grouped heads. Only the last decoder output is used at test time.
            def get(key):
                return self.w[HEAD+'task_heads.0.'+name+'.'+key].chunk(6)[-1]
            z = F.conv1d(x, get('0.weight'), padding=1).transpose(1, 2)
            z = F.layer_norm(z, (64,), get('1.weight'), get('1.bias'), 1e-6)
            return F.conv1d(z.relu().transpose(1, 2), get('3.weight'), get('3.bias'), padding=1)[0].T

        score, idx = head('cls_logits').sigmoid().flatten().topk(300)
        xyz = (torch.cat([head('center'), head('height')], 1)+torch.logit(self.ref)).sigmoid()
        xyz = xyz*xyz.new_tensor([108, 108, 8])+xyz.new_tensor([-54, -54, -5])
        rot = head('rot')
        yaw = torch.atan2(rot[:, :1], rot[:, 1:])
        boxes = decode_boxes(xyz, head('dim'), yaw, head('vel'))
        return torch.cat([boxes[idx//10], score[:, None], (idx%10)[:, None]], 1).cpu().numpy()

    @torch.inference_mode()
    def __call__(self, points):
        bev = torch.from_numpy(encode(self.w, points)).to(self.device)
        raw = self.decode(self.backbone(bev))
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite CMT-L output")
        return raw[(np.abs(raw[:, :3]) <= [61.2, 61.2, 10]).all(1)]


def decode_boxes(center_height, dims, yaw, vel):
    # CMT's normalize_bbox target order is x, y, log(dx), log(dy), z, log(dz).
    # Despite the head names, the third scalar is NOT the gravity-center z.
    code = torch.cat([center_height, dims], 1)
    return torch.cat([code[:, [0, 1, 4]], code[:, [2, 3, 5]].exp(), yaw, vel], 1)
