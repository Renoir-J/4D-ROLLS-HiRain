"""Render a scene from only B.npz. No raw LiDAR, original GT, or detection cache needed."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tools.render_scene_gt import COLORS, NAMES, font, project


RGB = np.array([list(bytes.fromhex(h[1:])) for h in COLORS], np.uint8)
BG = '#081421'


def oblique(gt, width, height):
    """Orthographically project the three visible faces of each metric cube, far to near."""
    valid = (gt > 0) & (gt < 255)
    cells = np.argwhere(valid)
    img = Image.new('RGB', (2*width, 2*height), BG)
    if not len(cells):
        return img.resize((width, height))
    pen = ImageDraw.Draw(img)
    az, el = np.deg2rad([28, 34])
    u = np.array([np.sin(az), -np.cos(az), 0.])
    v = np.array([-np.cos(az)*np.sin(el), -np.sin(az)*np.sin(el), -np.cos(el)])
    depth = -np.cross(u, v)
    projection = np.stack([u, v], axis=1)
    ext = np.asarray(gt.shape) @ np.abs(projection)
    scale = min((2*width-32)/ext[0], (2*height-32)/ext[1])
    centers = (cells+.5-np.array(gt.shape)/2) @ projection*scale + [width, height]
    corners = np.array(list(product([-.5,.5], repeat=3)))
    faces = []
    for axis, brightness in enumerate([.66,.83,1.]):
        side = int(depth[axis] > 0)*2-1
        offsets = corners[corners[:,axis] == side*.5][[0,1,3,2]] @ projection*scale
        adjacent = cells.copy()
        adjacent[:,axis] += side
        ok = (adjacent[:,axis] >= 0) & (adjacent[:,axis] < gt.shape[axis])
        show = np.ones(len(cells),bool)
        show[ok] = ~valid[tuple(adjacent[ok].T)]
        faces.append((show, np.rint(centers[:,None]+offsets).astype(int),
                      [tuple(rgb) for rgb in (RGB*brightness).astype('uint8')]))
    labels = gt[tuple(cells.T)]
    for i in np.argsort(cells @ depth):
        for show, xy, palette in faces:
            if show[i]:
                pen.polygon(xy[i].ravel().tolist(), fill=palette[labels[i]])
    return img.resize((width,height),Image.Resampling.LANCZOS)


def render(scene, index, token, gt):
    if gt.shape != (128,128,15) or gt.dtype != np.uint8 or not np.isin(gt,[0,1,2,3,4,5,255]).all():
        raise ValueError('Expected valid B grid')
    canvas = Image.new('RGB',(1920,1010),BG)
    pen = ImageDraw.Draw(canvas)
    def label(x,y,msg,n=22,color='#d9e9f3'):
        pen.text((x,y),msg,font=font(n),fill=color)
    label(46,30,f'{scene}    /    keyframe {index:02d}',36)
    label(46,90,token,19,'#a5bbce')
    label(975,42,'B    /    CMT-L with manual anchors     +     multi-frame rays',27,'#79dacb')
    label(975,88,'0.4 m voxels     /     51.2 x 51.2 x 6.0 m     /     ego frame',21)
    label(46,152,'Bird’s-eye view    /    +X forward, +Y left',22)
    label(772,152,'Occupied surfaces    /    front of ego vehicle',22)
    tile = Image.fromarray(RGB[project(gt)]).resize((640,640),Image.Resampling.NEAREST)
    canvas.paste(tile,(46,205))
    pen.rectangle((45,204,686,845),outline='#496178')
    canvas.paste(oblique(gt,1110,640),(766,205))
    pen.line((46,877,1874,877),fill='#34495c',width=2)
    for i,(name,c) in enumerate(zip(NAMES,COLORS)):
        x = 46+255*i
        pen.rectangle((x,907,x+18,925),fill=c,outline='#70869a')
        label(x+29,903,name,20)
    occupied = ((gt>0)&(gt<255)).sum()
    label(46,956,f'Occupied   {occupied:,}        Free   {(gt==0).sum():,}        Unknown   {(gt==255).sum():,}',21)
    label(960,958,'BEV takes the top hit, then any free evidence. Unknown remains unobserved.',19,'#a5bbce')
    return canvas


def render_file(path, dst, index=None):
    with np.load(path, allow_pickle=False) as f:
        samples, gt = f['samples'], f['gt']
    if len(gt) != len(samples):
        raise ValueError('Inconsistent target count')
    i = len(gt)//2 if index is None else index
    if not 0 <= i < len(gt):
        raise ValueError('Invalid keyframe index')
    dst.parent.mkdir(exist_ok=True,parents=True)
    scene = next((p.name for p in path.parents if p.name.startswith('scene-')), path.parent.name)
    render(scene, i, str(samples[i]), gt[i]).save(dst)
    return i


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--frame',type=int)
    a = p.parse_args()
    render_file(a.input,a.output,a.frame)
