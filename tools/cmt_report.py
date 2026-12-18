"""Render a real sweep overlay and the largest two-anchor correction per scene."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from nuscenes.utils.splits import mini_val

from rolls.common import read_json, write
from rolls.multiframe.boxes import Index
from tools.cmt_compare import metrics

BLUE, RED, WHITE = '#67d7ee', '#ffa563', '#e5eff5'


def render(book, root, folder, result, dst):
    name = result['protocol']['scene']
    rows = read_json(folder/'tracks.json')
    choices = [(np.linalg.norm(np.subtract(r['A'][k]['center'], r['B'][k]['center'])), i, k)
               for i, r in enumerate(rows) for k, v in r['audit'].items() if v == 'corrected']
    if not choices:
        return None
    delta, i, key = max(choices)
    lo = max(j for j in range(i) if rows[j]['key'])
    hi = min(j for j in range(i+1,len(rows)) if rows[j]['key'])
    t = rows[i]
    box = t['A'][key]
    origin = np.array(box['center'])
    r = np.array(box['rotation'])
    def project(x):
        return ((x-origin) @ r)[..., :2]
    frame = book.get('sample_data', t['lidar'])
    mat = book.world(frame)
    pts = np.fromfile(root/frame['filename'], '<f4').reshape(-1,5)
    pts = (pts[:, :3] @ mat[:3,:3].T+mat[:3,3]-origin) @ r
    pts = pts[np.abs(pts[:,2]) <= box['wlh'][2]*.6]
    canvas = Image.new('RGB',(1740,870),'#091623')
    pen = ImageDraw.Draw(canvas)

    def text(x,y,msg,sz=22,col=WHITE):
        for f in ['DejaVuSans.ttf','/System/Library/Fonts/Supplemental/Arial.ttf']:
            try:
                font = ImageFont.truetype(f,sz)
                break
            except OSError:
                font = ImageFont.load_default()
        pen.text((x,y),msg,fill=col,font=font)

    text(42,28,f"{name}    /    {box['name']}    /    {key[:12]}",34)
    text(42,88,f"Maximum XY correction in this window     {delta*100:.1f} cm     |     {t['lidar']}",21,'#a5bbce')
    text(44,150,'A    Devkit interpolation',24,BLUE)
    text(397,150,'B    CMT-L + GT anchors',24,RED)
    text(912,150,'Center trajectory    /    fixed endpoints in white',24)
    width = max(box['wlh'][:2])*1.9
    tracks = {tag: project(np.array([row[tag][key]['center'] for row in rows[lo:hi+1]])) for tag in 'AB'}
    for panel in range(2):
        x0 = 44+860*panel
        scale = 760/width if not panel else 540/max(.75, np.ptp(np.vstack(list(tracks.values())), axis=0).max()*1.3)
        center = np.zeros(2) if not panel else tracks['A'].mean(0)
        def px(v):
            return tuple((np.array([x0+393,460])+(v-center)*np.array([scale,-scale])).tolist())
        pen.rectangle((x0,202,x0+786,718),fill='#102436',outline='#38536c')
        def point(v, rad, color):
            x,y = px(v)
            pen.ellipse([x-rad,y-rad,x+rad,y+rad],fill=color)
        if not panel:
            for v in pts[:, :2]:
                x,y = px(v)
                if x0+5 < x < x0+780 and 207 < y < 712:
                    point(v,3,'#8eacba')
            for tag,col in [('A',BLUE),('B',RED)]:
                b = t[tag][key]
                w,l,_ = b['wlh']
                corners = np.array([[l,w,0],[l,-w,0],[-l,-w,0],[-l,w,0],[l,w,0]])/2
                vertices = project(corners @ np.array(b['rotation']).T+b['center'])
                pen.line([px(v) for v in vertices],fill=col,width=4)
                point(project(np.array(b['center'])),6,col)
        else:
            for tag,col in [('A',BLUE),('B',RED)]:
                pen.line([px(v) for v in tracks[tag]],fill=col,width=4)
                for j,v in enumerate(tracks[tag]):
                    point(v,8 if j in (0,hi-lo) else 5, WHITE if j in (0,hi-lo) else col)
            point(tracks['B'][i-lo],10,RED)
        length = next(x for x in (5,2,1,.5,.2,.1,.05) if x*scale<190)
        pen.line((x0+22,687,x0+22+scale*length,687),WHITE,width=4)
        text(x0+22,650,f'{length:g} m',18)
    text(44,751,'Measured returns within the height slice. Local +X points right.',20)
    text(910,751,f"{hi-lo-1} sweeps between manual boxes. Large orange dot marks selected sweep.",19)
    text(44,807,'Illustration of the largest adjustment, not an accuracy measurement. No manual annotation at this sweep.',20,'#a5bbce')
    canvas.save(dst/(name+'.png'))
    return dict(lidar=t['lidar'], instance=key, displacement_m=float(delta))


def render_delta(path, result, dst):
    from rolls.common import file_hash
    from tools.render_scene_gt import project, COLORS, font
    volumes = []
    samples = None
    for tag in 'AB':
        npz = path/(tag+'.npz')
        if file_hash(npz) != result['gt'][tag+'_sha256']:
            raise ValueError('Changed grid archive')
        with np.load(npz) as f:
            if samples is not None:
                np.testing.assert_array_equal(samples, f['samples'])
            samples = f['samples']
            volumes.append(f['gt'])
    x, y = volumes
    i = int((x != y).sum((1,2,3)).argmax())
    a, b = x[i], y[i]
    occ = lambda g: (g != 255) & (g > 0)
    palette = np.array([list(bytes.fromhex(h[1:])) for h in COLORS],np.uint8)
    delta = np.zeros((*a.shape[:2],3),np.uint8)
    delta[:] = [13,30,46]
    delta[occ(a).any(2)] = [56,78,97]
    delta[(a != b).any(2)] = [209,211,219]
    lost = (occ(a) & ~occ(b))
    added = (occ(b) & ~occ(a))
    delta[lost.any(2)] = [103,215,238]
    delta[added.any(2)] = [255,165,99]
    canvas = Image.new('RGB',(1664,750),'#091623')
    pen = ImageDraw.Draw(canvas)
    def label(x,y,msg,sz,col=WHITE):
        pen.text((x,y),msg,font=font(sz),fill=col)
    label(32,20,result['protocol']['scene']+'    /    '+samples[i]+'    /    most changed target',28)
    panels = [('A    Interpolation',palette[project(a)]),('B    CMT-L + anchors',palette[project(b)]),
              ('3D changes by column',delta[::-1,::-1])]
    for j,(title,arr) in enumerate(panels):
        left = 32+544*j
        label(left,83,title,24)
        canvas.paste(Image.fromarray(arr).resize((512,512),Image.Resampling.NEAREST),(left,130))
        pen.rectangle((left-1,129,left+512,642),outline='#39586a')
    label(32,668,'0.4 m    /    +X forward, +Y left    /    orange foreground    /    same rays and anchors',20)
    label(32,706,'Example chosen by voxel change count. Extra occupancy does not imply better accuracy.',18,'#a5bbce')
    label(1120,660,f"Occupied only in A    {lost.sum()}",20,BLUE)
    label(1120,689,f"Occupied only in B    {added.sum()}",20,RED)
    label(1120,718,f"All changed voxels    {(a != b).sum()}    (other in grey)",17)
    canvas.save(dst/(result['protocol']['scene']+'-gt.png'))


def summarize(records):
    d = {}
    for field in ['tracks','residual','gt']:
        total = Counter()
        for row, _ in records:
            total.update({k:v for k,v in row[field].items() if isinstance(v,int)})
        d[field] = dict(total)
    d['holdout'] = metrics([e for _, rows in records for e in rows])
    d['scans'] = sum(row['scans'] for row,_ in records)
    d['keyframes'] = sum(row['targets'] for row,_ in records)
    return d


def run(root, folders, dst):
    dst.mkdir(parents=True, exist_ok=True)
    data = {}
    panels = {}
    for path in folders:
        result = read_json(path/'comparison.json')
        cfg = result['protocol']
        name = cfg['scene']
        if name in data or cfg['version'] != 'v1.0-mini':
            raise ValueError('Expected one comparison per mini scene')
        book = Index(root/cfg['version'], {name})
        panels[name] = render(book,root,path,result,dst)
        render_delta(path,result,dst)
        data[name] = (result,read_json(path/'holdout.json'))
    write(dst/'summary.json', dict(all=summarize(data.values()), panels=panels,
          mini_val=summarize([v for k,v in data.items() if k in mini_val]),
          scenes={k:v[0] for k,v in data.items()}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('comparisons',type=Path,nargs='+')
    a = p.parse_args()
    run(a.root,a.comparisons,a.out)
