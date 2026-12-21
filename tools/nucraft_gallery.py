"""Recheck the exported frames and render a self-contained comparison gallery."""
import argparse
import base64
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
from rolls.multiframe.nucraft import coarse, CHANNELS, RANK, MAP, WINNER
from tools.render_nucraft import render


def check(folder, r):
    path=folder/r['scene']/(r['lidar']+'.npz')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=r['sha256']:
        raise ValueError('Hash mismatch '+str(path))
    with np.load(path,allow_pickle=False) as data:
        if (data['sample'].item()!=r['sample'] or data['lidar'].item()!=r['lidar']
                or data['channels'].tolist()!=list(CHANNELS)):
            raise ValueError('Metadata mismatch')
        invalid=sum(1<<i for i,ok in enumerate(data['origin_valid']) if not ok)
        if np.any(data['los02']&invalid) or data['origin_valid'].tolist()!=r['origin_valid']:
            raise ValueError('Invalid origin contributed evidence')
        fine=tuple(data[k+'02'] for k in ['gt','semantic_bits','los'])
        rough=tuple(data[k+'04'] for k in ['gt','semantic_bits','los'])
        if (fine[0].shape!=(256,256,28) or rough[0].shape!=(128,128,14) or
                not all(np.array_equal(x,y) for x,y in zip(coarse(*fine),rough))):
            raise ValueError('Wrong resolution or pooling')
        for gt,bits,los in [fine,rough]:
            occ=(gt>0)&(gt<255)
            if (not np.array_equal(occ,(bits&0x7ffffffe)!=0) or np.any(los[gt==255]) or
                    np.any(los>=64) or np.any(bits[gt==0])):
                raise ValueError('Visibility or source occupancy mismatch')
            b=bits[occ]
            rank=np.zeros(b.shape,'u1')
            for c in range(1,31):
                rank=np.maximum(rank,((b>>c)&1).astype('u1')*RANK[MAP[c]])
            if not np.array_equal(WINNER[rank],gt[occ]):
                raise ValueError('Priority mismatch')
    return path


def gallery(folder, dest, partial=False):
    dest.mkdir(parents=True,exist_ok=True)
    name='partial.json' if partial else 'manifest.json'
    meta=json.loads((folder/name).read_text())
    records=meta['records']
    if not partial and (len(records)!=404 or meta['status']!='complete'):
        raise ValueError('Missing mini records')
    if not all(len({r[k] for r in records})==len(records) for k in ('lidar','sample')):
        raise ValueError('Duplicate frame')
    by_scene=defaultdict(list)
    inputs=[]
    for r in records:
        path=check(folder,r)
        inputs.append(path)
        by_scene[r['scene']].append(path)
    views=[]
    for scene,files in sorted(by_scene.items()):
        for path in (files if partial and len(records)<=24 else [files[len(files)//2]]):
            view=dict(name=scene+'  /  '+path.stem[:8])
            for tag in ('02','04'):
                file=dest/'render'/(scene+'-'+path.stem[:8]+'-'+tag+'.png')
                render(path,tag,file)
                view[tag]=base64.b64encode(file.read_bytes()).decode()
            views.append(view)
    viewfile=dest/'compare.html'
    viewfile.write_text(HTML.replace('@@DATA@@',json.dumps(views)).replace('@@N@@',str(len(records))))
    archive=dest/('pilot.zip' if partial else 'mini-404.zip')
    tmp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in inputs:
            z.write(p,str(p.relative_to(folder)))
        z.write(folder/name,name)
        z.write('docs/nucraft-los.md','README.md')
        z.write(viewfile,'compare.html')
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() or len(z.namelist())!=len(inputs)+3:
            raise ValueError('Bad bundle')
    tmp.replace(archive)
    print('Verified',len(records),'frames',len(views),'render pairs',archive,hashlib.sha256(archive.read_bytes()).hexdigest())


HTML="""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>nuCraft · 几何可见性对照</title>
<style>body{margin:0;background:#081421;color:#e5edf5;font:16px system-ui}main{max-width:1680px;margin:auto;padding:1.4vw}
header,nav{display:flex;gap:12px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
h1{font-size:21px}button,select{font:inherit;border-radius:7px;padding:7px 13px;color:inherit;background:#142638;border:1px solid #395168;cursor:pointer}
button.on{background:#72e7d6;color:#081421}img{width:100%;display:block}p{color:#adbdcc;font-size:14px;line-height:1.6;margin:10px 0 0}
</style><main><header><h1>nuCraft　几何可见性对照</h1><nav><button id="prev">←</button><select id="frame"></select>
<button id="next">→</button><button id="fine">0.2 m</button><button id="rough">0.4 m</button></nav></header>
<p>本批已校验 @@N@@ 帧。左右键切换示例，空格切换分辨率。三列依次为完整占用、LiDAR 几何可见、五路雷达几何可见并集。可见性使用虚拟射线，不能表示实测探测率。</p>
<img id="plot" alt="BEV 与三维视角的占用和遮挡差异"></main><script>
const rows=@@DATA@@,pick=document.getElementById('frame');let scale='02';
rows.forEach((r,i)=>pick.add(new Option(r.name,i)));
function draw(){document.getElementById('plot').src='data:image/png;base64,'+rows[pick.selectedIndex][scale];
fine.classList.toggle('on',scale==='02');rough.classList.toggle('on',scale==='04')}
function move(d){pick.selectedIndex=(pick.selectedIndex+d+rows.length)%rows.length;draw()}
prev.onclick=()=>move(-1);next.onclick=()=>move(1);pick.onchange=draw;
fine.onclick=()=>{scale='02';draw()};rough.onclick=()=>{scale='04';draw()};
document.onkeydown=e=>{if(e.target===pick)return;if(e.key==='ArrowLeft')move(-1);if(e.key==='ArrowRight')move(1);
if(e.code==='Space'){e.preventDefault();scale=scale==='02'?'04':'02';draw()}};draw()</script></html>"""


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    gallery(args.folder,args.dest,args.partial)
