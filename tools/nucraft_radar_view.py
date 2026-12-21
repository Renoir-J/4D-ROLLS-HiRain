"""Offline, frame-aligned nuCraft LOS and 51.2/102.4 m Radar PCD comparison."""
import argparse
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def atlas(data):
    # X increases to the right, Y up. Store two resolutions as lossless indexed rasters.
    sheet = Image.new('P',(3*256,384))
    sheet.putpalette([8,20,33,22,46,66,49,104,103,114,133,155,203,99,53])
    for tag, y in [('02',0),('04',256)]:
        gt = data['gt'+tag]
        mask = data['los'+tag]
        for i, valid in enumerate((gt!=255, (mask&1)!=0, (mask&62)!=0)):
            tile = np.zeros(gt.shape[:2],'u1')
            for c in range(4):
                tile[((gt==c)&valid).any(2)] = c+1
            sheet.paste(Image.fromarray(tile.T[::-1],mode='P'),(i*len(gt),y))
    buffer = io.BytesIO()
    sheet.save(buffer,format='PNG',bits=4)
    return base64.b64encode(buffer.getvalue()).decode()


def build(gt_dir, pcd, out):
    manifest=json.loads((gt_dir/'manifest.json').read_text())
    records={r['lidar']:r for r in manifest['records']}
    rows=[]
    with (pcd/'frames.csv').open() as f:
        for r in csv.DictReader(f):
            key=r['lidar']
            rec=records.pop(key)
            assert rec['sample']==r['token'] and rec['scene']==r['scene']
            cloud,short=[np.loadtxt(pcd/r[k],skiprows=11,ndmin=2,dtype=np.float32)
                         for k in ('before_102.4m','after_51.2m')]
            assert len(cloud)==int(r['before_102.4m_points']) and len(short)==int(r['after_51.2m_points'])
            assert ((cloud>=[0,-25.6,-1.8])&(cloud<[102.4,25.6,3.8])).all()
            assert np.array_equal(cloud[cloud[:,0]<51.2],short)
            with np.load(gt_dir/rec['scene']/(key+'.npz'),allow_pickle=False) as data:
                assert data['sample'].item()==r['token'] and data['lidar'].item()==key
                rows.append(dict(scene=r['scene'],frame=int(r['index']),token=key,
                                 points=cloud[:,:2].tolist(),near=len(short),image=atlas(data),
                                 invalid=[str(c) for c,v in zip(data['channels'],data['origin_valid']) if not v]))
    assert len(rows)==404 and not records
    tmp=out.with_suffix('.tmp')
    tmp.write_text(HTML.replace('@@DATA@@',json.dumps(rows,separators=(',',':'))))
    tmp.replace(out)
    print('Matched',len(rows),'PCD pairs, points',sum(len(r['points']) for r in rows),
          'retained',sum(r['near'] for r in rows))


HTML="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>nuScenes mini | Radar × nuCraft</title>
<style>
*{box-sizing:border-box}body{background:#081421;color:#e9eff5;font:15px system-ui;margin:0}
main{max-width:1460px;margin:auto;padding:20px 3%}h1{font-size:23px;margin:0}header,nav,footer{display:flex;flex-wrap:wrap;gap:12px;align-items:center}
header{justify-content:space-between}nav{margin:16px 0 12px}select,button{padding:8px 11px;border-radius:7px;background:#142638;color:inherit;font:inherit;border:1px solid #3a566e;cursor:pointer}
canvas{width:100%;border:1px solid #395469;border-radius:9px}input[type=range]{flex:1;min-width:130px;accent-color:#59e2ca}
footer,p{color:#a6bcd0;font-size:14px;line-height:1.6}footer{margin:10px 0}b{font-size:17px}#warn{color:#f9b273}
mark{background:transparent;color:#70efce}#lost{color:#ffd15a}i{display:inline-block;vertical-align:middle;width:13px;height:13px;margin-right:6px;border-radius:2px}
</style><main><header><h1>Radar × nuCraft　同帧量程对照</h1><b id="totals"></b></header>
<nav><select id="scene"></select><button id="prev">←</button><input id="seek" type="range" min="0" max="403" value="0">
<button id="next">→</button><span id="num"></span><select id="grid"><option>0.2 m</option><option>0.4 m</option></select>
<select id="mode"><option>完整 GT</option><option>LiDAR LOS</option><option>Radar LOS 并集</option></select>
<label><input id="crop" type="checkbox">裁至 51.2 m</label></nav>
<canvas id="plot" width="2048" height="1024"></canvas>
<footer><mark>● 保留点</mark><span id="lost">● 裁掉的点</span><span><i style="background:#316867"></i>地面</span>
<span><i style="background:#72859b"></i>障碍物</span><span><i style="background:#cb6335"></i>前景</span>
<span><i style="background:#162e42"></i>空闲</span>深色为未知或不可见　　+X 向右，+Y 向上</footer>
<div id="warn"></div><p id="info"></p>
<p>右半区超出 GT 范围，保留雷达点作上下文。虚拟射线按标定位置计算，雷达水平视场假设为 120°。图上雷达点仅投影 XY，不能据此判断物体高度或可见性真值。</p></main>
<script>
const rows=@@DATA@@,el=id=>document.getElementById(id),sel=el('scene'),seek=el('seek'),g=el('plot').getContext('2d');
for(let name of new Set(rows.map(x=>x.scene)))sel.add(new Option(name,name));
let version=0;
function draw(){
 const v=++version,r=rows[+seek.value],n=r.points.length,far=n-r.near,s=el('grid').selectedIndex?128:256;
 sel.value=r.scene;el('num').textContent='#'+String(r.frame).padStart(3,'0')+'　'+(+seek.value+1)+'/404';
 el('totals').textContent=n+' 点 → '+r.near+' 点　减少 '+far+' 点 ('+(100*far/n).toFixed(1)+'%)';
 el('info').textContent='LIDAR_TOP　'+r.token;
 el('warn').textContent=r.invalid.length?'原点落入重建几何，停用对应 LOS　'+r.invalid.join(' / '):'';
 const a=new Image();a.onload=()=>{
 if(v!==version)return;
 g.imageSmoothingEnabled=false;g.fillStyle='#0f1e2c';g.fillRect(0,0,2048,1024);
 g.drawImage(a,s*el('mode').selectedIndex,s===256?0:256,s,s,0,0,1024,1024);
 g.strokeStyle='#8196a34d';g.lineWidth=1.6;g.beginPath();
 for(let i=0;i<=2048;i+=256){g.moveTo(i,0);g.lineTo(i,1024);g.moveTo(0,i);g.lineTo(2048,i)}g.stroke();
 g.strokeStyle='#eee5c6';g.setLineDash([12,11]);g.beginPath();g.moveTo(1024,0);g.lineTo(1024,1024);g.stroke();g.setLineDash([]);
 g.font='bold 27px system-ui';g.fillStyle='#e0eaf5';g.fillText('0 m',12,40);g.fillText('51.2 m',1046,40);
 g.fillText('102.4 m',1900,40);g.fillStyle='#93aabe';g.fillText('无 GT 覆盖',1450,975);
 for(const [x,y] of r.points){
 const far=x>=51.2;if(far&&el('crop').checked)continue;
 g.fillStyle=far?'#ffd15a':'#62ffda';g.beginPath();g.arc(x*20,512-y*20,6.8,0,Math.PI*2);
 g.strokeStyle='#051720';g.lineWidth=2.5;g.stroke();g.fill()}
 };a.src='data:image/png;base64,'+r.image;
}
function move(n){seek.value=(+seek.value+n+rows.length)%rows.length;draw()}
el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);
sel.onchange=()=>{seek.value=rows.findIndex(x=>x.scene===sel.value);draw()};
for(const k of ['seek','grid','mode','crop'])el(k).oninput=draw;
document.onkeydown=e=>{if(['SELECT','INPUT'].includes(e.target.tagName))return;
 if(e.key==='ArrowLeft')move(-1);if(e.key==='ArrowRight')move(1)};
seek.value=rows.findIndex(x=>x.scene==='scene-0655'&&x.frame===34);draw();
</script></html>"""


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('gt_dir','pcd','out'):
        p.add_argument(name,type=Path)
    build(**vars(p.parse_args()))
