"""Compare full occupancy with independent LiDAR and radar LOS projections."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from tools.render_scene_gt import font
from tools.render_b_gt import oblique

BG = '#081421'
TEXT = '#edf6fd'
MUTED = '#a2bacb'
MINT = '#72e7d6'
COLORS = ['#081421','#1b4763','#5dbdad','#a2b5ce','#ff924d']
RGB = np.array([list(bytes.fromhex(x[1:])) for x in COLORS],dtype='u1')


def top(gt):
    # Foreground and non-ground obstacles are easier to see over roads.
    result=np.zeros(gt.shape[:2],np.uint8)
    for c,k in [(0,1),(1,2),(2,3),(3,4)]:
        result[(gt==c).any(2)]=k
    return Image.fromarray(RGB[result[::-1,::-1]])


def render(path, tag, dest):
    with np.load(path,allow_pickle=False) as f:
        gt=f['gt'+tag]
        los=f['los'+tag]
        scene,token=f['scene'].item(),f['lidar'].item()
        fov=f['radar_fov'].item()
    width,height=1900,1320
    im=Image.new('RGB',(width,height),BG)
    draw=ImageDraw.Draw(im)
    def txt(x,y,t,sz=20,col=TEXT):
        draw.text((x,y),t,font=font(sz),fill=col)
    pitch=int(tag)/10
    txt(49,32,'nuCraft    /    '+scene+'     ·     '+str(pitch)+' m',38)
    txt(49,93,token+'     /     '+ ' × '.join(map(str,gt.shape))+' voxels',21,MUTED)
    txt(1125,41,'EGO    +X forward ↑      +Y left ←',24,MINT)
    txt(1125,87,'X  0 … 51.2 m      Y  ±25.6 m      Z  −1.8 … 3.8 m',22,MUTED)
    draw.line((48,141,width-48,141),fill='#304456',width=2)
    count=np.count_nonzero((gt>0)&(gt<255))
    for i,(name,mask) in enumerate([('Full geometry',gt!=255),('LiDAR LOS',los&1!=0),
                                    ('Radar LOS   /   5 origins',los&62!=0)]):
        g=np.where(mask,gt,255).astype('u1')
        x=50+i*611
        txt(x,165,name,28)
        n=np.count_nonzero((g>0)&(g<255))
        txt(x,209,f'{n:,} occupied   ·   {100*n/max(1,count):.1f}% of full   ·   {(g==0).sum():,} empty',19,MUTED)
        im.paste(top(g).resize((576,576),Image.Resampling.NEAREST),(x,257))
        draw.rectangle((x-1,256,x+576,833),outline='#45657a',width=2)
        # Map the production IDs to the renderer palette, never to training IDs.
        lut=np.full(256,255,np.uint8)
        lut[[1,2,3]]=[5,1,2]
        im.paste(oblique(lut[g],604,334),(x-14,850))
    draw.line((48,1190,width-48,1190),fill='#304456',width=2)
    for i,title in enumerate(['Unknown / masked','Empty space','Ground','Obstacle','Foreground']):
        x=50+i*362
        draw.rectangle((x,1219,x+19,1238),fill=COLORS[i],outline='#7795a8')
        txt(x+32,1215,title,21)
    txt(50,1265,f'Virtual rays to voxel centres   ·   LiDAR 360°   ·   Radar {fov:g}° per sensor (assumed)   ·   No elevation limit   ·   BEV shows any visible height',21,MUTED)
    dest.parent.mkdir(parents=True,exist_ok=True)
    im.save(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    for t in ['02','04']:
        render(a.path,t,a.out/(a.path.parent.name+'-'+a.path.stem[:8]+'-'+t+'.png'))
