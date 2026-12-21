"""nuCraft 0.2 m occupancy in LiDAR coordinates -> ego GT and independent LOS."""
import ctypes as ct
from functools import lru_cache
import hashlib
import lzma
import numpy as np
from rolls.data.nuscenes import RADARS

CHANNELS = ('LIDAR_TOP', *RADARS)
LOW = np.array([0., -25.6, -1.8])
STEP = .2
SHAPE = (256,256,28)
# Include rear sensors and external blockers in the ray volume.
PAD = 20
ORIGIN = LOW - [STEP*PAD,0,0]
PAD_SHAPE = (SHAPE[0]+PAD,*SHAPE[1:])
NATIVE = (40,512,512)
NMIN = np.array([-51.2,-51.2,-5.])
# Local production labels. These are not rolls.supervision.labels internal indices.
MAP = np.array([255]+[3]*8+[2]*5+[3]*10+[1]*4+[2]*3+[255],np.uint8)
RANK = np.zeros(256,np.uint8)
RANK[[2,1,3]] = [1,2,3]
WINNER = np.array([0,2,1,3],np.uint8)


def decode_file(path, digest=None):
    if path.suffix == '.xz':
        payload = lzma.decompress(path.read_bytes())
        volume = np.frombuffer(payload,np.uint8).reshape(NATIVE)
        if volume.max()>32:
            raise ValueError('Unexpected source class')
        coords = np.nonzero(volume)
        ids = volume[coords]-1
        ijk = np.stack(coords[::-1],axis=1)
    else:
        rows = np.fromfile(path,dtype='<i2').reshape(-1,4)
        if (rows<0).any() or (rows >= [40,512,512,32]).any():
            raise ValueError('Bad native indices')
        volume = np.zeros(NATIVE,np.uint8)
        volume[tuple(rows[:,:3].T)] = rows[:,3]+1
        if np.count_nonzero(volume)!=len(rows):
            raise ValueError('Duplicate native coordinates')
        ijk,ids = rows[:,2::-1],rows[:,3].astype(np.uint8)
    sha = hashlib.sha256(volume).hexdigest()
    if digest and sha!=digest:
        raise ValueError('Decoded content mismatch '+path.name)
    return volume,ijk,ids,sha


def project(ijk, ids, lidar):
    # Nearest cell for each occupied native centre. Keep ALL source class bits.
    pos = (NMIN+(ijk+.5)*STEP) @ lidar[:3,:3].T + lidar[:3,3]
    idx = np.floor((pos-ORIGIN)/STEP).astype(np.int32)
    ok = ((idx>=0)&(idx<PAD_SHAPE)).all(1)
    index = tuple(idx[ok].T)
    bits = np.zeros(PAD_SHAPE,np.uint32)
    np.bitwise_or.at(bits,index,np.left_shift(np.uint32(1),ids[ok].astype(np.uint32)))
    ranks = np.zeros(PAD_SHAPE,np.uint8)
    np.maximum.at(ranks,index,RANK[MAP[ids[ok]]])
    labels = WINNER[ranks]
    # An empty cell is supported only if every corner lies inside the source.
    R = lidar[:3,:3]
    half = np.abs(R).sum(0)*.5
    outside = np.zeros(PAD_SHAPE,bool)
    x,y,z = np.ogrid[:PAD_SHAPE[0],:PAD_SHAPE[1],:PAD_SHAPE[2]]
    offset = ((ORIGIN+.5*STEP-lidar[:3,3])@R-NMIN)/STEP
    for a,extent in enumerate(NATIVE[::-1]):
        u = x*R[0,a]+y*R[1,a]+z*R[2,a]+offset[a]
        outside |= (u<half[a]-1e-7)|(u>extent-half[a]+1e-7)
    labels[(labels==0)&(outside|(bits!=0))]=255
    return labels,bits


@lru_cache(maxsize=2)
def library(path):
    lib = ct.CDLL(str(path))
    lib.sight.argtypes = [ct.c_void_p]+[ct.c_int]*4+[ct.c_void_p,ct.c_int,ct.c_void_p]
    lib.sight.restype = ct.c_int
    return lib


def visibility(labels, sensors, path, first=0):
    """Each row contains origin in grid units, unit XY axis and cos(half FOV)."""
    grid = np.ascontiguousarray(labels,dtype=np.uint8)
    spec = np.ascontiguousarray(sensors,dtype=np.float64)
    if (spec.ndim!=2 or spec.shape[1]!=6 or not 1<=len(spec)<=8 or not np.isfinite(spec).all()
            or grid.ndim!=3 or not 0<=first<grid.shape[0]):
        raise ValueError('Invalid LOS request')
    mask = np.zeros_like(grid)
    if library(path).sight(grid.ctypes.data,*grid.shape,first,spec.ctypes.data,len(spec),mask.ctypes.data):
        raise ValueError('Origin outside padded volume')
    return mask


def sensor_rows(transforms, radar_fov=120):
    if not 0<radar_fov<=360:
        raise ValueError('Invalid horizontal FOV')
    axis = transforms[:,:2,0].copy()
    axis /= np.linalg.norm(axis,axis=1)[:,None]
    cos = np.full(len(axis),np.cos(np.deg2rad(radar_fov/2)))
    cos[0]=-1
    return np.column_stack(((transforms[:,:3,3]-ORIGIN)/STEP,axis,cos))


def coarse(labels,bits,mask):
    # Free requires all eight free, observed by the same sensor. For an
    # occupied winner at least one child with that label must be visible.
    children = [(slice(i,None,2),slice(j,None,2),slice(k,None,2))
                for i,j,k in np.ndindex(2,2,2)]
    rank = np.maximum.reduce([RANK[labels[c]] for c in children])
    gt = WINNER[rank]
    gt[(rank==0)&np.logical_or.reduce([labels[c]==255 for c in children])] = 255
    occupied = np.bitwise_or.reduce([np.where(labels[c]==gt,mask[c],np.uint8(0)) for c in children])
    free = np.bitwise_and.reduce([mask[c] for c in children])
    los = np.where(gt==0,free,occupied)
    los[gt==255]=0
    return gt,np.bitwise_or.reduce([bits[c] for c in children]),los


def valid_origins(labels,rows):
    cells=np.floor(rows[:,:3]).astype(int)
    if not ((cells>=0)&(cells<labels.shape)).all():
        raise ValueError('Sensor outside padded volume')
    return labels[tuple(cells.T)]==0


def generate(ijk, ids, transforms, path, radar_fov=120):
    labels,bits = project(ijk,ids,transforms[0])
    rows = sensor_rows(transforms,radar_fov)
    valid = valid_origins(labels,rows)
    mask = visibility(labels,rows,path,first=PAD)
    # A ray starting in a labelled solid has no interpretable first hit.
    mask &= np.uint8(sum(1<<i for i,ok in enumerate(valid) if ok))
    fine = labels[PAD:],bits[PAD:],mask[PAD:]
    return valid,(fine,coarse(*fine))
