import hashlib
import lzma
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np

from rolls.multiframe.nucraft import (coarse, decode_file, MAP, NATIVE, NMIN,
                                      project, visibility, PAD, sensor_rows)


class TestLOS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root=Path(tmp.name)
        cls.lib=cls.root/'los.so'
        subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',
                        'rolls/multiframe/los.cpp','-o',str(cls.lib)],check=True)

    def test_first_hit_and_other_origin(self):
        g=np.zeros((8,1,1),'u1')
        g[3]=2
        g[5]=3
        before=g.copy()
        mask=visibility(g,[[.5,.5,.5,1,0,-1],[7.5,.5,.5,-1,0,-1]],self.lib)
        np.testing.assert_array_equal(mask.ravel(),[1,1,1,1,0,2,2,2])
        np.testing.assert_array_equal(g,before)
        g[2]=255
        self.assertEqual(visibility(g,[[.5,.5,.5,1,0,-1]],self.lib).sum(),2)

    def test_blocker_outside_crop_and_fov(self):
        g=np.zeros((7,3,1),'u1')
        g[1]=2
        m=visibility(g,[[.5,1.5,.5,1,0,.5]],self.lib,first=2)
        self.assertFalse(m[2:].any())
        g[1]=0
        m=visibility(g,[[3.5,1.5,.5,1,0,.5]],self.lib)
        self.assertFalse(m[:3].any())
        self.assertTrue(m[4:].all())
        with self.assertRaises(ValueError):
            visibility(g,[[-1,1,0,1,0,-1]],self.lib)

    def test_occupied_origin_does_not_create_visibility(self):
        from rolls.multiframe.nucraft import generate
        transforms=np.stack([np.eye(4),np.eye(4)])
        transforms[1,0,3]=1
        valid,((g,bits,m),(_,_,coarse_mask))=generate(
            np.array([[256,256,25]]),np.array([17]),transforms,self.lib)
        self.assertEqual(valid.tolist(),[False,True])
        self.assertEqual(g[0,128,9],3)
        self.assertEqual(bits[0,128,9],1<<17)
        self.assertFalse(np.any(m&1))
        self.assertFalse(np.any(coarse_mask&1))
        self.assertTrue(np.any(m&2))

    def test_grazing_first_hit(self):
        g=np.zeros((10,2,1),'u1')
        g[:,0]=1
        # A shallow ray aimed beyond cell 4 enters the road at 4.
        m=visibility(g,[[.5,1.5,.5,1,0,-1]],self.lib)
        self.assertTrue(m[4,0,0])
        self.assertFalse(m[9,0,0])

    def test_coarse_winner_must_be_visible(self):
        g=np.zeros((2,2,2),'u1')
        m=np.full_like(g,3)
        bits=np.zeros(g.shape,'u4')
        g[0,0]=[2,1]
        bits[0,0]=[1<<28,1<<24]
        m[0,0,1]=2
        c,s,v=coarse(g,bits,m)
        self.assertEqual((c.item(),s.item(),v.item()),(1,(1<<28)|(1<<24),2))
        g[1,0,0]=3
        m[1,0,0]=0
        c,_,v=coarse(g,bits,m)
        self.assertEqual((c.item(),v.item()),(3,0))
        g[:]=0
        self.assertEqual(coarse(g,bits,m)[2].item(),0)
        g[1,0,0]=255
        self.assertEqual(coarse(g,bits,m)[0].item(),255)

    def test_orientation_mapping_and_support(self):
        xyz=np.array([[256,256,25],[257,256,25],[258,256,25],[259,256,25]])
        g,b=project(xyz,np.array([24,17,30,0]),np.eye(4))
        np.testing.assert_array_equal(g[PAD:PAD+4,128,9],[1,3,2,255])
        self.assertEqual(b[PAD,128,9],1<<24)
        self.assertTrue((g[:,:,24:]==255).all())
        self.assertEqual(MAP[31],255)
        np.testing.assert_allclose(NMIN+(xyz[0]+.5)*.2,[.1,.1,.1])
        T=np.stack([np.eye(4)]*2)
        T[1,0,3]=1
        r=sensor_rows(T)
        np.testing.assert_allclose(r[1,:3]-r[0,:3],[5,0,0])

    def test_lossless_source_and_zero_class(self):
        raw=self.root/'t.bin'
        np.array([[25,250,260,0],[20,400,100,17]],'<i2').tofile(raw)
        arr,idx,y,sha=decode_file(raw)
        self.assertEqual(arr.shape,NATIVE)
        self.assertEqual(arr[25,250,260],1)
        self.assertEqual(idx[0].tolist(),[260,250,25])
        packed=raw.with_suffix('.xz')
        packed.write_bytes(lzma.compress(arr.tobytes(),preset=1))
        self.assertEqual(decode_file(packed,sha)[3],sha)
        with self.assertRaises(ValueError):
            decode_file(packed,hashlib.sha256(b'').hexdigest())
        np.array([[40,0,0,1]],'<i2').tofile(raw)
        with self.assertRaises(ValueError):
            decode_file(raw)
