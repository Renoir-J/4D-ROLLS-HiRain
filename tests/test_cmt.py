import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rolls.cmt.encoder import neighbors, sparse_conv, voxelize
from rolls.cmt.model import decode_boxes
from rolls.cmt.tracking import Detection, decode, hidden_interval, match, track
from rolls.multiframe.boxes import Box, Index
from tools.cmt_infer import inputs
from tools.multiframe_fixture import create


def box(x, y=0., name='vehicle.car'):
    return Box(np.array([x, y, .0]), np.eye(3), np.array([2., 4., 1.5]), name)


def det(x, score=.9, y=0.):
    return Detection(box(x, y, 'car'), np.array([2., 0., 0.]), score)


class Operators(unittest.TestCase):
    def test_sparse_equals_dense_at_active_sites(self):
        rng = np.random.default_rng(51)
        shape = (9, 12, 13)
        x = rng.standard_normal((*shape, 2)).astype('f')
        x[rng.random(shape) < .89] = 0
        coords = np.argwhere(np.any(x, axis=-1))
        features = x[tuple(coords.T)]
        for stride, pad, kernel in [((1,1,1),(1,1,1),(3,3,3)), ((2,2,2),(1,1,1),(3,3,3)),
                                    ((2,2,2),(0,1,1),(3,3,3)), ((2,1,1),(0,0,0),(3,1,1))]:
            w = rng.standard_normal((4, *kernel, 2)).astype('f')
            out, size, pairs = neighbors(coords, shape, stride, pad, kernel)
            y = sparse_conv(features, pairs, w, len(out))
            dense = F.conv3d(torch.from_numpy(x).permute(3,0,1,2)[None],
                             torch.from_numpy(w).permute(0,4,1,2,3), stride=stride, padding=pad)
            expected = dense[0].permute(1,2,3,0).numpy()
            self.assertEqual(size, expected.shape[:3])
            if stride[0] == 2:
                np.testing.assert_array_equal(np.argwhere(expected.any(-1)), out)
            np.testing.assert_allclose(y, expected[tuple(out.T)], atol=3e-6)

    def test_voxel_cap_and_order(self):
        pts = np.zeros((13,5), np.float32)
        pts[:,3] = np.arange(len(pts))
        pts[0,0] = 80
        pts[2,1] = 1
        coords, data = voxelize(pts)
        self.assertEqual(len(coords), 2)
        self.assertEqual(data[1,3], 2.)
        self.assertAlmostEqual(data[0,3], (1+sum(range(3,12)))/10, places=5)

    def test_decode_model_layout_and_velocity(self):
        x = decode_boxes(torch.tensor([[1.,2.,np.log(4.)]]),
                         torch.tensor([[np.log(2.),-1.,np.log(1.5)]]),
                         torch.zeros(1,1),torch.tensor([[2.,1.]]))
        world = np.array([[0.,-1,0,10],[1,0,0,20],[0,0,1,0],[0,0,0,1]])
        d = decode([x.tolist()[0]+[.9,0]], ['car'], world)[0]
        np.testing.assert_allclose(d.box.center,[8.,21.,-1.])
        np.testing.assert_allclose(d.box.size,[2.,4.,1.5])
        np.testing.assert_allclose(d.velocity,[-1.,2.,0.])
        np.testing.assert_allclose(d.box.rotation,world[:3,:3])


@unittest.skipUnless(importlib.util.find_spec('nuscenes'), 'install requirements-multiframe.txt')
class Tracking(unittest.TestCase):
    def test_anchors_no_overwrite_and_bias_cancellation(self):
        a = [{'a':box(x)} for x in (0.,.5,1.)]
        d = [[det(x)] for x in (.1,.8,1.1)]
        b, audit = track([0,250000,500000],a,d)
        self.assertIs(b[0]['a'], a[0]['a'])
        self.assertIs(b[2]['a'], a[2]['a'])
        self.assertEqual(audit[1]['a'],'corrected')
        self.assertAlmostEqual(b[1]['a'].center[0], .5+.2*.55*.9)
        np.testing.assert_array_equal(b[1]['a'].size,a[1]['a'].size)

    def test_low_score_drop_crossing_and_class(self):
        a = [{'a':box(x)} for x in (0.,.5,1.)]
        for d in [[],[det(.5,.1)],[det(.5),det(.51)], [det(9.)]]:
            b, _ = track([0,250000,500000],a,[[],d,[]])
            self.assertIs(b[1]['a'], a[1]['a'])
        p = {'a':(box(1.),None), 'b':(box(1.),None)}
        self.assertEqual(match(p,[det(1.)]),{})
        self.assertEqual(match({'a':(box(1.,name='vehicle.truck'),None)},[det(1.)]),{})
        p['b'] = (box(2.),None)
        self.assertEqual(match(p,[det(2.),det(1.)]),{'a':1,'b':0})

    def test_single_sided_with_and_without_evidence(self):
        a = [{'a':box(0.)},{},{},{}]
        b, _ = track([0,100000,300000,500000],a,[[],[det(.2)],[det(.6)],[]])
        self.assertIn('a',b[1])
        self.assertNotIn('a',b[2])
        b, _ = track([0,100000,300000,500000],a,[[],[],[],[]])
        self.assertEqual(b[1],{})

    def test_same_id_gap_requires_detection(self):
        a = [{}, {}, {'a':box(1.)}]
        bridge = [{},{'a':box(.5)},{}]
        b, _ = track([0,250000,500000],a,[[],[],[]],bridge)
        self.assertNotIn('a',b[1])
        b, _ = track([0,250000,500000],a,[[],[det(.6)],[]],bridge)
        self.assertEqual(b[1]['a'].source,'gap')

    def test_hidden_middle_unreadable_and_physical_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create(root)
            book = Index(root/'v1.0-mini',{'scene-0001'})
            fs = book.by_scene['scene-0001']
            pts, h = inputs(book,root,fs,2)
            self.assertEqual(len(h),3)
            np.testing.assert_allclose(np.unique(pts[:,4]), [0,.25,.5])
            np.testing.assert_allclose(np.array(h[-1][-1])[:3,3],[-.8,0.,0.])
            book.tables['sample'].pop(fs[2]['sample_token'])
            a = hidden_interval(book,fs)
            self.assertIn('lost', a[2])
            self.assertAlmostEqual(a[2]['lost'].center[0],10.15)


if __name__ == '__main__':
    unittest.main()
