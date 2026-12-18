"""Regression checks for the standalone report's occupancy data and scoring."""
import base64
import unittest

import numpy as np

from tools.occupancy_audit import layer_counts
from tools.voxel_report import check_counts, curve, encode_grid, occupancy


class ReportTests(unittest.TestCase):
    def test_js_packing_order_and_runs(self):
        shape = (128,128,15)
        gt = np.full(shape,255,np.uint8)
        s1,s2,sem = [np.zeros_like(gt) for _ in range(3)]
        gt[2,7,:6] = np.arange(6)
        s1[5:7,13,:] = 1
        s2[3:109,0,:] = 1
        sem[11,66,:4] = np.arange(4)
        src = iter(base64.b64decode(encode_grid(gt,s1,s2,sem)))
        buf = bytearray()
        for b in src:
            buf.extend([b & 127] * (next(src) if b >= 128 else 1))
        restored = np.frombuffer(buf,np.uint8).reshape(15,128,128).transpose(1,2,0)
        np.testing.assert_array_equal(restored & 7,gt & 7)
        np.testing.assert_array_equal((restored >> 3) & 1,s1)
        np.testing.assert_array_equal((restored >> 4) & 1,s2)
        np.testing.assert_array_equal(restored >> 5,sem)

    def test_unknown_is_separate_from_false_positive(self):
        a = np.array([[[0,1],[4,5],[255,255]]],np.uint8)
        y = np.array([[[3,0],[0,2],[1,0]]],np.uint8)
        cm = layer_counts(a,y)
        np.testing.assert_array_equal(cm,[[0,1],[1,0],[1,1],[1,0]])
        stats = occupancy(a,y>0)
        self.assertEqual(stats,dict(tp=1,fp=1,fn=2,unknown=1,occupied=3,known=4))
        frame = dict(id="unit",sc_iou=.25,false_positive=1,false_negative=2)
        check_counts(stats,frame)
        with self.assertRaises(ValueError):
            check_counts(stats,dict(frame,false_positive=2))

    def test_threshold_sweep_matches_first_maximum(self):
        hist = np.zeros((2,101),int)
        hist[0,5],hist[1,7] = 4,2
        selection = dict(threshold=.06,histogram=hist.tolist(),iou=1.)
        scores = curve(selection)
        self.assertEqual(len(scores),99)
        self.assertEqual(scores[4:8],[1/3,1.,1.,0.])
        with self.assertRaises(ValueError):
            curve(dict(selection,threshold=.07))

    def test_refuse_invalid_labels_and_shapes(self):
        a=np.zeros((3,2,2),np.uint8)
        with self.assertRaises(ValueError):
            encode_grid(a,a,a,a+4)
        with self.assertRaises(ValueError):
            encode_grid(a,a,a,a[:2])
        with self.assertRaises(ValueError):
            layer_counts(a,a[:2])
