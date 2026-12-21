import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rolls.common import config
from rolls.data.hirain import Dataset, batch_points, pcd, radar_only
from rolls.data.nuscenes import observed_gt
from rolls.data.transforms import Grid, aligned, apply, rae, transform
from rolls.eval.geometry import aggregate, chamfer, render
from rolls.eval.ssc import Metrics, counts, summarize, windows
from rolls.models.heads import probabilities
from rolls.models.query import sample
from rolls.models.tpv import TPV


class Sensors(unittest.TestCase):
    def setUp(self):
        self.cfg = config("configs/base.json")
        self.g = Grid(**self.cfg["grid"])
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_xyz_roundtrip_and_order(self):
        ids = np.array([[0, 0, 0], [255, 127, 13], [15, 54, 7]])
        np.testing.assert_equal(self.g.index(self.g.xyz(ids)), ids)
        np.testing.assert_allclose(self.g.centres(torch.tensor([0, self.g.count-1])), self.g.xyz(ids[:2]), atol=1e-5)
        self.assertFalse(self.g.valid(self.g.index([[102.4, 0, 0]]))[0])

    def test_rae_and_motion(self):
        xyz = rae(np.array([1]), np.array([90]), np.array([0]), "deg")
        np.testing.assert_allclose(xyz, [[0, 1, 0]], atol=1e-6)
        pose = np.eye(4)
        pose[0, 3] = 3
        mat = aligned(dict(radar_to_ego=np.eye(4), world_from_ref=pose, world_from_radar=np.eye(4)), "radar")
        np.testing.assert_allclose(apply(xyz, mat), [[-3, 1, 0]])
        with self.assertRaises(ValueError):
            transform(np.diag([-1, 1, 1, 1]))
        with self.assertRaises(ValueError):
            aligned(dict(radar_ns=1, ref_ns=0, radar_to_ego=pose), "radar")

    def test_radar_only_json(self):
        pts = [[1, 2, 1, 1], [1, 2, 3, 0], [-1, 0, 0, 1]]
        (self.root/"radar.json").write_text(json.dumps({"fields": ["x", "y", "z", "valid"], "points": pts}))
        rec = dict(radar="radar.json", radar_ns=1, ref_ns=1, radar_to_ego=np.eye(4), gt="missing", lidar="missing")
        np.testing.assert_equal(radar_only(self.root, rec, self.cfg), [[1, 2, 1]])

    def test_pcd(self):
        header = b"FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nPOINTS 1\nDATA "
        p = self.root/"a.pcd"
        for data in [b"ascii\n1 2 3\n", b"binary\n"+np.array([1, 2, 3], "<f4").tobytes()]:
            p.write_bytes(header+data)
            self.assertEqual(pcd(p)["y"][0], 2)

    def test_split_leakage(self):
        row = dict(id="a", clip="bad", radar="r", radar_ns=1, ref_ns=1,
                   radar_to_ego=np.eye(4).tolist(), split="train")
        p = self.root/"rows"
        p.write_text(json.dumps(row)+"\n"+json.dumps(dict(row, id="b", radar="r2", split="val")))
        with self.assertRaisesRegex(ValueError, "leakage"):
            Dataset(p, self.cfg)

    def test_occlusion(self):
        pts = np.array([[4.2, 0, 0]], np.float32)
        y = observed_gt(pts, np.zeros(3), np.array([17]), self.g)
        self.assertEqual(y[tuple(self.g.index([4.2, 0, 0]))], 2)
        self.assertEqual(y[tuple(self.g.index([5., 0, 0]))], 255)
        self.assertEqual(y[tuple(self.g.index([2., 0, 0]))], 0)
        self.assertEqual(y[tuple(self.g.index([2., 1., 0]))], 255)



class Network(unittest.TestCase):
    def test_logits(self):
        x = torch.randn(3, 15, 4)
        p = probabilities(x)
        torch.testing.assert_close(p.sum(-1), torch.ones(3, 15))
        torch.testing.assert_close(1-p[..., 0], x[..., 0].sigmoid())

    def test_sampling_axes(self):
        m = torch.arange(6).view(1, 1, 2, 3)
        u = torch.tensor([[[.5, -2/3, 0], [-.5, 2/3, 0]]])
        torch.testing.assert_close(sample(m, u, (0, 1)).flatten(), torch.tensor([3., 2.]))

    def test_batch_empty_and_chunks(self):
        cfg = config("configs/debug.json")
        cfg["grid"] = dict(lower=[0, 0, 0], shape=[8, 6, 5], size=.4)
        net = TPV(cfg).eval()
        data = batch_points([np.zeros((0, 3), np.float32), np.ones((1, 3), np.float32)], "cpu")
        with torch.no_grad():
            a = net.predict(*data, 999)
            b = net.predict(*data, 17)
        self.assertEqual(a.shape, (2, 4, 8, 6, 5))
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a.sum(1), torch.ones_like(a[:, 0]))



class Evaluation(unittest.TestCase):
    def test_occupied_confusion(self):
        m = Metrics(Grid((0, 0, 0), (5, 1, 1), .4))
        y = np.array([0, 1, 2, 3, 255])[:, None, None]
        h = np.array([0, 2, 1, 3, 2])[:, None, None]
        m.update(y, h)
        full = m.result()["full"]
        self.assertEqual(full["semantic"]["miou"], 1/3)
        self.assertEqual(full["occupancy"]["iou"][1], 1.)
        self.assertEqual(full["valid"], 4)

    def test_windows(self):
        d = windows(Grid(**config("configs/base.json")["grid"]))
        self.assertEqual(d["25.6"], np.s_[:64, 32:96, :])
        self.assertEqual(d["12.8"], np.s_[:32, 48:80, :])

    def test_missing_and_pooling(self):
        a = summarize(counts(np.array([0, 255]), np.array([0, 1]), 2))
        self.assertIsNone(a["miou"])
        a = summarize(np.array([[100, 0], [1, 9]]))
        self.assertEqual(a["iou"][1], .9)

    def test_geometry(self):
        grid = Grid([0, -2, -2], [10, 10, 10], .4)
        a = np.array([[2., 0, 0]])
        self.assertAlmostEqual(chamfer(a, a+1), np.sqrt(3))
        blank = np.zeros(grid.shape, bool)
        row = aggregate([render(blank, a, np.zeros(3), grid)])
        self.assertEqual(row["miss"], 1)
        self.assertIsNone(row["cd"])
        blank[5] = True
        row = aggregate([render(blank, a, np.zeros(3), grid)])
        self.assertLess(row["mae"], .2)
