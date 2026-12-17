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
from rolls.engine.losses import terms
from rolls.engine.sampling import sample_gt
from rolls.eval.geometry import aggregate, chamfer, render
from rolls.eval.ssc import Metrics, counts, summarize, windows
from rolls.models.heads import probabilities
from rolls.models.query import sample
from rolls.models.tpv import TPV
from rolls.supervision.height import height_map
from rolls.supervision.labels import export_ids, ground_votes, remap
from rolls.supervision.rays import pairs
from rolls.supervision.teacher import freeze
from tools.verify_geometry import score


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

    def test_labels(self):
        np.testing.assert_equal(remap(np.array([3, 255]), {"3": "bg_only"}), [4, 255])
        with self.assertRaises(ValueError):
            remap(np.array([3]), {})
        with self.assertRaises(ValueError):
            remap(np.array([255]), {"255": "free"})

    def test_conflict(self):
        target = np.full(self.g.shape, 4, np.uint8)
        p = self.g.xyz(np.array([[1, 1, 1], [1, 1, 1], [2, 1, 1], [3, 1, 1]]))
        res = ground_votes(target, p, np.array([[0, 1, 0], [1, 1, 0], [1, 1, 1], [1, 1, 0]]), self.g)
        np.testing.assert_equal(target[1:4, 1, 1], [4, 4, 3])
        self.assertEqual(res["pseudo"].sum(), 1)

    def test_rays(self):
        q, info = pairs(np.array([[2., 0, 0], [2.2, 0, 0], [102.4, 0, 0], [0, 0, 0]]), np.zeros(3), self.g)
        self.assertEqual(info["same_voxel"], 1)
        self.assertEqual(info["accepted"], 0)  # Surface and free queries conflict across beams.
        q, _ = pairs(np.array([[2., 0, 0]]), np.zeros(3), self.g)
        np.testing.assert_allclose(q[0, :, 0], [1.9, 2.1])

    def test_occlusion(self):
        pts = np.array([[4.2, 0, 0]], np.float32)
        y = observed_gt(pts, np.zeros(3), np.array([17]), self.g)
        self.assertEqual(y[tuple(self.g.index([4.2, 0, 0]))], 2)
        self.assertEqual(y[tuple(self.g.index([5., 0, 0]))], 255)
        self.assertEqual(y[tuple(self.g.index([2., 0, 0]))], 0)
        self.assertEqual(y[tuple(self.g.index([2., 1., 0]))], 255)

    def test_height(self):
        z, m = height_map(np.array([[2.1, 0, 0]]), np.array([[2.1, 0, -2.], [2.1, 0, -1.], [10., 0, 1.]]), self.g)
        self.assertEqual(m.sum(), 1)
        self.assertAlmostEqual(z[m][0], 1.6, places=5)


class Network(unittest.TestCase):
    def test_unobserved_gradient(self):
        for mode, n in (("binary", 1), ("direct", 4), ("conditional", 4)):
            x = torch.randn(1, 5, n, requires_grad=True)
            loss = sum(terms(x, torch.full((1, 5), 255), mode).values())
            loss.backward()
            self.assertEqual(loss.item(), 0)
            self.assertEqual(x.grad.abs().sum(), 0)

    def test_coarse(self):
        x = torch.zeros(1, 5, 4, requires_grad=True)
        y = torch.tensor([[4, 0, 5, 255, 2]])
        a = terms(x, y, "conditional")
        self.assertAlmostEqual(a["semantic"].item(), (-np.log(2/3)+np.log(3))/2, places=5)
        a["semantic"].backward()
        self.assertEqual(x.grad[0, 1:4].abs().sum(), 0)
        self.assertEqual(x.grad[0, 0, 1], x.grad[0, 0, 3])

    def test_logits(self):
        x = torch.randn(3, 15, 4)
        p = probabilities(x, "conditional")
        torch.testing.assert_close(p.sum(-1), torch.ones(3, 15))
        torch.testing.assert_close(1-p[..., 0], x[..., 0].sigmoid())

    def test_sampling_axes(self):
        m = torch.arange(6).view(1, 1, 2, 3)
        u = torch.tensor([[[.5, -2/3, 0], [-.5, 2/3, 0]]])
        torch.testing.assert_close(sample(m, u, (0, 1)).flatten(), torch.tensor([3., 2.]))

    def test_batch_empty_and_chunks(self):
        cfg = config("configs/debug.json")
        cfg["grid"] = dict(lower=[0, 0, 0], shape=[8, 6, 5], size=.4)
        net = TPV(cfg, "conditional").eval()
        data = batch_points([np.zeros((0, 3), np.float32), np.ones((1, 3), np.float32)], "cpu")
        with torch.no_grad():
            a = net.predict(*data, 999)
            b = net.predict(*data, 17)
        self.assertEqual(a.shape, (2, 4, 8, 6, 5))
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a.sum(1), torch.ones_like(a[:, 0]))

    def test_teacher_leakage(self):
        with self.assertRaises(ValueError):
            freeze(None, {"stage": "teacher", "split_hash": "wrong"}, "expected")

    def test_strata(self):
        y = np.repeat(np.arange(6), 100)
        f = dict(counts=np.bincount(y), labels=y, linear=np.arange(len(y)))
        idx, cls = sample_gt(f, 100, np.random.default_rng(1), True)
        np.testing.assert_equal(np.bincount(cls), [25]*4)
        self.assertEqual(len(np.unique(idx)), len(idx))


class Evaluation(unittest.TestCase):
    def test_sparse_replay_honors_legacy_and_unknown(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "labels.npz"
            np.savez(path, labels=np.array([0, 1, 2, 3, 255, 4, 5], np.uint8),
                     linear=np.array([0, 1, 2, 4, 6, 7, 9], np.int64),
                     legacy_bits=np.packbits([1, 1, 1, 1, 0, 1, 1, 1, 1, 1]))
            pred = np.array([0, 1, 0, 1, 0, 1, 1, 1, 1, 0], np.uint8).reshape(2, 1, 5)
            cm = score(path, {"a": pred, "b": 1-pred})
        np.testing.assert_array_equal(cm["a"], [[1, 0], [2, 2]])
        np.testing.assert_array_equal(cm["b"], [[0, 1], [2, 2]])

    def test_required_regression(self):
        m = Metrics(Grid((0, 0, 0), (5, 1, 1), .4))
        y = np.array([0, 1, 2, 3, 255])[:, None, None]
        h = np.array([0, 3, 2, 1, 2])[:, None, None]
        m.update(y, h, h > 0)
        a = m.result()["full"]
        self.assertEqual(a["native"]["miou"], 1/3)
        self.assertEqual(a["legacy"]["miou"], 1.)
        self.assertEqual(a["sc"]["iou"][1], 1.)
        self.assertEqual(a["coverage"]["total"], 4)
        legacy, binary = export_ids(y)
        np.testing.assert_equal(legacy.ravel(), [0, 1, 2, 1, 255])
        np.testing.assert_equal(binary.ravel(), [0, 1, 1, 1, 255])

    def test_ground_exclusion_and_coarse(self):
        m = Metrics(Grid((0, 0, 0), (4, 1, 1), .4))
        y = np.array([3, 4, 5, 255])[:, None, None]
        h = np.array([0, 3, 2, 0])[:, None, None]
        m.update(y, h, h > 0, legacy=y != 3)
        a = m.result()["full"]
        self.assertEqual(a["sc"]["iou"][1], 1)
        self.assertAlmostEqual(a["native_sc"]["iou"][1], 2/3)
        self.assertEqual(a["native"]["support"], [0, 0, 0, 1])
        self.assertEqual(a["legacy"]["support"], [0, 1, 0])
        self.assertIsNone(a["legacy"]["iou"][2])

    def test_subtract_at_count_level(self):
        g = Grid((0, 0, 0), (2, 1, 1), .4)
        total, part = Metrics(g), Metrics(g)
        y = np.array([0, 3])[:, None, None]
        for m in (total, part):
            m.update(y, y, y > 0)
        total.update(y, np.zeros_like(y), np.zeros_like(y))
        self.assertEqual(total.result()["full"]["sc"]["miou"], .5)
        x = total.excluding(part).result()["full"]
        self.assertEqual(x["sc"]["miou"], 0)
        self.assertEqual(x["coverage"]["total"], 2)
        with self.assertRaises(ValueError):
            part.excluding(total)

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
