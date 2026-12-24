"""Forward-only, loss and data-contract checks. No parameter updates."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from rolls.common import write
from rolls.data.prepared import Prepared
from rolls.engine.losses import terms
from rolls.engine.sampling import batch, sample_gt
from rolls.engine.train import forward_loss
from rolls.eval.validate import evaluate
from rolls.infer import predict, read_points
from rolls.models.tpv import TPV
from rolls.supervision.labels import CLASSES, SCHEMA, remap
from tools.pack import pack
from tools.prepare import process, sparse


class Conditional(unittest.TestCase):
    def test_masks_and_conditional_normalization(self):
        y = torch.tensor([[0, 1, 2, 3, 255]])
        x = torch.zeros(1, 5, 4)
        x[0, 0, 1:] = torch.tensor([8., 0., 0.])
        x[0, 4] = 100.
        loss = terms(x, y)
        self.assertEqual(set(loss), {"geometry", "semantic"})
        self.assertAlmostEqual(loss["geometry"].item(), math.log(2), places=6)
        self.assertAlmostEqual(loss["semantic"].item(), math.log(3), places=6)
        x[0, 4] = -100.
        self.assertEqual(loss, terms(x, y))
        self.assertEqual(terms(x, torch.zeros_like(y))["semantic"], 0.)
        self.assertEqual(sum(terms(x, torch.full_like(y, 255)).values()), 0.)
        for i in (1, 2, 3):
            x[0, i, i] = 20.
        self.assertLess(terms(x, y)["semantic"].item(), 1e-5)
        with self.assertRaises(ValueError):
            sparse(np.array([4, 5], dtype=np.uint8))

    def test_mapping(self):
        gt = np.array([7, 8, 9, 10, 255], dtype=np.uint8)
        mapping = {"7": "free", "8": "ground", "9": "obstacle", "10": "foreground"}
        np.testing.assert_array_equal(remap(gt, mapping), [0, 1, 2, 3, 255])
        with self.assertRaises(ValueError):
            remap(gt, {})

    def test_standalone_pcd(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"radar.pcd"
            path.write_text("FIELDS x y z\nPOINTS 1\nDATA ascii\n1.25 0 0.5\n")
            np.testing.assert_array_equal(read_points(path, dict(features=[])),
                                          [[1.25, 0, .5]])

    def test_query_sampling(self):
        frame = sparse(np.array([255, 2, 3, 1, 0], dtype=np.uint8))
        idx, y = sample_gt(frame, 16, np.random.default_rng(1))
        self.assertEqual(set(y), {0,1,2,3})
        self.assertNotIn(0, idx)
        _, blank = sample_gt(sparse(np.array([255])), 10, np.random.default_rng(1))
        self.assertTrue((blank == 255).all())

    @torch.inference_mode()
    def test_forward_and_eval_only(self):
        cfg = dict(channels=8, features=[], mapping={str(i): c for i, c in enumerate(CLASSES)}, amp=False)
        cfg.update(grid=dict(lower=[0,0,0], shape=[8,6,4], size=.4), queries=16, chunk=29)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("radar", "labels"):
                (root/name).mkdir()
            radar = np.array([[.3,.2,.7]], np.float32)
            np.save(root/"points.npy", radar)
            target = np.full((8,6,4),255,np.uint8)
            target[0,0] = np.arange(4)
            np.save(root/"target.npy", target)
            row = dict(id="x", clip="c", split="val", radar="points.npy", gt="target.npy",
                       radar_to_ego=np.eye(4).tolist(), radar_ns=1, ref_ns=1)
            record = process(root,row,cfg,root)
            data = dict(config=cfg, rows=[record])
            write(root/"prepared.json", data)
            with self.assertRaises(ValueError):
                Prepared(root)
            write(root/"prepared.json", dict(**data, schema=SCHEMA, classes=CLASSES))
            pack(root)
            ds = Prepared(root)
            self.assertEqual(set(ds.training("x")), {"radar","labels","linear","counts"})
            net = TPV(cfg).eval()
            self.assertEqual(set(dict(net.named_children())), {"points","backbone","query","head"})
            self.assertEqual(net.head.geometry.out_features, 1)
            self.assertEqual(net.head.semantic.out_features, 3)
            data = batch(ds, ds.rows, np.random.default_rng(1), "cpu")
            losses = forward_loss(net, data)
            self.assertTrue(torch.isfinite(sum(losses.values())))
            device = torch.device("cpu")
            self.assertEqual(evaluate(net,ds,device)["full"]["valid"],4)
            (root/"target.npy").unlink()
            p = predict(net,radar,cfg,device)
            torch.testing.assert_close(p.sum(0),torch.ones(8,6,4))
            self.assertEqual(p.shape,(4,8,6,4))
