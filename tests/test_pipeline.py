import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rolls.common import config, read_json, write
from rolls.data.prepared import Prepared
from rolls.data.transforms import Grid
from rolls.engine.checkpoint import load
from rolls.engine.train import train
from rolls.eval.validate import evaluate
from rolls.infer import decode, predict
from rolls.supervision.teacher import fingerprint
from tools.pack import pack
from tools.prepare import process
from tools.verify_export import verify


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.root = Path(self.tmp.name)
        cfg = config("configs/debug.json")
        cfg.update(grid=dict(lower=[0, -1.6, -1.6], shape=[12, 8, 8], size=.4), channels=4,
                   queries=48, pairs=8, chunk=128)
        for folder in ("records", "labels", "radar"):
            (root/folder).mkdir()
        rng = np.random.default_rng(42)
        outputs = []
        for i, split in enumerate(["train", "train", "dev", "val"]):
            token = "test"+str(i)
            gt = rng.integers(10, 16, size=cfg["grid"]["shape"], dtype=np.uint8)
            gt[0] = 255
            pts = np.array([[1.6, .1, .1], [2.4, .6, -.2], [3.2, -.5, -.5]], np.float32)
            row = dict(id=token, split=split, clip=token, radar=token+"r.npy", lidar=token+"l.npy",
                       gt=token+"gt.npy", ref_ns=i, radar_ns=i, lidar_ns=i, radar_to_ego=np.eye(4),
                       lidar_to_ego=np.eye(4))
            for key, a in [("radar", pts[:i%2+1]), ("lidar", pts), ("gt", gt)]:
                np.save(root/row[key], a)
            outputs.append(process((root, row, cfg, None, root, token)))
        write(root/"prepared.json", dict(config=cfg, rows=outputs))
        self.ds = Prepared(root)
        ctx = contextlib.redirect_stdout(io.StringIO())
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def test_resume_matches_continuous(self):
        opts = dict(steps=5, batch_size=1, accumulate=2, validate=False, save_every=2)
        net, hist = train(self.ds, "binary", "cpu", output=self.root/"continuous", **opts)
        train(self.ds, "binary", "cpu", stop=2, **opts)
        resumed, hist2 = train(self.ds, "binary", "cpu", resume=True, **opts)
        self.assertEqual(fingerprint(net), fingerprint(resumed))
        self.assertEqual([r["samples"] for r in hist], [r["samples"] for r in hist2])
        self.assertEqual([r["loss"] for r in hist], [r["loss"] for r in hist2])
        with self.assertRaises(ValueError):
            train(self.ds, "binary", "cpu", resume=True, lr=.2, **opts)

    def test_full_small_experiment(self):
        pack(self.root)
        ds = Prepared(self.root)
        self.assertTrue(ds.offsets)
        self.assertFalse(ds.training("test0")["radar"].flags.writeable)
        for name, array in ds.unpacked("test0").items():
            np.testing.assert_array_equal(ds.training("test0")[name], array)
        def fit(stage, init=None, **opts):
            return train(ds, stage, "cpu", steps=2, batch_size=2, accumulate=1,
                         initial=None if init is None else self.root/init/"best.pt", **opts)
        fit("stage1")
        fit("teacher")
        teacher = self.root/"teacher"/"best.pt"
        fit("stage2", "stage1", teacher_file=teacher)
        self.assertTrue(read_json(self.root/"stage2"/"summary.json")["teacher_frozen"])
        fit("probe", "stage2")
        a = load(self.root/"stage2"/"best.pt")["model"]
        b = load(self.root/"probe"/"last.pt")["model"]
        for k, v in a.items():
            torch.testing.assert_close(v, b[k], rtol=0, atol=0)
        fit("joint", "probe")
        results = evaluate(ds, "joint", "cpu", exports=True)
        self.assertEqual(results["frames"], 1)
        self.assertEqual(results["selection"]["source"], "dev")
        self.assertEqual(results["checks"]["hard_changes"], 0)
        verify(ds, "joint", "cpu", None)
        self.assertEqual(read_json(self.root/"joint"/"deployment.json")["files"], 4)
        fit("direct")
        fit("conditional")

    def test_mismatch_detection(self):
        p = self.root/"radar"/"test1.npy"
        np.save(p, np.empty((0, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            pack(self.root)
