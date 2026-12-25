"""Tiny, temporary sensor fixtures. Exercise real optimizer steps and checkpoint boundaries."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rolls.common import config, file_hash, read_json, write
from rolls.data.prepared import Prepared
from rolls.data.transforms import Grid
from rolls.engine import checkpoint
from rolls.engine.losses import geometry_terms
from rolls.engine.sampling import batch
from rolls.engine.train import forward_loss, objective, train
from rolls.eval.validate import evaluate
from rolls.models.geometry import GeometryTPV
from rolls.models.tpv import TPV
from rolls.runtime import load_network
from rolls.supervision.rays import pairs, sample_pairs
from tools.check_training_data import check
from tools.pack import pack
from tools.prepare import prepare
from tools.verify_export import verify


def fixture(root, stage):
    """Independent manifests with distinct grids. Nonparticipating inputs don't exist."""
    root.mkdir()
    cfg = read_json("configs/base.json")
    cfg.update(read_json(f"configs/{stage}.json"))
    cfg.pop("extends")
    shapes = dict(stage1=[8, 6, 4], stage2=[9, 7, 5])
    cfg.update(grid=dict(lower=[0, -3, -2], shape=shapes[stage], size=1.),
               channels=8, batch=1, accumulate=2, max_dt_ms=10, lr=.002, epochs=1, amp=False)
    if stage == "stage2":
        cfg.update(queries=12, chunk=61)
    write(root/"config.json", cfg)
    rows = []
    for i, split in enumerate(["train", "train", "train", "dev", "val"]):
        name = f"{stage}_{i}"
        row = dict(id=name, clip=name, split=split, ref_ns=0, radar_ns=0,
                   radar_to_ego=np.eye(4).tolist(), radar=f"r{i}.pcd")
        (root/row["radar"]).write_text(f"FIELDS x y z\nPOINTS 2\nDATA ascii\n3.{i} 0 0\n5 1 0\n")
        if stage == "stage1":
            extrinsic = np.eye(4)
            extrinsic[0, 3] = 1.
            row.update(lidar=f"l{i}.pcd", lidar_ns=0, lidar_to_ego=extrinsic.tolist(), gt="absent.npy")
            xyz = np.array([[2.,0.,0.],[2.,0.,.25+i*.01],[4.,1.,.2]], "<f4")
            header = b"FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nPOINTS 3\nDATA binary\n"
            (root/row["lidar"]).write_bytes(header + xyz.tobytes())
        else:
            row.update(gt=f"g{i}.npy", lidar="absent.pcd")
            target = np.full(cfg["grid"]["shape"], 255, np.uint8)
            target[3,3,:4] = [0,1,2,3]
            np.save(root/row["gt"], target)
        rows.append(json.dumps(row))
    write(root/"data.jsonl", "\n".join(rows))
    return SimpleNamespace(manifest=root/"data.jsonl", config=root/"config.json",
                           out=root/"prepared", workers=1)


class Stages(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_surface_origin_conflicts_and_mask(self):
        grid = Grid([0, -3, -2], [8, 6, 4], 1.)
        origin = np.array([1.,1.,0.])
        xyz = np.array([[3.,1.,0.],[2.4,1.,0.],[1.,1.,0.],[8.,1.,0.]])
        q, _ = pairs(xyz[[0,2,3]], origin, grid)
        np.testing.assert_allclose(q, [[[2.9,1,0],[3.1,1,0]]])
        self.assertEqual(len(pairs(xyz[1:], origin, grid)[0]), 0)
        fov = np.ones(grid.shape, bool)
        fov[2,4,2] = False
        self.assertEqual(len(pairs(xyz[:1], origin, grid, fov=fov)[0]), 0)

    def test_no_presets_and_time_alignment(self):
        for stage in ("stage1","stage2"):
            with self.assertRaisesRegex(ValueError, "grid"):
                config(f"configs/{stage}.json")
        a = fixture(self.root/"pre", "stage1")
        rows = [json.loads(line) for line in a.manifest.read_text().splitlines()]
        rows[0]["lidar_ns"] = 11_000_000
        write(a.manifest, "\n".join(map(json.dumps, rows)))
        with self.assertRaisesRegex(ValueError, "Out of sync lidar"):
            prepare(a)
        rows[0]["lidar_ns"] = 1
        write(a.manifest, "\n".join(map(json.dumps, rows)))
        with self.assertRaisesRegex(ValueError, "Asynchronous"):
            prepare(a)

    def test_max_pairs_config(self):
        a = fixture(self.root/"pre", "stage1")
        cfg = read_json(a.config)
        self.assertIsNone(cfg.pop("max_pairs"))
        write(a.config, cfg)
        self.assertIsNone(config(a.config)["max_pairs"])
        for value in (0, -1, 1.5, True, "4"):
            write(a.config, dict(cfg, max_pairs=value))
            with self.assertRaisesRegex(ValueError, "max_pairs"):
                config(a.config)
        write(a.config, dict(cfg, pairs=2))
        with self.assertRaisesRegex(ValueError, "max_pairs"):
            config(a.config)
        write(a.config, dict(cfg, max_pairs=2))
        prepare(a)
        ds = Prepared(a.out)
        self.assertEqual(ds.rows[0]["pairs"], 3)
        data = batch(ds, ds.rows[:1], np.random.default_rng(0), "cpu")
        self.assertEqual(data[3].tolist(), [[0, 1, 0, 1]])

    def test_optional_cap_without_replacement(self):
        q = np.arange(60, dtype=np.float32).reshape(10, 2, 3)
        rng = np.random.default_rng(3)
        for limit in (None, 10, 20):
            xyz, labels = sample_pairs(q, limit, rng)
            np.testing.assert_array_equal(xyz, q.reshape(-1, 3))
            np.testing.assert_array_equal(labels, [0, 1] * 10)
        xyz, labels = sample_pairs(q, 7, rng)
        idx = (xyz[::2, 0] / 6).astype(int)
        self.assertEqual(len(np.unique(idx)), 7)
        np.testing.assert_array_equal(xyz.reshape(-1, 2, 3), q[idx])
        np.testing.assert_array_equal(labels, [0, 1] * 7)
        self.assertEqual(sample_pairs(q[:0], 7, rng)[0].shape, (0, 3))

    def test_mixed_pair_counts_ignore_padding(self):
        a = fixture(self.root/"pre", "stage1")
        (a.manifest.parent/"l1.pcd").write_text("FIELDS x y z\nPOINTS 1\nDATA ascii\n2 0 0\n")
        prepare(a)
        ds = Prepared(a.out)
        data = batch(ds, ds.rows[:2], np.random.default_rng(4), "cpu")
        xyz, labels, height, hmask = data[2:]
        self.assertEqual(xyz.shape, (2, 6, 3))
        self.assertEqual(labels.tolist(), [[0, 1]*3, [0, 1, 255, 255, 255, 255]])
        logits, before, after = GeometryTPV(ds.cfg)(*data[:3])
        logits.retain_grad()
        loss = geometry_terms((logits, before, after), labels, height, hmask)["geometry"]
        valid = labels != 255
        expected = torch.nn.functional.binary_cross_entropy_with_logits(logits[valid], labels[valid].float())
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(logits.grad[~valid].count_nonzero().item(), 0)
        self.assertEqual(logits.grad[valid].count_nonzero().item(), 8)

    def test_geometry_supervision(self):
        a = fixture(self.root/"pre", "stage1")
        prepare(a)
        ds = Prepared(a.out)
        sample = ds.training(ds.rows[0]["id"])
        self.assertEqual(set(sample), {"radar", "pairs", "height", "hmask"})
        self.assertTrue(sample["hmask"][3,3])
        self.assertEqual(sample["height"][3,3], 2.25)
        self.assertFalse(sample["hmask"][0,0])
        np.testing.assert_allclose(sample["pairs"][0], [[2.9,0,0],[3.1,0,0]])
        model = GeometryTPV(ds.cfg)
        data = batch(ds, ds.rows[:1], np.random.default_rng(2), "cpu")
        self.assertIsNone(ds.cfg["max_pairs"])
        self.assertEqual(data[3].tolist(), [[0, 1] * len(sample["pairs"])])
        losses = forward_loss(model, data)
        self.assertEqual(set(losses), {"geometry", "height_pre", "height_post"})
        loss = objective(losses, ds.cfg)
        torch.testing.assert_close(loss, losses["geometry"]+.1*losses["height_pre"]+.1*losses["height_post"])
        loss.backward()
        for net in model.backbone:
            self.assertGreater(sum(p.grad.abs().sum().item() for p in net.parameters()), 0.)
        empty = forward_loss(model, (*data[:-1], torch.zeros_like(data[-1])))
        self.assertEqual(empty["height_pre"] + empty["height_post"], 0.)

    def test_resume_after_interruption(self):
        a = fixture(self.root/"pre", "stage1")
        write(a.config, dict(read_json(a.config), epochs=2))
        prepare(a)
        ds = Prepared(a.out)
        train(ds, "cpu", output=self.root/"continuous")
        save = checkpoint.save

        def stop_after_epoch(path, state):
            save(path, state)
            if path.name == "last.pt":
                raise InterruptedError

        with patch.object(checkpoint, "save", stop_after_epoch), self.assertRaises(InterruptedError):
            train(ds, "cpu")
        train(ds, "cpu", resume=True)
        expected = checkpoint.load(self.root/"continuous"/"last.pt")
        actual = checkpoint.load(a.out/"stage1"/"last.pt")
        self.assertEqual(actual["epoch"], 2)
        for k, v in expected["model"].items():
            torch.testing.assert_close(actual["model"][k], v, atol=0, rtol=0)

    def test_transfer_and_resume(self):
        a = fixture(self.root/"pre", "stage1")
        b = fixture(self.root/"fine", "stage2")
        for item in (a, b):
            prepare(item)
            pack(item.out)
            check(item.out, "cpu")
        pre, fine = Prepared(a.out), Prepared(b.out)
        source = a.out/"stage1"/"best.pt"
        train(pre, "cpu")
        train(pre, "cpu", resume=True)
        old = checkpoint.load(source)
        self.assertNotIn("classes", old)
        self.assertFalse(any("semantic" in key for key in old["model"]))
        torch.manual_seed(pre.cfg["seed"])
        original = GeometryTPV(pre.cfg)
        self.assertTrue(any(not torch.equal(v, old["model"]["backbone."+k])
                            for k,v in original.backbone.state_dict().items()))
        torch.manual_seed(fine.cfg["seed"])
        net = TPV(fine.cfg)
        fresh = {k: v.clone() for k,v in net.state_dict().items()}
        checkpoint.init_backbone(net, source)
        for key, value in net.state_dict().items():
            expected = old["model"][key] if key.startswith("backbone.") else fresh[key]
            self.assertTrue(torch.equal(value, expected), key)
        self.assertTrue(all(p.requires_grad for p in net.parameters()))
        with self.assertRaisesRegex(ValueError, "Incompatible backbone"):
            checkpoint.init_backbone(TPV(dict(fine.cfg, channels=12)), source)
        with self.assertRaisesRegex(ValueError, "Stage 2"):
            train(pre, "cpu", init_backbone=source)
        train(fine, "cpu", init_backbone=source)
        target = b.out/"conditional"/"best.pt"
        model, state = load_network(target, torch.device("cpu"))
        self.assertEqual(state["backbone_sha256"], file_hash(source))
        self.assertEqual(state["split_hash"], fine.hash)
        for section in ("backbone.", "points.", "query.", "head.geometry.", "head.semantic."):
            self.assertTrue(any(not torch.equal(v, state["model"][k]) for k,v in net.state_dict().items()
                                if k.startswith(section)), section)
        self.assertEqual(evaluate(model, fine, torch.device("cpu"))["full"]["valid"], 4)
        verify(fine, target, torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "Stage 1"):
            checkpoint.init_backbone(net, target)
        with self.assertRaisesRegex(ValueError, "Stage 2"):
            train(fine, "cpu", resume=True, init_backbone=source)
        with self.assertRaisesRegex(ValueError, "Resume"):
            train(fine, "cpu", resume=True, output=source.parent)
        source.unlink()
        train(fine, "cpu", resume=True)
        self.assertEqual(read_json(target.parent/"settings.json")["backbone_sha256"], state["backbone_sha256"])
        train(fine, "cpu", output=self.root/"scratch")
        self.assertIsNone(checkpoint.load(self.root/"scratch"/"best.pt")["backbone_sha256"])
