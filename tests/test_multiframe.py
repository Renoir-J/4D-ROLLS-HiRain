import importlib.util
import io
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from rolls.common import read_json, write
from rolls.data.nuscenes import observed_gt, read_lidar, index
from rolls.data.transforms import Grid
from rolls.multiframe.boxes import Box, Index
from rolls.multiframe.fusion import Sweep, build
from rolls.multiframe.rays import fuse, traversed
from tools.download import extract
from tools.multiframe import parse, run
from tools.multiframe_fixture import create


def yaw(angle):
    return np.roll(Rotation.from_euler("z", angle, degrees=True).as_quat(), 1).tolist()


class Geometry(unittest.TestCase):
    def setUp(self):
        self.grid = Grid([0., 0., 0.], [10, 3, 2], 1.)

    def test_real_origins_and_occlusion(self):
        g = self.grid
        o = np.array([2., .5, .5])
        mask = traversed(o, np.array([[5.5, .5, .5], [9.5, .5, .5]]), g).reshape(g.shape)
        self.assertEqual(np.flatnonzero(mask[:, 0, 0]).tolist(), [2, 3, 4])
        self.assertFalse(mask[5:].any())
        mask = traversed([12., .5, .5], [[7.2, .5, .5]], g).reshape(g.shape)
        self.assertEqual(np.flatnonzero(mask[:, 0, 0]).tolist(), [8, 9])

    def test_legacy_free_behind_occluder_is_not_carried_forward(self):
        g = self.grid
        o = np.array([.1, .5, .5])
        pts = np.array([[3.5, .5, .5], [8.5, .5, .5]])
        s = Sweep("x", 0, o, pts, np.arange(2), np.full(2, 5), ({}, {}), {})
        opts = parse(["--root", ".", "--out", ".", "--splits", ".", "--scene", "x"])
        single = observed_gt(pts, o, None, g)
        self.assertEqual(single[5, 0, 0], 0)
        out, _ = build([s], s, np.eye(4), single, g, opts, rays=True)
        self.assertEqual(out[5, 0, 0], 255)
        self.assertEqual(out[3, 0, 0], 5)

    def test_grid_clip_and_corner(self):
        g = self.grid
        mask = traversed([-1., .5, .5], [[13., .5, .5]], g).reshape(g.shape)
        self.assertEqual(mask.sum(), 10)
        mask = traversed([0., 0., .5], [[3.5, 3.5, .5]], g).reshape(g.shape)
        self.assertEqual(np.argwhere(mask).tolist(), [[0, 0, 0], [1, 1, 0], [2, 2, 0]])
        self.assertFalse(traversed([0., 0., 0.], np.empty((0, 3)), g).any())

    def test_reject_becomes_unknown_and_protected_wins(self):
        y = np.array([5, 5, 255, 255, 5], np.uint8)
        h, f = np.array([1, 1, 0, 0, 2]), np.array([2, 2, 2, 1, 2])
        out, drop = fuse(y, h, f, np.array([False, True, False, False, False]))
        self.assertEqual(out.tolist(), [255, 5, 0, 255, 5])
        self.assertEqual(drop.tolist(), [True, False, False, False, False])
        self.assertFalse(fuse(y, h, f, np.zeros(5, bool), reject_ratio=3)[1].any())

    def test_rotating_instance_is_placed_in_target_and_no_fake_ray(self):
        g = self.grid
        def sweep(i, center, angle, point):
            b = Box(np.array(center), Rotation.from_euler("z", angle, degrees=True).as_matrix(),
                    np.array([1., 4., 1.]), "vehicle.car")
            xyz = np.array([point]).reshape(-1, 3)
            return Sweep(str(i), i, np.array([.1, .5, .5]), xyz, np.arange(len(xyz)),
                         np.full(len(xyz), 5), ({"car": b},)*2, {})
        a = sweep(0, [2., .5, .5], 0, [3.2, .5, .5])
        b = sweep(1, [7.5, .5, .5], 90, [])
        opts = parse(["--root", ".", "--out", ".", "--splits", ".", "--scene", "x", "--min-free", "1"])
        gt, ev = build([a, b], b, np.eye(4), np.full(g.shape, 255, np.uint8), g, opts, rays=True)
        self.assertEqual(gt[7, 1, 0], 2)
        self.assertEqual(gt[3, 0, 0], 255)
        self.assertFalse(ev["free_votes"][3:].any())
        self.assertEqual(ev["placed"].sum(), 1)

    def test_opt_in_sweep_extraction(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tar = root/"archive.tgz"
            with tarfile.open(tar, "w:gz") as f:
                for name in ["samples/LIDAR_TOP/key.pcd.bin", "sweeps/LIDAR_TOP/a.pcd.bin",
                             "sweeps/RADAR_FRONT/a.pcd", "sweeps/LIDAR_TOP/../bad.bin"]:
                    member = tarfile.TarInfo(name)
                    member.size = 1
                    f.addfile(member, io.BytesIO(b"1"))
            extract(tar, root, "v1.0-mini")
            self.assertFalse((root/"sweeps").exists())
            extract(tar, root, "v1.0-mini", lidar_sweeps=True)
            self.assertEqual([p.name for p in (root/"sweeps").rglob("*") if p.is_file()], ["a.pcd.bin"])


@unittest.skipUnless(importlib.util.find_spec("nuscenes"), "install requirements-multiframe.txt")
class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        create(self.root)
        self.meta = self.root/"v1.0-mini"
        self.base = ["--root", str(self.root), "--scene", "scene-0001", "--splits", str(self.root/"splits.py"),
                     "--radius", "-1", "--out", str(self.root/"runs"), "--segroot", str(self.root)]

    def book(self):
        return Index(self.meta, {"scene-0001"})

    def test_official_slerp_dimensions_and_clamp(self):
        path = self.meta/"sample_annotation.json"
        anns = read_json(path)
        track = [b for b in anns if b["instance_token"] == "steady"]
        track[0]["rotation"], track[1]["rotation"] = yaw(170), yaw(-170)
        track[1]["size"] = [2., 4., 3.]
        write(path, anns)
        book = self.book()
        d = book.get("sample_data", "l1")
        d["timestamp"] = 1125000
        est = book.baseline(d)["steady"]
        np.testing.assert_allclose(est.center, [7.65, -3.05, .05])
        np.testing.assert_allclose(est.size, [2., 4., 3.])
        np.testing.assert_allclose(est.rotation, Rotation.from_euler("z", 175, degrees=True).as_matrix(), atol=1e-9)
        for t, expected in [(0, 7.15), (3000000, 9.15)]:
            d["timestamp"] = t
            self.assertAlmostEqual(book.baseline(d)["steady"].center[0], expected)

    def test_previous_only_current_only_and_missing_key(self):
        book = self.book()
        frames = book.by_scene["scene-0001"]
        self.assertNotIn("lost", book.baseline(frames[1]))
        self.assertNotIn("lost", book.baseline(frames[2]))
        self.assertAlmostEqual(book.baseline(frames[3])["lost"].center[0], 14.15)
        for i in [1, 2, 3]:
            d = frames[i]
            orig = book.baseline(d)
            fixed = book.corrected(d, orig, 1)
            self.assertAlmostEqual(fixed["lost"].center[0], 6.15+2*i)
            self.assertEqual(set(book.corrected(d, orig, 0)), set(orig))
        self.assertEqual(set(book.baseline(frames[0])), {"lost", "steady"})

    def test_opt_in_track_ends(self):
        path = self.meta/"sample_annotation.json"
        rows = read_json(path)
        # The same two measurements can test entry and departure by changing which one is hidden.
        for hide, token, expected in [("s0", "l1", 8.15), ("s2", "l3", 10.15)]:
            write(path, [r for r in rows if not (r["sample_token"] == hide and r["instance_token"] == "steady")])
            book = self.book()
            d = book.get("sample_data", token)
            orig = book.baseline(d)
            self.assertEqual("steady" in orig, hide == "s0")
            limited = book.corrected(d, orig, 0, edge_seconds=.1)
            self.assertEqual(set(limited), set(orig))
            updated = book.corrected(d, orig, 0, edge_seconds=.25)["steady"]
            self.assertEqual(updated.source, "velocity")
            self.assertAlmostEqual(updated.center[0], expected)

    def test_scene_guard(self):
        path = self.meta/"sample.json"
        rows = read_json(path)
        rows[0]["prev"] = "other-scene-sample"
        write(path, rows)
        with self.assertRaisesRegex(ValueError, "scene crossing"):
            self.book()

    def test_full_pair_and_cache(self):
        root = run(parse(self.base+["--reference", str(self.root/"truth")]))
        result = read_json(root/"comparison.json")
        self.assertEqual(result["frames"], 3)
        self.assertEqual(result["sources"], 5)
        self.assertEqual(result["nonkey_boxes"]["baseline"]["missing"], 1)
        self.assertAlmostEqual(result["nonkey_boxes"]["auto"]["center_mae_m"], .06)
        self.assertEqual([s["moving_in_static"] for s in result["static_pool"].values()], [8, 5, 0, 0])
        ray = result["totals"]["rays"]
        self.assertEqual((ray["rejected_false"], ray["rejected_true"]), (3, 0))
        self.assertGreater(ray["tp"], result["totals"]["single"]["tp"])
        self.assertEqual(ray["false_free"], 0)
        single = read_json(root/"single/audit.json")
        dense = read_json(root/"rays/audit.json")
        self.assertEqual([r["id"] for r in single["rows"]], [r["id"] for r in dense["rows"]])
        grid = Grid(**single["config"]["grid"])
        for row in index(self.root, "v1.0-mini", self.root/"splits.py"):
            token = row["id"]
            with np.load(root/"single/labels"/(token+".npz")) as f:
                np.testing.assert_array_equal(f["target"], observed_gt(*read_lidar(self.root,row,self.root),grid))
            np.testing.assert_array_equal(np.load(root/"single/radar"/(token+".npy")),
                                          np.load(root/"rays/radar"/(token+".npy")))
        with np.load(root/"sources/l1.npz") as src:
            np.testing.assert_allclose(src["origin"], [.65, 0., 0.])
            self.assertEqual(src["raw_indices"][0], 1)
        second = run(parse(self.base+["--min-free", "7", "--reference", str(self.root/"truth")]))
        self.assertNotEqual(root, second)
        self.assertEqual(read_json(second/"comparison.json")["totals"]["rays"]["rejected"], 0)

    def test_external_scores_and_raw_index_guard(self):
        args = self.base+["--auto", "external", "--motion", "external", "--detections",
                          str(self.root/"detections.json"), "--mos", str(self.root/"scores"),
                          "--reference", str(self.root/"truth")]
        d = read_json(run(parse(args))/"comparison.json")
        self.assertEqual(d["nonkey_boxes"]["auto"]["center_mae_m"], 0.)
        self.assertEqual(d["static_pool"]["motion"]["moving_in_static"], 0)
        np.save(self.root/"scores/l0.npy", np.array([.1]))
        with self.assertRaisesRegex(ValueError, "raw point"):
            run(parse(args))

    def test_switches_and_missing_reference(self):
        root = run(parse(self.base+["--auto", "off", "--motion", "off", "--target", "s1"]))
        d = read_json(root/"comparison.json")
        self.assertIsNone(d["nonkey_boxes"]["baseline"])
        self.assertNotIn("moving_in_static", d["static_pool"]["motion"])
        self.assertNotIn("fixed_reference_iou", d["totals"]["rays"])
        self.assertEqual(d["totals"]["baseline"], d["totals"]["motion"])
        self.assertEqual(read_json(root/"rays/audit.json")["rows"][0]["id"], "s1")
